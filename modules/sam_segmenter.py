"""SAM2 (Segment Anything Model 2) based instance segmentation for 3D reconstruction.

Replaces the DBSCAN clustering approach with SAM2's automatic mask generation.
SAM2 masks are back-projected from 2D to 3D using depth maps and camera poses,
producing semantically meaningful instance meshes with auto material assignment.

Uses the pip-installable sam2 package (sam2==1.1.0) which wraps Meta's SAM2.
Model checkpoints auto-download from Meta CDN (no GitHub required).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh

from .core import (
    SceneInstance,
    point_cloud_to_mesh,
)
from .nerf_reconstructor import log_print

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ---- import guard: check sam2 availability at module load time ----
SAM2_AVAILABLE = False
try:
    from sam2.build_sam import build_sam2  # noqa: F401
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # noqa: F401

    SAM2_AVAILABLE = True
except ImportError:
    log_print("[SAM2] sam2 package not found. Install: pip install sam2")


def _detect_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        t = torch.zeros(1, device="cuda")
        _ = t + t
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


_device = _detect_device()

# ---------------------------------------------------------------------------
# SAM2 checkpoint URLs (Meta CDN — no GitHub required)
# ---------------------------------------------------------------------------
SAM2_CHECKPOINTS = {
    "tiny": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt",
        "config": "sam2_hiera_t.yaml",
        "size_mb": 150,
    },
    "small": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
        "config": "sam2_hiera_s.yaml",
        "size_mb": 180,
    },
    "base_plus": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        "config": "sam2_hiera_b+.yaml",
        "size_mb": 320,
    },
    "large": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
        "config": "sam2_hiera_l.yaml",
        "size_mb": 850,
    },
}

DEFAULT_MODEL = "small"
MODEL_DIR = Path("models/pretrained/sam2")


# ---------------------------------------------------------------------------
# SAM2 segmenter
# ---------------------------------------------------------------------------
class SAMSegmenter:
    """Wrapper around SAM2's SAM2AutomaticMaskGenerator for per-frame segmentation."""

    _mask_generator = None
    _loaded = False
    _model_type = ""

    @classmethod
    def _ensure_loaded(cls, model_type: str = DEFAULT_MODEL):
        if cls._loaded and cls._model_type == model_type:
            return
        if not SAM2_AVAILABLE:
            raise ImportError("sam2 package not installed. Run: pip install sam2")

        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        info = SAM2_CHECKPOINTS[model_type]
        checkpoint_path = cls._download_checkpoint(model_type)

        # Resolve config path from sam2 package
        import sam2 as _sam2_pkg
        pkg_dir = Path(_sam2_pkg.__path__[0])
        config_path = str(pkg_dir / "configs" / "sam2" / info["config"])

        log_print(f"[SAM2] Loading {model_type} model (CPU mode)...")
        sam2_model = build_sam2(
            config_file=config_path,
            ckpt_path=str(checkpoint_path),
            device="cpu",
            mode="eval",
            apply_postprocessing=True,
        )

        cls._mask_generator = SAM2AutomaticMaskGenerator(
            model=sam2_model,
            points_per_side=32,
            points_per_batch=64,
            pred_iou_thresh=0.8,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=200,
            use_m2m=False,
        )
        cls._loaded = True
        cls._model_type = model_type
        log_print("[SAM2] Model loaded and mask generator ready")

    @classmethod
    def _download_checkpoint(cls, model_type: str = DEFAULT_MODEL) -> Path:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        info = SAM2_CHECKPOINTS[model_type]
        fname = Path(info["url"]).name
        out_path = MODEL_DIR / fname

        if out_path.exists() and out_path.stat().st_size > 10_000_000:
            return out_path

        url = info["url"]
        log_print(f"[SAM2] Downloading {model_type} checkpoint (~{info['size_mb']} MB)...")

        import urllib.request

        def _report(count, block_size, total_size):
            pct = int(count * block_size * 100 / total_size) if total_size > 0 else 0
            if pct % 20 == 0:
                log_print(f"[SAM2]   Download: {pct}%")

        urllib.request.urlretrieve(url, str(out_path), reporthook=_report)
        log_print(f"[SAM2] Checkpoint saved to {out_path}")
        return out_path

    @classmethod
    def generate_masks(cls, frame_rgb: np.ndarray) -> List[Dict]:
        """Generate all instance masks for a single frame.

        Returns list of dicts, each with:
            segmentation: (H, W) bool mask
            bbox: (x, y, w, h)
            area: int
            predicted_iou: float
            stability_score: float
        """
        cls._ensure_loaded()

        if frame_rgb.dtype in (np.float32, np.float64):
            img = (frame_rgb * 255).astype(np.uint8) if frame_rgb.max() <= 1.0 else frame_rgb.astype(np.uint8)
        else:
            img = frame_rgb

        masks = cls._mask_generator.generate(img)
        if not masks:
            log_print("[SAM2] No masks generated for frame")
        return masks

    @classmethod
    def segment_frames(
        cls,
        frames: List[np.ndarray],
        keyframe_indices: Optional[List[int]] = None,
        progress_callback=None,
    ) -> List[List[Dict]]:
        """Segment a list of frames, optionally only keyframes.

        Returns list-of-lists: per-frame list of mask dicts.
        Non-keyframe entries are empty lists.
        """
        cls._ensure_loaded()
        n = len(frames)
        if keyframe_indices is None:
            step = max(1, n // 8)
            keyframe_indices = list(range(0, n, step))

        all_masks: List[List[Dict]] = [[] for _ in range(n)]
        for i, kf_idx in enumerate(keyframe_indices):
            if kf_idx >= n:
                continue
            if progress_callback:
                progress_callback("sam", i + 1, len(keyframe_indices), 0.0)
            all_masks[kf_idx] = cls.generate_masks(frames[kf_idx])

        total = sum(len(m) for m in all_masks)
        log_print(f"[SAM2] Segmented {len(keyframe_indices)} keyframes -> {total} total masks")
        return all_masks


# ---------------------------------------------------------------------------
# 2D masks -> 3D instances
# ---------------------------------------------------------------------------
def backproject_masks_to_3d(
    frame_idx: int,
    masks: List[Dict],
    frame: np.ndarray,
    depth_map: np.ndarray,
    pose: np.ndarray,
    focal: float,
    points_world: np.ndarray,
    colors_world: np.ndarray,
    point_frame_indices: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """For a single frame, back-project its SAM2 masks to 3D world points."""
    h, w = frame.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w]
    # OpenCV/COLMAP convention: +X right, +Y down, +Z forward
    x_norm = (xx - w / 2.0) / focal
    y_norm = (yy - h / 2.0) / focal

    depth_flat = depth_map.flatten()
    finite_mask = np.isfinite(depth_flat) & (depth_flat > 0.001)

    results = []
    for mask_dict in masks:
        seg = mask_dict["segmentation"]
        if seg.sum() < 100:
            continue

        mask_flat = seg.flatten()
        valid = mask_flat & finite_mask
        if valid.sum() < 50:
            continue

        d = depth_flat[valid]
        xn = x_norm.flatten()[valid]
        yn = y_norm.flatten()[valid]

        pts_cam = np.stack([xn * d, yn * d, d], axis=1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R.T @ (pts_cam.T - t.reshape(3, 1))).T

        c = frame.reshape(-1, 3)[valid].astype(np.float32)
        if c.max() > 1.5:
            c = c / 255.0

        results.append((pts_world.astype(np.float32), c))

    return results


def build_instance_meshes_from_sam(
    frames: List[np.ndarray],
    depth_maps: np.ndarray,
    poses: np.ndarray,
    points: np.ndarray,
    colors: np.ndarray,
    focal: float,
    progress_callback=None,
) -> List[SceneInstance]:
    """Full SAM2-based instance mesh pipeline.

    1. Run SAM2 on keyframes -> 2D instance masks
    2. Back-project each mask to 3D using aligned depth maps
    3. Merge overlapping clusters across frames
    4. Clean and mesh each instance cluster
    5. Auto-assign materials
    """
    n_frames = len(frames)

    # Step 1: SAM2 segmentation on keyframes
    step = max(1, n_frames // 6)
    keyframe_indices = list(range(0, n_frames, step))
    log_print(f"[SAM2] Segmenting {len(keyframe_indices)} keyframes...")

    all_frame_masks = SAMSegmenter.segment_frames(
        frames, keyframe_indices=keyframe_indices,
        progress_callback=progress_callback,
    )

    # Step 2: Back-project masks to 3D per keyframe
    all_instance_pts = []
    all_instance_cols = []

    for kf_idx in keyframe_indices:
        masks = all_frame_masks[kf_idx]
        if not masks:
            continue

        if kf_idx >= len(depth_maps) or kf_idx >= len(poses):
            continue

        instance_results = backproject_masks_to_3d(
            kf_idx, masks, frames[kf_idx], depth_maps[kf_idx], poses[kf_idx], focal,
            points, colors, np.full(len(points), kf_idx, dtype=np.int32),
        )

        for pts, cols in instance_results:
            if len(pts) >= 50:
                all_instance_pts.append(pts)
                all_instance_cols.append(cols)

    if not all_instance_pts:
        log_print("[SAM2] No valid instance clusters, falling back to DBSCAN")
        from .core import _build_instance_meshes_from_points
        return _build_instance_meshes_from_points(points, colors)

    log_print(f"[SAM2] {len(all_instance_pts)} instance clusters from 2D masks")

    # Step 3: Merge overlapping clusters across frames
    merged_clusters = _merge_overlapping_clusters(all_instance_pts, all_instance_cols)
    log_print(f"[SAM2] Merged to {len(merged_clusters)} unique instances")

    # Step 4: Build per-instance meshes
    instances = []
    for idx, (cluster_pts, cluster_cols) in enumerate(merged_clusters):
        if progress_callback:
            progress_callback("mesh", idx + 1, len(merged_clusters), 0.0)
        if len(cluster_pts) < 30:
            continue
        try:
            sub_mesh = point_cloud_to_mesh(cluster_pts, cluster_cols)
            material = _auto_assign_material(cluster_pts, sub_mesh)
            instances.append(SceneInstance(
                instance_id=idx,
                label=f"{material}物体{idx + 1}",
                mesh=sub_mesh,
                material_name=material,
            ))
        except Exception as e:
            log_print(f"[SAM2] Failed to mesh instance {idx}: {e}")

    log_print(f"[SAM2] Built {len(instances)} instance meshes")
    return instances


def _merge_overlapping_clusters(
    all_pts: List[np.ndarray],
    all_cols: List[np.ndarray],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Merge instance clusters that likely represent the same object across frames."""
    if len(all_pts) <= 1:
        return list(zip(all_pts, all_cols))

    n = len(all_pts)
    from scipy.spatial import cKDTree

    merged_indices = [{i} for i in range(n)]
    centroids = np.array([pts.mean(axis=0) for pts in all_pts])

    if n > 1 and len(centroids[0]) > 0:
        tree = cKDTree(centroids)
        pairs = tree.query_pairs(r=0.5, output_type="ndarray")
        for i, j in pairs:
            if i >= n or j >= n:
                continue
            gi = next(g for g in merged_indices if i in g)
            gj = next(g for g in merged_indices if j in g)
            if gi is not gj:
                gi.update(gj)
                merged_indices.remove(gj)

    results = []
    for group in merged_indices:
        if len(group) == 1:
            idx = next(iter(group))
            results.append((all_pts[idx], all_cols[idx]))
        else:
            pts = np.concatenate([all_pts[i] for i in group], axis=0)
            cols = np.concatenate([all_cols[i] for i in group], axis=0)
            if len(pts) > 30000:
                idx = np.linspace(0, len(pts) - 1, 30000, dtype=int)
                pts = pts[idx]
                cols = cols[idx]
            results.append((pts, cols))

    return results


def _auto_assign_material(points: np.ndarray, mesh: trimesh.Trimesh) -> str:
    """Heuristic material assignment based on 3D shape properties.

    - Very flat -> stone (石材)
    - Very elongated -> metal (金属)
    - Very small -> ceramic (陶瓷)
    - Moderately flat -> plastic (塑料)
    - Default -> wood (木质)
    """
    if len(points) < 10:
        return "塑料"

    extent = points.max(axis=0) - points.min(axis=0)
    extent_sorted = sorted(extent, reverse=True)
    volume = float(np.prod(extent + 1e-6))

    flatness = extent_sorted[2] / (extent_sorted[0] + 1e-6)
    elongation = extent_sorted[0] / (extent_sorted[1] + 1e-6)

    if flatness < 0.08:
        return "石材"
    if elongation > 4.0:
        return "金属"
    if volume < 1e-4:
        return "陶瓷"
    if 0.3 < flatness < 0.7:
        return "塑料"

    return "木质"


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------
def segment_and_build_instances(
    frames: List[np.ndarray],
    depth_maps: np.ndarray,
    poses: np.ndarray,
    points: np.ndarray,
    colors: np.ndarray,
    focal: float,
    progress_callback=None,
) -> List[SceneInstance]:
    """Entry point: SAM2 segmentation -> 3D back-projection -> instance meshes.

    Falls back to DBSCAN-based clustering if SAM2 fails or produces no results.
    """
    try:
        return build_instance_meshes_from_sam(
            frames, depth_maps, poses, points, colors, focal,
            progress_callback=progress_callback,
        )
    except Exception as e:
        log_print(f"[SAM2] Segmentation failed ({e}), falling back to DBSCAN")
        from .core import _build_instance_meshes_from_points
        return _build_instance_meshes_from_points(points, colors)
