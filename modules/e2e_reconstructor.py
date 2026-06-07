"""End-to-end 3D reconstruction using modern models.

Backends (tried in order):
  1. pycolmap (COLMAP SfM) + Depth-Anything-V2 Large — works now, pip-installable
  2. DUSt3R (dense stereo pointmaps) — optional, requires GitHub clone

All backends output the same (points, colors, poses) tuple consumed by
the downstream mesh / 3DGS modules.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .nerf_reconstructor import (
    _preprocess_for_reconstruction,
    _filter_point_cloud,
    log_print,
)

device = torch.device("cpu")


def _detect_device() -> torch.device:
    """Return the best available torch device with a CUDA usability check."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 10:
            return torch.device("cpu")
        t = torch.zeros(1, device="cuda")
        t = t + t
        return torch.device("cuda")
    except Exception:
        return torch.device("cpu")


device = _detect_device()

# ---------------------------------------------------------------------------
# Backend availability flags
# ---------------------------------------------------------------------------
PYCOLMAP_AVAILABLE = False
try:
    import pycolmap  # noqa: F401

    PYCOLMAP_AVAILABLE = True
except ImportError:
    pass

DUST3R_AVAILABLE = False
try:
    from dust3r.model import AsymmetricCroCo3DStereo  # noqa: F401
    from dust3r.cloud_opt import GlobalAligner  # noqa: F401

    DUST3R_AVAILABLE = True
except ImportError:
    pass


def _dust3r_install_hint() -> str:
    return (
        "DUSt3R 未安装。请手动安装：\n"
        "  git clone --recursive https://github.com/naver/dust3r.git\n"
        "  cd dust3r && pip install -e .\n"
        "模型权重将自动从 HuggingFace 下载（~2.4GB）。\n"
        "如果 GitHub 不可用，可先使用 pycolmap 后端（已就绪）。"
    )


# ---------------------------------------------------------------------------
# Depth Anything V2 Large loader
# ---------------------------------------------------------------------------
class DAv2LargeEstimator:
    """Depth-Anything-V2-Large via HuggingFace (much better than Small)."""

    _model = None
    _processor = None
    _loaded = False

    @classmethod
    def _ensure_loaded(cls):
        if cls._loaded:
            return
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError:
            raise ImportError(
                "transformers 未安装，请运行: pip install transformers"
            )

        model_name = "depth-anything/Depth-Anything-V2-Large-hf"
        try:
            cls._processor = AutoImageProcessor.from_pretrained(model_name)
            cls._model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device)
            cls._model.eval()
            log_print("[DAv2] Loaded: Depth-Anything-V2-Large")
        except Exception as e:
            log_print(f"[DAv2] Large model load failed ({e}), trying Small...")
            model_name = "depth-anything/Depth-Anything-V2-Small-hf"
            cls._processor = AutoImageProcessor.from_pretrained(model_name)
            cls._model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device)
            cls._model.eval()
            log_print("[DAv2] Loaded: Depth-Anything-V2-Small (fallback)")
        cls._loaded = True

    @classmethod
    def estimate_depth(cls, frame_rgb: np.ndarray) -> np.ndarray:
        cls._ensure_loaded()
        h, w = frame_rgb.shape[:2]
        if frame_rgb.dtype in (np.float32, np.float64):
            img = (frame_rgb * 255).astype(np.uint8) if frame_rgb.max() <= 1.0 else frame_rgb.astype(np.uint8)
        else:
            img = frame_rgb

        pil_img = Image.fromarray(img)
        inputs = cls._processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = cls._model(**inputs)
            pred = outputs.predicted_depth

        pred = F.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze()
        return pred.cpu().numpy().astype(np.float32)

    @classmethod
    def estimate_depth_maps(cls, frames: List[np.ndarray],
                            progress_callback=None) -> np.ndarray:
        depth_maps = []
        total = len(frames)
        for i, frame in enumerate(frames):
            depth_maps.append(cls.estimate_depth(frame))
            if progress_callback:
                progress_callback(i + 1, total)
        return np.array(depth_maps)


# ---------------------------------------------------------------------------
# COLMAP SfM backend (via pycolmap)
# ---------------------------------------------------------------------------
class PycolmapSfM:
    """Accurate camera-pose estimation via COLMAP's SfM pipeline."""

    @staticmethod
    def estimate_poses_and_points(
        frames: List[np.ndarray],
        focal: Optional[float] = None,
        shared_camera: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
        """Run COLMAP SfM, return poses + sparse 3D points + camera intrinsics.

        Returns
        -------
        poses : (N, 4, 4) world-to-camera matrices
        sparse_pts : (M, 3) float32 triangulated 3D points
        sparse_colors : (M, 3) float32 [0,1] RGB
        frame_pts : dict[frame_idx → list of (u, v, depth_cam)] for depth alignment
        intrinsics : dict with keys fx, fy, cx, cy, width, height (in COLMAP's image frame)
        """
        if not PYCOLMAP_AVAILABLE:
            raise ImportError("pycolmap 未安装，请运行: pip install pycolmap")

        num_frames = len(frames)
        h, w = frames[0].shape[:2]
        # default fallback intrinsics (matches the synthetic prior in reconstruct())
        default_intrinsics = {
            "fx": 0.5 * w / np.tan(0.5 * np.pi / 3) if focal is None else float(focal),
            "fy": 0.5 * w / np.tan(0.5 * np.pi / 3) if focal is None else float(focal),
            "cx": w / 2.0,
            "cy": h / 2.0,
            "width": w,
            "height": h,
        }
        if num_frames < 2:
            empty = np.zeros((0, 3), dtype=np.float32)
            return (
                np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1)),
                empty,
                empty,
                {},
                default_intrinsics,
            )

        tmp_root = Path(tempfile.mkdtemp(prefix="colmap_"))
        image_dir = tmp_root / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp_root / "database.db"

        try:
            _setup_colmap_input(frames, image_dir)
            _run_colmap_sfm(db_path, image_dir, tmp_root, focal, shared_camera)
            poses, sparse_pts, sparse_colors, frame_pts, intrinsics = _read_colmap_reconstruction(
                tmp_root, num_frames, frames[0].shape[:2], focal
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        if intrinsics is None:
            intrinsics = default_intrinsics
        return poses, sparse_pts, sparse_colors, frame_pts, intrinsics

    @staticmethod
    def estimate_poses(frames, focal=None, shared_camera=True):
        poses, _, _, _, _ = PycolmapSfM.estimate_poses_and_points(frames, focal, shared_camera)
        return poses


def _setup_colmap_input(frames: List[np.ndarray], image_dir: Path):
    """Write frames as JPEG images for COLMAP."""
    for i, frame in enumerate(frames):
        if frame.dtype in (np.float32, np.float64):
            if frame.max() <= 1.0:
                img = (frame * 255).astype(np.uint8)
            else:
                img = frame.astype(np.uint8)
        else:
            img = frame.copy()
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        out_path = image_dir / f"{i:04d}.jpg"
        cv2.imwrite(str(out_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _run_colmap_sfm(db_path: Path, image_dir: Path, output_root: Path,
                    focal: Optional[float] = None, shared_camera: bool = True):
    """Run the complete COLMAP SfM pipeline."""
    import pycolmap

    image_names = sorted([p.name for p in image_dir.glob("*.jpg")])

    # ---- feature extraction ----
    # NOTE: pycolmap 4.x pybind11 rejects extraction_options/reader_options
    # kwargs — pass only camera_mode which is verified working.
    log_print("[COLMAP] Extracting SIFT features...")
    pycolmap.extract_features(
        str(db_path), str(image_dir), image_names,
        camera_mode=pycolmap.CameraMode.SINGLE if shared_camera else pycolmap.CameraMode.AUTO,
    )

    # ---- sequential matching (video-optimized) ----
    # High overlap + loop detection: each frame matches up to 15 neighbours,
    # preventing chain-break when a single frame fails. Loop detection re-connects
    # the end of the sequence back to the start for orbiting camera motions.
    log_print("[COLMAP] Sequential matching (video mode, overlap=15, loop_detect)...")
    seq_opts = pycolmap.SequentialPairingOptions()
    seq_opts.overlap = 15
    seq_opts.quadratic_overlap = True
    seq_opts.loop_detection = True
    seq_opts.loop_detection_period = 15
    seq_opts.loop_detection_num_images = 20
    # Point to vocab tree (auto-downloads on first run if missing)
    vocab_path = Path("models/pretrained/vocab_tree_faiss_flickr100K_words256K.bin")
    if vocab_path.exists():
        seq_opts.vocab_tree_path = str(vocab_path.resolve())
    pycolmap.match_sequential(str(db_path), pairing_options=seq_opts)

    # ---- incremental mapping ----
    log_print("[COLMAP] Incremental mapping...")
    sparse_dir = output_root / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    recs = pycolmap.incremental_mapping(
        str(db_path), str(image_dir), str(sparse_dir),
    )

    if not recs:
        raise RuntimeError("[COLMAP] SfM failed to produce any reconstruction")

    # pycolmap 4.x returns dict[int, Reconstruction]
    if isinstance(recs, dict):
        largest = max(recs.values(), key=lambda r: r.num_reg_images())
    else:
        largest = max(recs, key=lambda r: r.num_reg_images())
    largest.write(str(sparse_dir / "0"))


def _read_colmap_reconstruction(
    output_root: Path,
    num_frames: int,
    image_shape: Tuple[int, int],
    focal: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """Read COLMAP reconstruction: poses + sparse 3D points + intrinsics.

    Returns
    -------
    poses : (N, 4, 4) world-to-camera matrices.  Frames that COLMAP could not
            register are returned as identity (np.eye(4)) and should be SKIPPED
            by downstream consumers (do not fill from neighbours — wrong pose
            corrupts TSDF).
    sparse_pts : (M, 3) float32 triangulated 3D points in world frame
    sparse_colors : (M, 3) float32 [0,1] RGB
    frame_pts : dict[int → list of (u, v, cam_depth)] per-frame depths from
               COLMAP triangulations, for aligning the dense depth maps
    intrinsics : dict with keys fx, fy, cx, cy, width, height (COLMAP image frame)
    """
    import pycolmap

    sparse_dir = output_root / "sparse" / "0"
    if not sparse_dir.exists():
        candidates = list((output_root / "sparse").glob("*"))
        if not candidates:
            raise RuntimeError("[COLMAP] No sparse reconstruction found")
        sparse_dir = candidates[0]

    rec = pycolmap.Reconstruction(str(sparse_dir))
    h, w = image_shape

    # --- poses ---
    poses = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
    registered = 0
    # frame_idx offset for each image_id (needed for per-frame depth query)
    img_id_to_idx = {}

    # --- intrinsics: read from the registered camera (most common case is shared) ---
    intrinsics = None
    try:
        for cam_id, cam in rec.cameras.items():
            fx = float(cam.focal_length_x) if hasattr(cam, "focal_length_x") else float(cam.focal_length)
            fy = float(cam.focal_length_y) if hasattr(cam, "focal_length_y") else fx
            cx = float(cam.principal_point_x) if hasattr(cam, "principal_point_x") else float(cam.width) / 2.0
            cy = float(cam.principal_point_y) if hasattr(cam, "principal_point_y") else float(cam.height) / 2.0
            intrinsics = {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "width": int(cam.width),
                "height": int(cam.height),
            }
            log_print(
                f"[COLMAP] Camera {cam_id}: fx={fx:.1f}, fy={fy:.1f}, "
                f"cx={cx:.1f}, cy={cy:.1f}, size={cam.width}x{cam.height}"
            )
            break  # shared_camera=True → one camera; otherwise we use the first
    except Exception as e:
        log_print(f"[COLMAP] Could not read intrinsics ({e}); using prior")

    if intrinsics is None:
        fallback_focal = float(focal) if focal is not None else 0.9 * max(h, w)
        intrinsics = {
            "fx": fallback_focal,
            "fy": fallback_focal,
            "cx": w / 2.0,
            "cy": h / 2.0,
            "width": w,
            "height": h,
        }

    for image_id in rec.reg_image_ids():
        image = rec.image(image_id)
        if image.name is None:
            continue
        stem = Path(image.name).stem
        try:
            idx = int(stem)
        except ValueError:
            continue
        if idx >= num_frames:
            continue

        cfw = image.cam_from_world()
        R = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t = np.asarray(cfw.translation, dtype=np.float64)
        pose_4x4 = np.eye(4, dtype=np.float64)
        pose_4x4[:3, :3] = R
        pose_4x4[:3, 3] = t
        poses[idx] = pose_4x4
        registered += 1
        img_id_to_idx[image_id] = idx

    log_print(f"[COLMAP] Registered {registered}/{num_frames} frames")
    if registered < 2:
        raise RuntimeError(f"[COLMAP] Only {registered} frames registered")

    # NOTE: we deliberately do NOT fill missing poses. Unregistered frames
    # remain np.eye(4); downstream (TSDF / dense projection) MUST skip them.
    # Filling from neighbours would integrate frames at wrong poses → smear.
    # --- sparse points + per-frame depth samples ---
    sparse_pts_list = []
    sparse_cols_list = []
    # frame_pts[frame_idx] = [(u, v, cam_depth), ...]
    frame_pts: dict = {i: [] for i in range(num_frames)}

    fx_for_proj = intrinsics["fx"]
    fy_for_proj = intrinsics["fy"]
    cx_for_proj = intrinsics["cx"]
    cy_for_proj = intrinsics["cy"]

    for pt3d_id in list(rec.point3D_ids()):
        pt3d = rec.point3D(pt3d_id)
        pos = np.asarray(pt3d.xyz, dtype=np.float32)
        color = np.asarray(pt3d.color, dtype=np.float32) / 255.0
        track = pt3d.track  # pycolmap Track object

        if track.length() < 2:
            continue

        sparse_pts_list.append(pos)
        sparse_cols_list.append(color)

        for elem in track.elements:
            obs_img_id = elem.image_id
            p2d_idx = elem.point2D_idx
            if obs_img_id not in img_id_to_idx:
                continue
            fidx = img_id_to_idx[obs_img_id]
            obs_img = rec.image(obs_img_id)
            cfw = obs_img.cam_from_world()
            R = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
            t_vec = np.asarray(cfw.translation, dtype=np.float64)
            # world point → camera frame
            p_cam = R @ pos + t_vec
            cam_depth = float(p_cam[2])
            if cam_depth <= 0.001:
                continue

            # Get image coordinate via point2D
            if p2d_idx < obs_img.num_points2D():
                p2d = obs_img.point2D(p2d_idx)
                uv = np.array([p2d.xy[0], p2d.xy[1]])
            else:
                # fallback: project (OpenCV convention)
                u = (p_cam[0] / cam_depth) * fx_for_proj + cx_for_proj
                v = (p_cam[1] / cam_depth) * fy_for_proj + cy_for_proj
                uv = np.array([u, v])

            frame_pts[fidx].append((float(uv[0]), float(uv[1]), cam_depth))

    sparse_pts = np.array(sparse_pts_list, dtype=np.float32) if sparse_pts_list else np.zeros((0, 3), dtype=np.float32)
    sparse_colors = np.array(sparse_cols_list, dtype=np.float32) if sparse_cols_list else np.zeros((0, 3), dtype=np.float32)

    log_print(
        f"[COLMAP] {len(sparse_pts)} sparse 3D points, "
        f"{sum(len(v) for v in frame_pts.values())} depth anchors"
    )
    return poses, sparse_pts, sparse_colors, frame_pts, intrinsics


def _align_depth_to_colmap_scale_only(
    depth_maps: np.ndarray,
    poses: np.ndarray,
    frame_pts: dict,
    focal: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Rescale relative depth maps to match COLMAP's metric scale.

    Uses RANSAC to estimate a robust global scale, rejecting outlier anchors
    from incorrect COLMAP triangulations. Then applies edge-aware bilateral
    filtering to each aligned depth map to suppress noise while preserving
    object boundaries.
    """
    # --- collect all anchors across all frames ---
    all_dmap = []
    all_colmap_z = []
    for fidx, anchors in frame_pts.items():
        if fidx >= len(depth_maps):
            continue
        depth_map = depth_maps[fidx]
        for u, v, cam_z in anchors:
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < w and 0 <= vi < h:
                d_val = float(depth_map[vi, ui])
                if d_val > 0.001 and np.isfinite(d_val) and cam_z > 0.001:
                    all_dmap.append(d_val)
                    all_colmap_z.append(cam_z)

    # --- RANSAC robust global scale ---
    global_scale = None
    n_anchors = len(all_dmap)
    if n_anchors >= 20:
        all_dmap = np.array(all_dmap, dtype=np.float64)
        all_colmap_z = np.array(all_colmap_z, dtype=np.float64)
        ratios = all_colmap_z / (all_dmap + 1e-6)
        log_ratios = np.log(np.clip(ratios, 1e-6, 1e6))

        # RANSAC: find consensus scale
        best_inliers = 0
        best_scale = float(np.median(ratios))
        n_iter = min(200, max(50, n_anchors // 2))
        for _ in range(n_iter):
            # Random subset of 5 anchors
            idx = np.random.choice(n_anchors, min(30, n_anchors), replace=False)
            candidate = float(np.median(ratios[idx]))
            # Count inliers: ratio within ±30% of candidate
            inlier_mask = np.abs(ratios - candidate) / (candidate + 1e-6) < 0.3
            n_inliers = int(np.sum(inlier_mask))
            if n_inliers > best_inliers:
                best_inliers = n_inliers
                best_scale = float(np.median(ratios[inlier_mask]))

        inlier_pct = best_inliers / n_anchors * 100
        global_scale = max(best_scale, 1e-6)
        log_print(
            f"[E2E] RANSAC depth scale (DAv2→COLMAP): {global_scale:.3f} "
            f"(inliers: {best_inliers}/{n_anchors} = {inlier_pct:.0f}%)"
        )
    elif n_anchors >= 10:
        all_dmap = np.array(all_dmap, dtype=np.float64)
        all_colmap_z = np.array(all_colmap_z, dtype=np.float64)
        ratios = all_colmap_z / (all_dmap + 1e-6)
        global_scale = float(np.median(ratios))
        global_scale = max(global_scale, 1e-6)
        log_print(f"[E2E] Global depth scale (DAv2→COLMAP): {global_scale:.3f}")

    aligned = np.zeros_like(depth_maps, dtype=np.float32)

    for fidx in range(len(depth_maps)):
        depth_map = depth_maps[fidx].copy()
        anchors = frame_pts.get(fidx, [])

        if global_scale is not None:
            scaled = depth_map * global_scale
        elif len(anchors) >= 3:
            dmap_vals, colmap_vals = [], []
            for u, v, cam_z in anchors:
                ui, vi = int(round(u)), int(round(v))
                if 0 <= ui < w and 0 <= vi < h:
                    d_val = float(depth_map[vi, ui])
                    if d_val > 0.001 and np.isfinite(d_val):
                        dmap_vals.append(d_val)
                        colmap_vals.append(cam_z)
            if len(dmap_vals) >= 3:
                scale = float(np.median(np.array(colmap_vals) / (np.array(dmap_vals) + 1e-6)))
                scaled = depth_map * max(scale, 1e-6)
            else:
                scaled = depth_map
        else:
            scaled = depth_map

        # Edge-aware bilateral filter to suppress depth noise
        scaled = cv2.bilateralFilter(scaled, d=9, sigmaColor=0.03, sigmaSpace=15)

        aligned[fidx] = scaled

    return aligned


def _depth_feature(values: np.ndarray, mode: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if mode == "inverse":
        return 1.0 / np.clip(values, 1e-6, None)
    return values


def _fit_depth_transform(
    raw_depth: np.ndarray,
    metric_depth: np.ndarray,
    mode: str,
    rng: Optional[np.random.Generator] = None,
    b_zero: bool = True,
) -> Optional[dict]:
    """Fit metric_depth ~= a * feature(raw_depth) + b with RANSAC.

    When b_zero=True (default), forces b=0, fitting metric = a * feature(raw)
    via the closed-form scale-only LS solution.  This is critical for the
    pycolmap path: a non-zero `b` can produce small (or negative) aligned
    depths that survive the > 1e-6 filter and pollute TSDF / dense projection.
    """
    raw_depth = np.asarray(raw_depth, dtype=np.float64)
    metric_depth = np.asarray(metric_depth, dtype=np.float64)
    valid = (
        np.isfinite(raw_depth)
        & np.isfinite(metric_depth)
        & (raw_depth > 1e-6)
        & (metric_depth > 1e-6)
    )
    if int(np.sum(valid)) < 3:
        return None

    x = _depth_feature(raw_depth[valid], mode)
    y = metric_depth[valid]
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    n = len(x)
    if n < 3 or float(np.std(x)) < 1e-10:
        return None

    if rng is None:
        rng = np.random.default_rng(12345)

    def fit_line(sample_mask: np.ndarray) -> Optional[Tuple[float, float]]:
        sample_count = int(np.sum(sample_mask))
        if sample_count < (1 if b_zero else 2):
            return None
        if b_zero:
            xs = x[sample_mask]
            ys = y[sample_mask]
            denom = float(np.sum(xs * xs))
            if denom < 1e-12:
                return None
            a = float(np.sum(xs * ys)) / denom
            b = 0.0
        else:
            A = np.column_stack([x[sample_mask], np.ones(sample_count)])
            try:
                a, b = np.linalg.lstsq(A, y[sample_mask], rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
        if not np.isfinite(a) or not np.isfinite(b):
            return None
        return float(a), float(b)

    all_mask = np.ones(n, dtype=bool)
    candidates = [fit_line(all_mask)]
    sample_size = 1 if b_zero else 2
    for _ in range(min(250, max(60, n // 2))):
        idx = rng.choice(n, sample_size, replace=False)
        sample_mask = np.zeros(n, dtype=bool)
        sample_mask[idx] = True
        candidates.append(fit_line(sample_mask))

    best = None
    for candidate in candidates:
        if candidate is None:
            continue
        a, b = candidate
        if b_zero and a <= 0:
            continue  # negative scale → invalid mapping
        pred = a * x + b
        positive = np.isfinite(pred) & (pred > 1e-6)
        if int(np.sum(positive)) < 3:
            continue
        rel_err = np.full(n, np.inf, dtype=np.float64)
        rel_err[positive] = np.abs(pred[positive] - y[positive]) / (y[positive] + 1e-6)
        inliers = positive & (rel_err < 0.30)
        inlier_count = int(np.sum(inliers))
        if inlier_count >= 3:
            refined = fit_line(inliers)
            if refined is not None:
                a, b = refined
                if not (b_zero and a <= 0):
                    pred = a * x + b
                    positive = np.isfinite(pred) & (pred > 1e-6)
                    rel_err = np.full(n, np.inf, dtype=np.float64)
                    rel_err[positive] = np.abs(pred[positive] - y[positive]) / (y[positive] + 1e-6)
                    inliers = positive & (rel_err < 0.30)
                    inlier_count = int(np.sum(inliers))

        if int(np.sum(positive)) < 3:
            continue
        median_rel = float(np.median(rel_err[positive]))
        p75_rel = float(np.percentile(rel_err[positive], 75))
        score = (inlier_count, -median_rel, -p75_rel)
        if best is None or score > best["score"]:
            best = {
                "mode": mode,
                "a": float(a),
                "b": float(b),
                "inliers": inlier_count,
                "total": n,
                "median_rel": median_rel,
                "p75_rel": p75_rel,
                "score": score,
            }

    return best


def _apply_depth_transform(depth_map: np.ndarray, transform: Optional[dict]) -> np.ndarray:
    if transform is None:
        return depth_map.astype(np.float32, copy=True)

    depth = depth_map.astype(np.float32, copy=False)
    feature = _depth_feature(depth, transform["mode"])
    aligned = transform["a"] * feature + transform["b"]
    valid = np.isfinite(depth) & (depth > 1e-6) & np.isfinite(aligned) & (aligned > 1e-6)
    aligned = np.where(valid, aligned, 0.0).astype(np.float32)

    good = aligned[aligned > 1e-6]
    if len(good) > 100:
        sigma_color = max(0.03, float(np.median(good)) * 0.015)
        aligned = cv2.bilateralFilter(aligned, d=7, sigmaColor=sigma_color, sigmaSpace=13)
        aligned = np.where(valid, aligned, 0.0).astype(np.float32)

    return aligned


def _collect_depth_anchors(depth_maps: np.ndarray, frame_pts: dict, h: int, w: int):
    per_frame = {}
    all_dmap = []
    all_colmap_z = []
    for fidx, anchors in frame_pts.items():
        if fidx >= len(depth_maps):
            continue
        depth_map = depth_maps[fidx]
        d_vals = []
        z_vals = []
        for u, v, cam_z in anchors:
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < w and 0 <= vi < h:
                d_val = float(depth_map[vi, ui])
                if d_val > 1e-6 and np.isfinite(d_val) and cam_z > 1e-6:
                    d_vals.append(d_val)
                    z_vals.append(float(cam_z))
        if d_vals:
            per_frame[fidx] = (
                np.array(d_vals, dtype=np.float64),
                np.array(z_vals, dtype=np.float64),
            )
            all_dmap.extend(d_vals)
            all_colmap_z.extend(z_vals)
    return (
        per_frame,
        np.array(all_dmap, dtype=np.float64),
        np.array(all_colmap_z, dtype=np.float64),
    )


def _choose_depth_transform(
    raw_depth: np.ndarray,
    metric_depth: np.ndarray,
    preferred_mode: Optional[str] = None,
) -> Optional[dict]:
    rng = np.random.default_rng(20240531)
    modes = [preferred_mode] if preferred_mode else ["direct", "inverse"]
    candidates = []
    for mode in modes:
        if mode is None:
            continue
        fit = _fit_depth_transform(raw_depth, metric_depth, mode, rng=rng)
        if fit is not None:
            candidates.append(fit)
    if not candidates:
        return None
    return min(candidates, key=lambda c: (c["median_rel"], c["p75_rel"], -c["inliers"]))


def _align_depth_to_colmap(
    depth_maps: np.ndarray,
    poses: np.ndarray,
    frame_pts: dict,
    focal: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Align relative depth maps to COLMAP camera-depth anchors."""
    per_frame, all_dmap, all_colmap_z = _collect_depth_anchors(depth_maps, frame_pts, h, w)
    n_anchors = len(all_dmap)
    global_transform = None

    if n_anchors >= 10:
        global_transform = _choose_depth_transform(all_dmap, all_colmap_z)
        if global_transform is not None:
            inlier_pct = global_transform["inliers"] / max(global_transform["total"], 1) * 100.0
            log_print(
                "[E2E] Depth alignment: "
                f"mode={global_transform['mode']}, "
                f"a={global_transform['a']:.4g}, b={global_transform['b']:.4g}, "
                f"median_rel={global_transform['median_rel']:.3f}, "
                f"inliers={global_transform['inliers']}/{global_transform['total']} ({inlier_pct:.0f}%)"
            )

    if global_transform is None and n_anchors >= 3:
        ratios = all_colmap_z / (all_dmap + 1e-6)
        scale = float(np.median(ratios))
        global_transform = {
            "mode": "direct",
            "a": max(scale, 1e-6),
            "b": 0.0,
            "median_rel": 1.0,
            "p75_rel": 1.0,
            "inliers": 0,
            "total": n_anchors,
        }
        log_print(f"[E2E] Depth alignment fallback scale={global_transform['a']:.4g}")

    aligned = np.zeros_like(depth_maps, dtype=np.float32)
    for fidx in range(len(depth_maps)):
        transform = global_transform
        anchors = per_frame.get(fidx)
        if anchors is not None and transform is not None and len(anchors[0]) >= 20:
            local = _choose_depth_transform(
                anchors[0],
                anchors[1],
                preferred_mode=transform["mode"],
            )
            if local is not None and local["median_rel"] <= transform["median_rel"] * 1.25:
                transform = local
        aligned[fidx] = _apply_depth_transform(depth_maps[fidx], transform)

    return aligned


def _fill_missing_poses(poses: np.ndarray, num_frames: int) -> np.ndarray:
    """Fill any poses that were not registered by COLMAP."""
    valid_idx = []
    for i in range(num_frames):
        if not np.allclose(poses[i], np.eye(4)):
            valid_idx.append(i)

    if len(valid_idx) == 0:
        return poses
    if len(valid_idx) >= num_frames:
        return poses

    for i in range(num_frames):
        if np.allclose(poses[i], np.eye(4)):
            # Find nearest valid pose
            distances = [abs(i - v) for v in valid_idx]
            nearest = valid_idx[np.argmin(distances)]
            poses[i] = poses[nearest].copy()

    return poses


# ---------------------------------------------------------------------------
# DUSt3R backend (optional — requires GitHub clone)
# ---------------------------------------------------------------------------
class DUSt3RBackend:
    """Dense stereo reconstruction via DUSt3R.

    This requires the dust3r package to be installed from source:
        git clone --recursive https://github.com/naver/dust3r.git
        cd dust3r && pip install -e .
    """

    def __init__(self):
        if not DUST3R_AVAILABLE:
            raise ImportError(_dust3r_install_hint())
        self.model = None
        self._loaded = False

    def _ensure_loaded(self, model_name: str = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"):
        if self._loaded:
            return
        from dust3r.model import AsymmetricCroCo3DStereo
        log_print(f"[DUSt3R] Loading model from {model_name}...")
        self.model = AsymmetricCroCo3DStereo.from_pretrained(model_name).to(device)
        self.model.eval()
        self._loaded = True
        log_print("[DUSt3R] Model loaded")

    def reconstruct(self, frames: List[np.ndarray],
                    progress_callback=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run DUSt3R on all consecutive pairs, then globally align."""
        self._ensure_loaded()

        num_frames = len(frames)
        if num_frames < 2:
            raise ValueError("Need at least 2 frames for DUSt3R")

        # Preprocess: resize to 512
        processed = []
        for f in frames:
            h, w = f.shape[:2]
            scale = 512 / max(h, w)
            nh, nw = int(h * scale), int(w * scale)
            processed.append(cv2.resize(f, (nw, nh)))

        # Run DUSt3R on consecutive pairs
        all_views = []
        for i in range(num_frames - 1):
            if progress_callback:
                progress_callback("dust3r", i + 1, num_frames - 1, 0.0)
            views = self._process_pair(processed[i], processed[i + 1])
            all_views.append(views)

        # Global alignment
        log_print("[DUSt3R] Running global alignment...")
        from dust3r.cloud_opt import GlobalAligner
        aligner = GlobalAligner(all_views, device=device)
        aligner.compute_global_alignment(niter=300)

        # Collect fused point cloud
        pts, cols = self._fuse_point_cloud(aligner, frames)
        poses = self._extract_poses(aligner, num_frames)

        return pts, cols, poses

    def _process_pair(self, img1, img2):
        """Run DUSt3R on a single pair."""
        from dust3r.utils.image import load_images
        # Convert to dict format expected by DUSt3R
        view1 = {"img": torch.from_numpy(img1).permute(2, 0, 1).float().to(device) / 255.0,
                 "true_shape": torch.tensor(img1.shape[:2]).to(device)}
        view2 = {"img": torch.from_numpy(img2).permute(2, 0, 1).float().to(device) / 255.0,
                 "true_shape": torch.tensor(img2.shape[:2]).to(device)}

        with torch.no_grad():
            pred1, pred2 = self.model(view1, view2)

        return {"view1": view1, "view2": view2, "pred1": pred1, "pred2": pred2}

    def _fuse_point_cloud(self, aligner, frames):
        """Fuse aligned point clouds into a single dense cloud."""
        # For now, use the first frame's aligned pointmap as reference
        # and sample uniformly.
        imgs = aligner.imgs
        pts3d = aligner.get_pts3d()  # aligned 3D points from all views
        conf = aligner.get_conf()    # confidence scores

        all_pts = []
        all_cols = []

        for i, (pts, c, img) in enumerate(zip(pts3d, conf, imgs)):
            pts_np = pts.detach().cpu().numpy().reshape(-1, 3)
            conf_np = c.detach().cpu().numpy().ravel()
            mask = conf_np > 0.3
            if np.sum(mask) < 100:
                continue

            # Sample based on confidence
            valid_pts = pts_np[mask]
            max_pts_per_view = 50000
            if len(valid_pts) > max_pts_per_view:
                idx = np.linspace(0, len(valid_pts) - 1, max_pts_per_view, dtype=int)
                valid_pts = valid_pts[idx]
                mask_idx = np.where(mask)[0][idx]
            else:
                mask_idx = np.where(mask)[0]

            all_pts.append(valid_pts)

            # Sample colors from DUSt3R-resized image (same resolution as pts3d)
            if i < len(imgs):
                img_ref = imgs[i]
                if hasattr(img_ref, 'detach'):
                    img_np = img_ref.detach().cpu().numpy()
                else:
                    img_np = np.array(img_ref)
                if img_np.ndim == 3 and img_np.shape[0] == 3:
                    img_np = img_np.transpose(1, 2, 0)
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                h, w = img_np.shape[:2]
                yy = mask_idx // w
                xx = mask_idx % w
                valid_mask = (yy < h) & (xx < w)
                cols = img_np[yy[valid_mask], xx[valid_mask]].astype(np.float32) / 255.0
                all_cols.append(cols)

        if not all_pts:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        pts = np.concatenate(all_pts, axis=0)
        cols = np.concatenate(all_cols, axis=0) if all_cols else np.ones_like(pts)

        if len(pts) > 500000:
            idx = np.linspace(0, len(pts) - 1, 500000, dtype=int)
            pts = pts[idx]
            cols = cols[idx]

        return pts.astype(np.float32), cols.astype(np.float32)

    def _extract_poses(self, aligner, num_frames):
        """Extract camera poses from aligned DUSt3R output."""
        # DUSt3R outputs poses in camera-to-world format
        poses = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
        cam_to_world = aligner.get_im_poses()  # list of 4×4 tensors

        for i, c2w in enumerate(cam_to_world):
            if i >= num_frames:
                break
            mat = c2w.detach().cpu().numpy()
            poses[i] = np.linalg.inv(mat)  # camera-to-world → world-to-camera

        return poses


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------
class EndToEndReconstructor:
    """High-level reconstructor that picks the best available backend."""

    def __init__(self, backend: str = "auto"):
        """
        Args:
            backend: "pycolmap", "dust3r", or "auto" (tries DUSt3R first,
                     falls back to pycolmap).
        """
        self.backend = backend
        self._dav2 = DAv2LargeEstimator

    def reconstruct(
        self,
        frames: List[np.ndarray],
        progress_callback: Optional[Callable[[str, int, int, float], None]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[dict], Optional[np.ndarray]]:
        """
        Returns:
            points: (N, 3) float32 world-frame point cloud
            colors: (N, 3) float32 [0,1] RGB
            poses:  (num_frames, 4, 4) float64 world-to-camera matrices.
                    Frames not registered by COLMAP are returned as np.eye(4)
                    and downstream consumers must skip them.
            depth_maps: (num_frames, H, W) aligned depth maps if pycolmap backend; else None
            intrinsics: dict(fx, fy, cx, cy, width, height) — image space the depth maps were
                        aligned in. None for non-pycolmap backends.
            valid_pose_mask: (num_frames,) bool — True where COLMAP registered the frame.
        """
        frames_processed = _preprocess_for_reconstruction(frames)

        # Downsample for speed while keeping enough resolution for SIFT
        h, w = frames_processed[0].shape[:2]
        max_dim = 1280
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frames_processed = [cv2.resize(f, (new_w, new_h)) for f in frames_processed]
            h, w = new_h, new_w

        focal = 0.5 * w / np.tan(0.5 * np.pi / 3)

        # --- depth estimation ---
        log_print("[E2E] Estimating depth with Depth-Anything-V2...")
        if progress_callback:
            progress_callback("depth", 0, len(frames_processed), 0.0)
        depth_maps = self._dav2.estimate_depth_maps(
            frames_processed,
            progress_callback=lambda cur, tot: progress_callback("depth", cur, tot, 0.0)
            if progress_callback else None,
        )
        # depth_maps are relative (arbitrary scale) — will be aligned to COLMAP metric scale below

        # --- pose estimation ---
        backend_used = self._resolve_backend()
        log_print(f"[E2E] Backend: {backend_used}")

        if progress_callback:
            progress_callback("pose", 0, 1, 0.0)

        intrinsics = None
        valid_pose_mask = None

        if backend_used == "dust3r":
            dust3r = DUSt3RBackend()
            points, colors, poses = dust3r.reconstruct(
                frames_processed, progress_callback=progress_callback
            )
            valid_pose_mask = np.ones(len(poses), dtype=bool)
        else:
            # COLMAP SfM — returns poses, sparse 3D points + COLMAP-optimised intrinsics
            poses, sparse_pts, sparse_colors, sparse_frame_pts, intrinsics = (
                PycolmapSfM.estimate_poses_and_points(frames_processed, focal=focal)
            )
            # frames where COLMAP failed are still np.eye(4)
            valid_pose_mask = np.array(
                [not np.allclose(p, np.eye(4)) for p in poses], dtype=bool
            )

        if progress_callback:
            progress_callback("pose", 1, 1, 0.0)

        if backend_used == "pycolmap":
            # Align depth scale to COLMAP metric using triangulated sparse points
            depth_maps = _align_depth_to_colmap(
                depth_maps, poses, sparse_frame_pts, focal, h, w
            )
            foreground_masks = estimate_foreground_masks(frames_processed, depth_maps)
            if foreground_masks:
                coverage = [float(np.mean(m)) for m in foreground_masks if m is not None]
                if coverage:
                    log_print(f"[E2E] Foreground mask coverage: {np.mean(coverage):.1%}")

            # Dense projection: depth maps → world-frame point cloud
            # Use COLMAP's optimised intrinsics (NOT the synthetic prior)
            points, colors = _project_depth_to_3d(
                frames_processed,
                depth_maps,
                poses,
                intrinsics=intrinsics,
                masks=foreground_masks,
                valid_pose_mask=valid_pose_mask,
            )

            # Merge sparse COLMAP points (high accuracy) with dense depth points
            if len(sparse_pts) > 0:
                points = np.concatenate([sparse_pts, points], axis=0)
                colors = np.concatenate([sparse_colors, colors], axis=0)

        # --- filter (only for very dense clouds; use scene-relative params) ---
        if len(points) > 200000:
            scene_extent = _compute_scene_extent(points)
            cfg = {
                "enable_statistical": True,
                "statistical_nb_neighbors": 30,
                "statistical_std_ratio": 3.0,
                "enable_radius": True,
                "radius_nb_points": 6,
                "radius_radius": scene_extent * 0.005,
                "enable_voxel": True,
                "voxel_size": scene_extent * 0.002,
            }
            points, colors = _filter_point_cloud(points, colors, config=cfg)

        log_print(
            f"[E2E] Reconstruction done: {len(points)} points, "
            f"{int(np.sum(valid_pose_mask)) if valid_pose_mask is not None else len(poses)} valid poses, "
            f"backend={backend_used}"
        )
        # Stash diagnostic counters on the class so reconstruct_e2e can pick them up
        try:
            EndToEndReconstructor._last_diagnostics = {
                "backend": backend_used,
                "num_frames": len(frames),
                "num_registered": int(np.sum(valid_pose_mask)) if valid_pose_mask is not None else len(poses),
                "num_points": int(len(points)),
                "intrinsics": dict(intrinsics) if intrinsics else None,
            }
        except Exception:
            EndToEndReconstructor._last_diagnostics = {}
        return (
            points,
            colors,
            poses,
            depth_maps if backend_used == "pycolmap" else None,
            intrinsics,
            valid_pose_mask,
        )

    def _resolve_backend(self) -> str:
        if self.backend == "dust3r":
            if not DUST3R_AVAILABLE:
                raise ImportError(_dust3r_install_hint())
            return "dust3r"
        if self.backend == "pycolmap":
            if not PYCOLMAP_AVAILABLE:
                raise ImportError("pycolmap 未安装，请运行: pip install pycolmap")
            return "pycolmap"
        # "auto"
        if DUST3R_AVAILABLE:
            return "dust3r"
        if PYCOLMAP_AVAILABLE:
            return "pycolmap"
        raise ImportError(
            "没有可用的重建后端。请安装 pycolmap（pip install pycolmap）"
            "或 DUSt3R（git clone + pip install -e .）"
        )


def _compute_scene_extent(points: np.ndarray) -> float:
    """Estimate scene size from point cloud extent."""
    if len(points) < 10:
        return 1.0
    pts_center = points.mean(axis=0)
    dists = np.linalg.norm(points - pts_center, axis=1)
    return float(np.percentile(dists, 90)) * 2.0 + 1e-6


def _frame_to_uint8_rgb(frame: np.ndarray, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    if frame.dtype in (np.float32, np.float64):
        img = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) if frame.max() <= 1.5 else np.clip(frame, 0, 255).astype(np.uint8)
    else:
        img = frame.astype(np.uint8, copy=False)
    if size is not None and img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return img


def _rgb_object_saliency_mask(frame_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Estimate a tight object mask from color, contrast, and edges.

    This is intentionally model-free.  It is used as a refinement on top of the
    depth mask, so false negatives are safer than letting large background
    planes into fusion.
    """
    h, w = frame_rgb.shape[:2]
    if h < 32 or w < 32:
        return None

    img = _frame_to_uint8_rgb(frame_rgb)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    edge_dilated = cv2.dilate(
        (edges > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ) > 0

    yy, xx = np.mgrid[0:h, 0:w]
    center_x = w * 0.42
    center_y = h * 0.58
    central = (((xx - center_x) / (w * 0.40)) ** 2 + ((yy - center_y) / (h * 0.46)) ** 2) < 1.0
    not_border = (xx > w * 0.03) & (xx < w * 0.82) & (yy > h * 0.06) & (yy < h * 0.96)
    if int(np.sum(central & not_border)) < 100:
        return None

    border = max(8, int(min(h, w) * 0.04))
    border_pixels = np.concatenate(
        [
            img[:border].reshape(-1, 3),
            img[-border:].reshape(-1, 3),
            img[:, :border].reshape(-1, 3),
            img[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_median = np.median(border_pixels, axis=0)
    color_dist = np.linalg.norm(img.astype(np.float32) - bg_median, axis=2)

    central_lightness = lightness[central & not_border]
    if len(central_lightness) < 100:
        return None
    dark_core = (lightness < np.percentile(central_lightness, 30)) & central & not_border
    edge_core = (lightness < np.percentile(central_lightness, 43)) & edge_dilated & central & not_border

    saliency = (
        0.55 * color_dist / (np.percentile(color_dist, 95) + 1e-6)
        + 0.30 * (cv2.GaussianBlur(edges, (5, 5), 0).astype(np.float32) / 255.0)
        + 0.15 * saturation / (np.percentile(saturation, 95) + 1e-6)
    )
    saliency = np.clip(saliency, 0.0, 1.0)
    saliency_core = saliency[central & not_border]
    saliency_mask = saliency >= max(0.24, float(np.percentile(saliency_core, 68)))

    candidate = (dark_core | edge_core | saliency_mask) & central & not_border
    # Bright, flat lower regions are usually floor/desktop, not the chair body.
    candidate &= ~(
        (lightness > np.percentile(lightness, 72))
        & (cv2.GaussianBlur(edges, (5, 5), 0) < 10)
        & (yy > h * 0.54)
    )

    candidate_u8 = (candidate.astype(np.uint8) * 255)
    candidate_u8 = cv2.morphologyEx(
        candidate_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    candidate_u8 = cv2.morphologyEx(
        candidate_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (candidate_u8 > 0).astype(np.uint8), connectivity=8
    )
    scored = []
    min_area = max(80, int(h * w * 0.00035))
    global_dark_cut = float(np.percentile(lightness, 48))
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, bw, bh, _ = stats[label]
        comp = labels == label
        cx, cy = centroids[label]
        center_dist = ((cx - center_x) / (w * 0.45)) ** 2 + ((cy - center_y) / (h * 0.50)) ** 2
        shape_score = min(2.0, max(0.35, bh / max(float(bw), 1.0)))
        edge_mean = float(np.mean(edges[comp] > 0))
        dark_frac = float(np.mean(lightness[comp] < global_dark_cut))
        contrast = float(np.mean(color_dist[comp]) / (np.percentile(color_dist, 95) + 1e-6))
        score = area * (0.75 + 1.35 * edge_mean + 0.85 * dark_frac + 0.35 * contrast)
        score *= shape_score * max(0.12, 1.35 - center_dist)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            score *= 0.15
        scored.append((score, label, (int(x), int(y), int(bw), int(bh))))

    if not scored:
        return None

    scored.sort(reverse=True)
    best_score, _, best_box = scored[0]
    bx, by, bw, bh = best_box
    selected = np.zeros((h, w), dtype=bool)
    for score, label, box in scored[:12]:
        x, y, cw, ch = box
        near_best = (
            x < bx + bw + w * 0.06
            and x + cw > bx - w * 0.06
            and y < by + bh + h * 0.08
            and y + ch > by - h * 0.08
        )
        if score >= best_score * 0.055 or (near_best and score >= best_score * 0.018):
            selected |= labels == label

    if float(np.mean(selected)) < 0.006:
        return None

    selected = cv2.dilate(
        selected.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    ) > 0
    return selected


def _depth_valley_cutoff(depth_values: np.ndarray, max_percentile: float) -> float:
    """Find the natural depth cutoff between foreground and background.

    See foreground_masks._depth_valley_cutoff for the rationale; duplicated
    here so this module's version of estimate_foreground_masks stays in sync.
    """
    if len(depth_values) < 200:
        return float(np.percentile(depth_values, max_percentile))

    # Histogram over the full sensible range (1%-99.5%) so we can see both
    # foreground and background humps even when one dominates.
    p_lo = float(np.percentile(depth_values, 1.0))
    p_hi_full = float(np.percentile(depth_values, 99.5))
    p_cap = float(np.percentile(depth_values, max_percentile))
    if p_hi_full - p_lo < 1e-6:
        return p_cap

    n_bins = 60
    hist, edges = np.histogram(depth_values, bins=n_bins, range=(p_lo, p_hi_full))
    smooth = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    if smooth.max() <= 0:
        return p_cap

    peak_thr = smooth.max() * 0.15
    peaks = []
    if smooth[0] >= peak_thr and smooth[0] >= smooth[1]:
        peaks.append(0)
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= peak_thr and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            peaks.append(i)
    if smooth[-1] >= peak_thr and smooth[-1] >= smooth[-2]:
        peaks.append(len(smooth) - 1)
    if len(peaks) >= 2:
        merged = [peaks[0]]
        for p in peaks[1:]:
            if p - merged[-1] >= 4:
                merged.append(p)
        peaks = merged

    if len(peaks) < 2:
        return p_cap

    # Look for the leftmost (peak_left, peak_right) pair with a real valley
    # (≤ 50% of the smaller peak); this filters Gaussian-shoulder noise.
    chosen = None
    for li in range(len(peaks)):
        for ri in range(li + 1, len(peaks)):
            pl, pr = peaks[li], peaks[ri]
            valley_min = float(np.min(smooth[pl + 1: pr]))
            min_peak = float(min(smooth[pl], smooth[pr]))
            if valley_min <= min_peak * 0.5:
                chosen = (pl, pr)
                break
        if chosen is not None:
            break
    if chosen is None:
        return p_cap

    p_left, p_right = chosen
    valley_idx = p_left + int(np.argmin(smooth[p_left + 1: p_right])) + 1
    cutoff = float(0.5 * (edges[valley_idx] + edges[valley_idx + 1]))
    return min(cutoff, p_cap)


def estimate_foreground_masks(frames, depth_maps, max_depth_percentile: float = 85.0):
    """Estimate object-centric masks from aligned depth maps and RGB cues.

    The uploaded videos are usually object captures, not full room scans.  This
    keeps near, central, visually salient regions and removes strong background
    planes before dense projection / TSDF fusion.

    `max_depth_percentile=85` (was 64) widens the kept range so the back side
    of an orbited chair isn't masked out on far-side viewpoints; the bimodal
    valley detector tightens it again whenever there is a clear gap between
    object and background depths.
    """
    masks = []
    for i, depth in enumerate(depth_maps):
        h, w = depth.shape[:2]
        finite = np.isfinite(depth) & (depth > 1e-6)
        if int(np.sum(finite)) < 500:
            masks.append(np.ones((h, w), dtype=bool))
            continue

        vals = depth[finite]
        near_cut = _depth_valley_cutoff(vals, max_depth_percentile)
        low_cut = float(np.percentile(vals, 0.5))
        mask = finite & (depth <= near_cut) & (depth >= low_cut)

        border_x = max(4, int(w * 0.025))
        border_y = max(4, int(h * 0.025))
        mask[:, :border_x] = False
        mask[:, w - border_x:] = False
        mask[:border_y, :] = False
        mask[h - border_y:, :] = False

        mask_u8 = (mask.astype(np.uint8) * 255)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel, iterations=1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (mask_u8 > 0).astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            masks.append(mask_u8 > 0)
            continue

        center_mask = np.zeros((h, w), dtype=bool)
        x0, x1 = int(w * 0.16), int(w * 0.84)
        y0, y1 = int(h * 0.06), int(h * 0.94)
        center_mask[y0:y1, x0:x1] = True

        scored = []
        min_area = max(200, int(h * w * 0.0015))
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = labels == label
            overlap = float(np.sum(comp & center_mask)) / max(area, 1)
            cx, cy = centroids[label]
            center_dist = np.sqrt(((cx - w / 2) / (w / 2)) ** 2 + ((cy - h / 2) / (h / 2)) ** 2)
            if overlap < 0.03 and center_dist > 0.85:
                continue
            score = area * (0.55 + 2.0 * overlap) * max(0.25, 1.4 - center_dist)
            scored.append((score, label))

        if not scored:
            selected = mask_u8 > 0
        else:
            scored.sort(reverse=True)
            best = scored[0][0]
            keep_labels = [label for score, label in scored[:5] if score >= best * 0.18]
            selected = np.isin(labels, keep_labels)

        if float(np.mean(selected)) < 0.015:
            selected = mask_u8 > 0

        if frames is not None and i < len(frames):
            rgb_mask = _rgb_object_saliency_mask(_frame_to_uint8_rgb(frames[i], size=(h, w)))
            if rgb_mask is not None:
                rgb_coverage = float(np.mean(rgb_mask))
                if 0.006 <= rgb_coverage <= 0.55:
                    rgb_dilated = cv2.dilate(
                        rgb_mask.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                        iterations=1,
                    ) > 0
                    refined = selected & rgb_dilated
                    # If depth and RGB agree, trust the tighter intersection.
                    if float(np.mean(refined)) >= 0.008:
                        selected = refined
                    elif float(np.mean(selected & rgb_mask)) >= rgb_coverage * 0.12:
                        selected = (selected & rgb_dilated) | rgb_mask

        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        selected = cv2.dilate(selected.astype(np.uint8), dilate_kernel, iterations=1) > 0
        masks.append(selected)

    return masks


def _select_projection_indices(valid: np.ndarray, frame: np.ndarray, max_count: int) -> np.ndarray:
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) <= max_count:
        return valid_indices

    img = _frame_to_uint8_rgb(frame)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(
        (cv2.Canny(gray, 30, 100) > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ).reshape(-1) > 0
    edge_indices = np.flatnonzero(valid & edges)
    edge_budget = min(len(edge_indices), max(1, max_count // 3))
    if edge_budget > 0:
        edge_indices = edge_indices[np.linspace(0, len(edge_indices) - 1, edge_budget, dtype=int)]
    else:
        edge_indices = np.zeros((0,), dtype=np.int64)

    remaining_budget = max_count - len(edge_indices)
    if remaining_budget <= 0:
        return np.unique(edge_indices)

    remaining = np.setdiff1d(valid_indices, edge_indices, assume_unique=False)
    if len(remaining) > remaining_budget:
        remaining = remaining[np.linspace(0, len(remaining) - 1, remaining_budget, dtype=int)]
    return np.unique(np.concatenate([edge_indices, remaining]))


def _project_depth_to_3d(frames, depth_maps, poses, focal=None, masks=None,
                         intrinsics: Optional[dict] = None,
                         valid_pose_mask: Optional[np.ndarray] = None):
    """Project depth maps to 3D using camera poses (world-to-camera convention).

    Uses COLMAP-optimised intrinsics when provided, falling back to a single
    pinhole focal length otherwise.  Skips frames with valid_pose_mask=False
    (un-registered by COLMAP — their pose would be wrong).
    """
    all_points = []
    all_colors = []
    h, w = frames[0].shape[:2]

    if intrinsics is not None:
        # Scale intrinsics from COLMAP image space to current frame resolution
        # (frames may have been downsampled in reconstruct() relative to COLMAP)
        sx = w / float(intrinsics.get("width", w))
        sy = h / float(intrinsics.get("height", h))
        fx = float(intrinsics["fx"]) * sx
        fy = float(intrinsics["fy"]) * sy
        cx = float(intrinsics["cx"]) * sx
        cy = float(intrinsics["cy"]) * sy
    else:
        fx = fy = float(focal) if focal is not None else 0.9 * max(h, w)
        cx = w / 2.0
        cy = h / 2.0

    for i, (frame, depth, pose) in enumerate(zip(frames, depth_maps, poses)):
        if valid_pose_mask is not None and i < len(valid_pose_mask) and not bool(valid_pose_mask[i]):
            continue
        depth_flat = depth.flatten()
        # Use percentile-based threshold instead of hardcoded 0.005
        # COLMAP depths are in arbitrary units — can be 0.1 or 100
        finite_mask = np.isfinite(depth_flat) & (depth_flat > 0)
        if finite_mask.sum() < 100:
            continue
        d_pos = depth_flat[finite_mask]
        d_min = float(np.percentile(d_pos, 1))
        valid = depth_flat > max(d_min, 0.001)
        if masks is not None and i < len(masks) and masks[i] is not None:
            mask_flat = masks[i].reshape(-1).astype(bool)
            masked_valid = valid & mask_flat
            if int(np.sum(masked_valid)) >= 100:
                valid = masked_valid
        if valid.sum() < 100:
            continue

        yy, xx = np.mgrid[0:h, 0:w]
        # OpenCV / COLMAP convention: +X right, +Y down, +Z forward.
        # COLMAP poses are world→camera in this same convention, so we must
        # un-project in OpenCV form (do NOT flip Y), or worlds will mirror.
        x = (xx - cx) / fx
        y = (yy - cy) / fy

        max_per_frame = 140000
        valid_indices = _select_projection_indices(valid, frame, max_per_frame)

        x_sel = x.flatten()[valid_indices]
        y_sel = y.flatten()[valid_indices]
        d_sel = depth_flat[valid_indices]

        points_cam = np.stack([x_sel * d_sel, y_sel * d_sel, d_sel], axis=1)

        # pose is world-to-camera: P_cam = R @ P_world + t
        # So P_world = R.T @ (P_cam - t)
        points_world = (pose[:3, :3].T @ (points_cam.T - pose[:3, 3:4])).T

        c = frame.reshape(-1, 3)[valid_indices].astype(np.float32)
        if c.max() > 1.5:
            c = c / 255.0

        all_points.append(points_world)
        all_colors.append(c)

    if not all_points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    if len(points) > 500000:
        idx = np.linspace(0, len(points) - 1, 500000, dtype=int)
        points = points[idx]
        colors = colors[idx]

    return points.astype(np.float32), colors.astype(np.float32)
