from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional, Callable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

try:
    import nerfacc
except ImportError:
    nerfacc = None

def _torch_cuda_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 10:
            return False
        torch.zeros(1, device="cuda")
        return True
    except Exception:
        return False


device = torch.device("cuda" if _torch_cuda_usable() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

OUTPUTS_ROOT = Path("outputs")
OUTPUTS_ROOT.mkdir(exist_ok=True)
CACHE_DIR = OUTPUTS_ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)
_CACHE_VERSION = "v3"


def log_print(msg: str):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'))


PC_FILTER_DEFAULTS = {
    "enable_statistical": True,
    "statistical_nb_neighbors": 30,
    "statistical_std_ratio": 3.0,
    "enable_radius": True,
    "radius_nb_points": 6,
    "radius_radius": 0.05,
    "enable_voxel": True,
    "voxel_size": 0.01,
}


def _filter_point_cloud(points, colors, config=None):
    """Apply configurable filtering to a point cloud.

    Uses relaxed defaults that preserve more detail than the original
    hardcoded parameters while still removing clear outliers.
    """
    if config is None:
        config = PC_FILTER_DEFAULTS
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        if config.get("enable_statistical", True):
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=config["statistical_nb_neighbors"],
                std_ratio=config["statistical_std_ratio"]
            )
        if config.get("enable_radius", True):
            pcd, _ = pcd.remove_radius_outlier(
                nb_points=config["radius_nb_points"],
                radius=config["radius_radius"]
            )
        if config.get("enable_voxel", True):
            pcd = pcd.voxel_down_sample(voxel_size=config["voxel_size"])

        return np.asarray(pcd.points), np.asarray(pcd.colors)
    except Exception:
        return points, colors


class MiDaSDepthEstimator:
    _model = None
    _processor = None

    @classmethod
    def _ensure_loaded(cls):
        if cls._model is None:
            try:
                from transformers import DPTImageProcessor, DPTForDepthEstimation
            except ImportError:
                raise ImportError(
                    "缺少 transformers 库，请运行: pip install transformers"
                )
            model_name = "Intel/dpt-swinv2-tiny-256"
            cls._processor = DPTImageProcessor.from_pretrained(model_name)
            cls._model = DPTForDepthEstimation.from_pretrained(model_name)
            if _torch_cuda_usable():
                cls._model = cls._model.cuda()
            else:
                cls._model = cls._model.cpu()
            cls._model.eval()
        return cls._model, cls._processor

    @classmethod
    def estimate_depth(cls, frame_rgb: np.ndarray, normalize: bool = False) -> np.ndarray:
        """Estimate depth for a single frame.

        Args:
            frame_rgb: Input RGB frame (uint8 or float [0,1]).
            normalize: If True, min-max normalize to [0,1]. Set to False when
                       the caller will handle global normalization across frames.
        """
        model, processor = cls._ensure_loaded()
        h, w = frame_rgb.shape[:2]
        if frame_rgb.dtype == np.float32 or frame_rgb.dtype == np.float64:
            if frame_rgb.max() <= 1.0:
                pil_img = Image.fromarray((frame_rgb * 255).astype(np.uint8))
            else:
                pil_img = Image.fromarray(frame_rgb.astype(np.uint8))
        else:
            pil_img = Image.fromarray(frame_rgb)

        input_device = next(model.parameters()).device
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(input_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            prediction = outputs.predicted_depth

        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.cpu().numpy()
        if normalize:
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth.astype(np.float32)

    @classmethod
    def estimate_depth_maps(cls, frames: List[np.ndarray],
                            progress_callback: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
        # Collect raw depth predictions WITHOUT per-frame normalization so that
        # inter-frame scale relationships are preserved.
        raw_maps = []
        total = len(frames)
        for i, frame in enumerate(frames):
            raw_maps.append(cls.estimate_depth(frame, normalize=False))
            if progress_callback:
                progress_callback(i + 1, total)

        raw_maps = np.array(raw_maps)
        raw_maps = np.nan_to_num(raw_maps, nan=0.0, posinf=1.0, neginf=0.0)

        # Global robust normalization: use the same min/max for all frames.
        # This preserves the relative depth scale between different viewpoints.
        all_valid = raw_maps[raw_maps > 0.001]
        if len(all_valid) > 0:
            global_min = float(np.percentile(all_valid, 1))
            global_max = float(np.percentile(all_valid, 99))
        else:
            global_min = 0.0
            global_max = 1.0
        if global_max - global_min < 1e-6:
            global_max = global_min + 1.0
        depth_maps = (raw_maps - global_min) / (global_max - global_min)
        depth_maps = np.clip(depth_maps, 0.0, 1.0)

        if len(depth_maps) >= 3:
            depth_maps_smoothed = []
            for i in range(len(depth_maps)):
                prev = depth_maps[i-1] if i > 0 else depth_maps[i]
                curr = depth_maps[i]
                next_dm = depth_maps[i+1] if i < len(depth_maps) - 1 else depth_maps[i]
                smoothed = (prev + 2 * curr + next_dm) / 4
                depth_maps_smoothed.append(smoothed)
            depth_maps = np.array(depth_maps_smoothed)

        global_median = float(np.median([np.median(dm[dm > 0.01]) if np.any(dm > 0.01) else 0.5 for dm in depth_maps]))
        if global_median > 0.01:
            depth_maps = depth_maps / global_median * 2.0

        return depth_maps


def _video_frames_hash(frames: List[np.ndarray]) -> str:
    h = hashlib.sha256()
    for f in frames[:min(len(frames), 5)]:
        h.update(f.tobytes())
    h.update(str(len(frames)).encode())
    return h.hexdigest()[:16]


def _load_cached_result(cache_key: str, suffix: str = "") -> Optional[np.ndarray]:
    versioned_key = f"{_CACHE_VERSION}_{cache_key}"
    pts_path = CACHE_DIR / f"{versioned_key}{suffix}_pts.npy"
    colors_path = CACHE_DIR / f"{versioned_key}{suffix}_colors.npy"
    if pts_path.exists() and colors_path.exists():
        log_print(f"[Cache] Hit: {versioned_key}{suffix}")
        return np.load(pts_path), np.load(colors_path)
    return None


def _save_cached_result(cache_key: str, points: np.ndarray, colors: np.ndarray, suffix: str = ""):
    versioned_key = f"{_CACHE_VERSION}_{cache_key}"
    np.save(CACHE_DIR / f"{versioned_key}{suffix}_pts.npy", points)
    np.save(CACHE_DIR / f"{versioned_key}{suffix}_colors.npy", colors)
    log_print(f"[Cache] Saved: {versioned_key}{suffix}")


def _bundle_adjustment(frames: List[np.ndarray], poses: np.ndarray, focal: float):
    """Bundle adjustment: triangulate points between nearby frames and refine.

    Only triangulates between frames within a narrow window (gap ≤ 3) to avoid
    the high outlier rate of distant-frame matching.  Points with large reprojection
    error or negative depth are discarded before optimisation.
    """
    try:
        import cv2
        h, w = frames[0].shape[:2]
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        try:
            feat_detector = cv2.SIFT_create(nfeatures=5000, nOctaveLayers=6, contrastThreshold=0.01, edgeThreshold=8)
            use_sift_ba = True
            norm_type_ba = cv2.NORM_L2
        except Exception:
            feat_detector = cv2.ORB_create(nfeatures=5000)
            use_sift_ba = False
            norm_type_ba = cv2.NORM_HAMMING
        all_kp = []
        all_des = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            kp, des = feat_detector.detectAndCompute(gray, None)
            if use_sift_ba and des is not None:
                des = des.astype(np.float32)
            all_kp.append(kp)
            all_des.append(des)

        all_points_3d = []
        all_points_2d = []
        all_camera_indices = []

        max_frame_gap = 3  # only match frames within this window

        for i in range(len(frames)):
            for j in range(i + 1, min(i + 1 + max_frame_gap, len(frames))):
                if all_des[i] is None or all_des[j] is None:
                    continue
                bf = cv2.BFMatcher(norm_type_ba, crossCheck=True)
                matches = bf.match(all_des[i], all_des[j])
                matches = sorted(matches, key=lambda x: x.distance)[:300]
                if len(matches) < 30:
                    continue

                pts1 = np.float32([all_kp[i][m.queryIdx].pt for m in matches])
                pts2 = np.float32([all_kp[j][m.trainIdx].pt for m in matches])

                F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 2.0, 0.999)
                if F is None or mask is None or np.sum(mask) < 15:
                    continue

                E = K.T @ F @ K
                _, R, t, mask_epipolar = cv2.recoverPose(E, pts1, pts2, K)

                valid = mask_epipolar.ravel() > 0
                if np.sum(valid) < 15:
                    continue

                pts1_valid = pts1[valid]
                pts2_valid = pts2[valid]

                P1 = K @ poses[i][:3, :]
                P2 = K @ poses[j][:3, :]

                points_4d = cv2.triangulatePoints(P1, P2, pts1_valid.T, pts2_valid.T)
                points_3d = points_4d[:3, :] / points_4d[3, :]     # (3, N)

                # ---- filter by positive depth in BOTH cameras ----
                # Camera i
                pc_i = poses[i, :3, :3] @ points_3d + poses[i, :3, 3:4]
                depth_i = pc_i[2]
                # Camera j
                pc_j = poses[j, :3, :3] @ points_3d + poses[j, :3, 3:4]
                depth_j = pc_j[2]
                good = (depth_i > 0.01) & (depth_j > 0.01)

                if np.sum(good) < 10:
                    continue

                points_3d = points_3d[:, good].T
                pts1_ok = pts1_valid[good]
                pts2_ok = pts2_valid[good]

                # ---- filter by reprojection error ----
                # Project into camera i
                pc_i = pc_i[:, good]  # (3, N')
                u_reproj_i = fx * pc_i[0] / pc_i[2] + cx
                v_reproj_i = fy * pc_i[1] / pc_i[2] + cy
                err_i = np.sqrt((u_reproj_i - pts1_ok[:, 0])**2 + (v_reproj_i - pts1_ok[:, 1])**2)

                # Project into camera j
                pc_j = pc_j[:, good]
                u_reproj_j = fx * pc_j[0] / pc_j[2] + cx
                v_reproj_j = fy * pc_j[1] / pc_j[2] + cy
                err_j = np.sqrt((u_reproj_j - pts2_ok[:, 0])**2 + (v_reproj_j - pts2_ok[:, 1])**2)

                max_reproj = 5.0  # pixels
                good = (err_i < max_reproj) & (err_j < max_reproj)
                if np.sum(good) < 10:
                    continue

                all_points_3d.append(points_3d[good])
                all_points_2d.append(pts1_ok[good])
                all_camera_indices.extend([i] * int(np.sum(good)))

                all_points_3d.append(points_3d[good])
                all_points_2d.append(pts2_ok[good])
                all_camera_indices.extend([j] * int(np.sum(good)))

        if len(all_points_3d) == 0:
            return poses

        all_points_3d = np.concatenate(all_points_3d, axis=0)
        all_points_2d = np.concatenate(all_points_2d, axis=0)
        all_camera_indices = np.array(all_camera_indices)

        # Cap points by reprojection error (select best, not random)
        max_ba_points = 8000
        if len(all_points_3d) > max_ba_points:
            errors = np.zeros(len(all_points_3d))
            for cam_id in np.unique(all_camera_indices):
                mask = all_camera_indices == cam_id
                if not np.any(mask):
                    continue
                pose = poses[cam_id]
                pc = (pose[:3, :3] @ all_points_3d[mask].T + pose[:3, 3:4]).T
                u = fx * pc[:, 0] / pc[:, 2] + cx
                v = fy * pc[:, 1] / pc[:, 2] + cy
                errors[mask] = np.sqrt(
                    (u - all_points_2d[mask, 0])**2 + (v - all_points_2d[mask, 1])**2
                )
            best_idx = np.argsort(errors)[:max_ba_points]
            all_points_3d = all_points_3d[best_idx]
            all_points_2d = all_points_2d[best_idx]
            all_camera_indices = all_camera_indices[best_idx]

        if len(all_points_3d) < 100:
            return poses

        # Quick sanity: remove the worst 5% of points by depth extremity
        depths = np.linalg.norm(all_points_3d, axis=1)
        lo, hi = np.percentile(depths, [2, 98])
        keep = (depths >= lo) & (depths <= hi)
        all_points_3d = all_points_3d[keep]
        all_points_2d = all_points_2d[keep]
        all_camera_indices = all_camera_indices[keep]

        log_print(f"[BA] Optimizing {len(poses)} poses with {len(all_points_3d)} points...")

        try:
            poses_opt = _refine_poses_with_lm(poses, all_points_3d, all_points_2d, all_camera_indices, K)
            log_print("[BA] LM optimization succeeded")
            return poses_opt
        except Exception as e:
            log_print(f"[BA] LM optimization failed ({e}), trying simple refinement...")
            try:
                poses_opt = _simple_pose_refinement(poses, all_points_3d, all_points_2d, all_camera_indices, K)
                log_print("[BA] Simple refinement succeeded")
                return poses_opt
            except Exception as e2:
                log_print(f"[BA] Simple refinement also failed ({e2}), skipping BA")
                return poses
    except Exception as e:
        log_print(f"[BA] Bundle adjustment failed: {e}")
        return poses


def _refine_poses_with_lm(poses, points_3d, points_2d, camera_indices, K, max_iter=100):
    """Refine camera poses using Levenberg-Marquardt with adaptive damping.

    Minimises the reprojection error by jointly adjusting rotation (axis-angle)
    and translation for each camera independently.

    Jacobian derivation (pinhole projection):
      P_cam = R·P_world + t   →   u = fx·X/Z + cx,  v = fy·Y/Z + cy
      R_new = exp([δω]×)·R_old,  t_new = t_old + δt

      ∂P_cam/∂δω = [P_cam]×   (skew-symmetric: [[0,Z,-Y],[-Z,0,X],[Y,-X,0]])
      ∂u/∂ω = [fx/Z, 0, -fx·X/Z²] · [P_cam]×
             = [-fx·X·Y/Z²,  fx·(1+X²/Z²),  -fx·Y/Z]
      ∂v/∂ω = [0, fy/Z, -fy·Y/Z²] · [P_cam]×
             = [-fy·(1+Y²/Z²),  fy·X·Y/Z²,  fy·X/Z]
      ∂u/∂t = [fx/Z, 0, -fx·X/Z²]
      ∂v/∂t = [0, fy/Z, -fy·Y/Z²]
    """
    poses_opt = poses.copy().astype(np.float64)
    num_cameras = len(poses_opt)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    # Per-camera damping factors — start small, let adaptation tune
    lambdas = np.full(num_cameras, 1e-4, dtype=np.float64)

    for iteration in range(max_iter):
        prev_poses = poses_opt.copy()
        total_error_before = 0.0
        total_error_after = 0.0

        for i in range(num_cameras):
            mask = camera_indices == i
            if not np.any(mask):
                continue

            pts3d = points_3d[mask]
            pts2d = points_2d[mask]
            M = len(pts3d)

            R_old = poses_opt[i, :3, :3].copy()
            t_old = poses_opt[i, :3, 3].copy()

            # ---- project with current pose ----
            P_cam = R_old @ pts3d.T + t_old[:, None]
            Xc, Yc, Zc = P_cam[0], P_cam[1], P_cam[2]
            u_proj = fx * Xc / Zc + cx
            v_proj = fy * Yc / Zc + cy

            error_before = np.empty(2 * M, dtype=np.float64)
            error_before[0::2] = u_proj - pts2d[:, 0]
            error_before[1::2] = v_proj - pts2d[:, 1]
            e2_before = float(np.mean(error_before ** 2))
            total_error_before += e2_before

            # ---- build Jacobian ----
            J = np.zeros((2 * M, 6), dtype=np.float64)

            for j in range(M):
                X, Y, Z = float(Xc[j]), float(Yc[j]), float(Zc[j])
                Z2 = Z * Z
                if Z2 < 1e-10:
                    continue

                # P_rot = R * P_world = P_cam - t_old (point before translation)
                PrX = X - t_old[0]
                PrY = Y - t_old[1]
                PrZ = Z - t_old[2]

                # ∂(u,v) / ∂t
                J[2*j,     0:3] = [fx / Z,  0.0,     -fx * X / Z2]
                J[2*j + 1, 0:3] = [0.0,     fy / Z,  -fy * Y / Z2]

                # ∂(u,v) / ∂ω  — uses P_rot (R*P_world), not P_cam (R*P_world + t)
                # R_new = dR @ R_old → dP_cam/dω = -[P_rot]×
                J[2*j,     3:6] = [-fx * X * PrY / Z2,
                                    fx * PrZ / Z + fx * X * PrX / Z2,
                                   -fx * PrY / Z]
                J[2*j + 1, 3:6] = [-fy * PrZ / Z - fy * Y * PrY / Z2,
                                    fy * Y * PrX / Z2,
                                    fy * PrX / Z]

            # ---- Levenberg-Marquardt step ----
            lam = lambdas[i]
            H = J.T @ J + lam * np.eye(6)
            g = J.T @ error_before

            try:
                delta = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                lambdas[i] = min(1.0, lam * 10.0)
                continue

            if np.any(np.isnan(delta)) or np.any(np.isinf(delta)):
                lambdas[i] = min(1.0, lam * 10.0)
                continue

            # ---- limit step size ----
            # J columns: 0-2=∂/∂t, 3-5=∂/∂ω  →  delta = [δt, δω]
            max_rot = 0.1   # rad (~5.7°)
            max_trans = 0.5  # world units
            rot_norm = float(np.linalg.norm(delta[3:6]))
            trans_norm = float(np.linalg.norm(delta[0:3]))
            if rot_norm > max_rot:
                delta[3:6] *= max_rot / rot_norm
            if trans_norm > max_trans:
                delta[0:3] *= max_trans / trans_norm

            # ---- trial update ----
            dR, _ = cv2.Rodrigues(delta[3:6])
            R_trial = dR @ R_old
            t_trial = t_old + delta[0:3]

            # ---- evaluate new error ----
            P_cam_new = R_trial @ pts3d.T + t_trial[:, None]
            Xn, Yn, Zn = P_cam_new[0], P_cam_new[1], P_cam_new[2]
            u_new = fx * Xn / Zn + cx
            v_new = fy * Yn / Zn + cy

            error_after = np.empty(2 * M, dtype=np.float64)
            error_after[0::2] = u_new - pts2d[:, 0]
            error_after[1::2] = v_new - pts2d[:, 1]
            e2_after = float(np.mean(error_after ** 2))
            total_error_after += e2_after

            # ---- adaptive damping: accept or reject ----
            if e2_after < e2_before:
                # Improvement: accept step, decrease damping
                poses_opt[i, :3, :3] = R_trial
                poses_opt[i, :3, 3] = t_trial
                lambdas[i] = max(1e-6, lam / 10.0)
            else:
                # Degradation: reject step, increase damping
                lambdas[i] = min(1.0, lam * 10.0)
                # keep old pose

        # ---- convergence check ----
        max_delta = float(np.max(np.abs(poses_opt - prev_poses)))
        mean_err = total_error_after / max(num_cameras, 1)
        if iteration % 20 == 0:
            log_print(f"[BA] Iter {iteration}: mean_error={mean_err:.4f}, "
                      f"max_delta={max_delta:.6e}, avg_lambda={float(np.mean(lambdas)):.6f}")
        if max_delta < 1e-6:
            log_print(f"[BA] Converged at iteration {iteration}")
            break

    log_print(f"[BA] LM optimization finished: {num_cameras} cameras, {len(points_3d)} points")
    return poses_opt


def _simple_pose_refinement(poses, points_3d, points_2d, camera_indices, K):
    poses_opt = poses.copy()
    
    for i in range(len(poses_opt)):
        mask = camera_indices == i
        if not np.any(mask):
            continue
        
        pts3d = points_3d[mask]
        pts2d = points_2d[mask]
        
        if len(pts3d) < 6:
            continue
        
        try:
            rvec = cv2.Rodrigues(poses_opt[i, :3, :3])[0]
            tvec = poses_opt[i, :3, 3].reshape(3, 1)
            
            success, R, t = cv2.solvePnP(
                pts3d, 
                pts2d, 
                K, 
                None, 
                rvec=rvec,
                tvec=tvec,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success and R is not None and t is not None:
                R_opt = cv2.Rodrigues(R)[0]
                poses_opt[i, :3, :3] = R_opt
                poses_opt[i, :3, 3] = t.flatten()
        except Exception as e:
            log_print(f"[BA] solvePnP failed for camera {i}: {e}")
    
    return poses_opt


def _normalize_depth_maps(depth_maps: np.ndarray) -> np.ndarray:
    """Normalize depth maps with a single global range shared by all frames.

    Per-frame normalization destroys the relative scale between viewpoints,
    which causes multi-view point clouds to misalign.  Using a global robust
    range preserves the inter-frame depth relationships.
    """
    all_valid = depth_maps[depth_maps > 0.001]
    if len(all_valid) == 0:
        return np.clip(depth_maps, 0.001, 1.0)

    global_min = float(np.percentile(all_valid, 1))
    global_max = float(np.percentile(all_valid, 99))
    if global_max - global_min < 1e-6:
        global_max = global_min + 1.0

    normalized = (depth_maps - global_min) / (global_max - global_min)
    return np.clip(normalized, 0.001, 1.0)


def _process_depth_multiview(depth_maps: np.ndarray) -> np.ndarray:
    """Multi-view depth processing for TSDF fusion.

    Relative depth estimators (Depth-Anything-V2, MiDaS) produce affine-invariant
    predictions whose scale and offset can drift between frames.  This function
    aligns the depth distributions across frames so that the same physical surface
    gets the same depth value from every viewpoint — a requirement for TSDF.

    Steps:
      1. Global robust normalisation (shared min/max across ALL frames)
      2. Temporal smoothing (weighted blend with neighbours)
      3. Cross-frame median alignment (per-frame median → common target)
    """
    if len(depth_maps) < 2:
        return _normalize_depth_maps(depth_maps)

    # ---- step 1: global normalisation ----
    valid = depth_maps[(depth_maps > 0.001) & np.isfinite(depth_maps)]
    if len(valid) == 0:
        return np.clip(depth_maps, 0.001, 1.0)

    g_min = float(np.percentile(valid, 1))
    g_max = float(np.percentile(valid, 99))
    if g_max - g_min < 1e-6:
        g_max = g_min + 1.0
    norm = (depth_maps - g_min) / (g_max - g_min)
    norm = np.clip(norm, 0.001, 1.0)

    # ---- step 2: temporal smoothing (stabilises flicker between adjacent frames) ----
    if len(norm) >= 3:
        smoothed = np.empty_like(norm)
        for i in range(len(norm)):
            a = norm[i - 1] if i > 0 else norm[i]
            b = norm[i]
            c = norm[i + 1] if i < len(norm) - 1 else norm[i]
            smoothed[i] = (a + 2.0 * b + c) / 4.0
        norm = smoothed

    # ---- step 3: cross-frame median alignment ----
    # Scale each frame so its median depth matches the global median.
    # This compensates for per-frame affine drift that global normalisation
    # alone cannot fix (different offsets in different frames).
    per_frame_medians = np.array([
        float(np.median(dm[dm > 0.01])) if np.any(dm > 0.01) else 0.5
        for dm in norm
    ])
    global_median = float(np.median(per_frame_medians))
    if global_median < 0.01:
        global_median = 0.5

    for i in range(len(norm)):
        fm = per_frame_medians[i]
        if fm > 0.001:
            norm[i] = norm[i] * (global_median / fm)

    # Unified scale: match MiDaS convention (median ≈ 2.0)
    norm = norm * 4.0
    return np.clip(norm, 0.001, 8.0)


def _analyze_poses(poses: np.ndarray) -> dict:
    translations = poses[:, :3, 3]
    trans_min = np.min(translations, axis=0)
    trans_max = np.max(translations, axis=0)
    trans_range = np.linalg.norm(trans_max - trans_min)
    
    angles = []
    for i in range(1, len(poses)):
        R_prev = poses[i-1, :3, :3]
        R_curr = poses[i, :3, :3]
        R_rel = R_prev.T @ R_curr
        angle = np.arccos(min(max((np.trace(R_rel) - 1) / 2, -1), 1)) * 180 / np.pi
        angles.append(angle)
    
    rot_range = np.sum(angles) if angles else 0.0
    
    return {
        'trans_range': trans_range,
        'rot_range': rot_range,
        'num_poses': len(poses)
    }


def _validate_and_adjust_poses(poses: np.ndarray) -> np.ndarray:
    """Validate and optionally repair a camera trajectory.

    Only replaces poses with a synthetic orbit when the trajectory is truly
    degenerate (all cameras nearly coincident).  Otherwise the estimated poses
    are kept, even if they span only a small baseline.
    """
    poses = poses.copy()

    translations = poses[:, :3, 3]
    trans_std = np.std(translations, axis=0)
    max_std = np.max(trans_std)
    trans_range = np.linalg.norm(np.max(translations, axis=0) - np.min(translations, axis=0))

    # Only generate a synthetic orbit when poses are effectively coincident
    # (range < 0.05).  A small but non-zero baseline is still usable.
    if trans_range < 0.05:
        log_print(
            f"[TSDF] WARNING: Camera poses are nearly coincident "
            f"(range={trans_range:.4f}, std={max_std:.4f}), "
            f"generating synthetic orbit"
        )
        num_poses = len(poses)
        for i in range(num_poses):
            angle = 2 * np.pi * i / num_poses
            poses[i, :3, 3] = np.array([np.cos(angle), 0.2 * np.sin(angle), np.sin(angle)]) * 2.0
            z_axis = -poses[i, :3, 3]
            z_axis /= np.linalg.norm(z_axis)
            x_axis = np.cross(np.array([0, 1, 0]), z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            poses[i, :3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    else:
        log_print(
            f"[TSDF] Pose trajectory OK: trans_range={trans_range:.3f}, "
            f"max_std={max_std:.4f}"
        )

    # Clamp outlier jumps between consecutive frames.
    # Use median jump as reference — flag jumps > 5× median as outliers.
    jumps = []
    for i in range(1, len(poses)):
        delta_t = poses[i, :3, 3] - poses[i - 1, :3, 3]
        jumps.append(float(np.linalg.norm(delta_t)))
    if jumps:
        median_jump = float(np.median(jumps))
        if median_jump < 1e-6:
            median_jump = 0.1
        jump_threshold = max(0.5, median_jump * 5.0)
        for i in range(1, len(poses)):
            delta_t = poses[i, :3, 3] - poses[i - 1, :3, 3]
            jump = jumps[i - 1]
            if jump > jump_threshold:
                log_print(f"[TSDF] Clamping pose jump at frame {i}: {jump:.2f} -> {median_jump:.2f}")
                poses[i, :3, 3] = poses[i - 1, :3, 3] + delta_t * (median_jump / jump)

    return poses


def _estimate_scene_scale(poses: np.ndarray, depth_maps: Optional[np.ndarray] = None) -> float:
    translations = poses[:, :3, 3]
    min_pt = np.min(translations, axis=0)
    max_pt = np.max(translations, axis=0)
    scene_scale = float(np.linalg.norm(max_pt - min_pt))

    # If pose-based scale is too small, try to infer from depth statistics
    if scene_scale < 0.5 and depth_maps is not None:
        valid = depth_maps[(depth_maps > 0.01) & np.isfinite(depth_maps)]
        if len(valid) > 100:
            d_median = float(np.median(valid))
            # Assume median depth represents ~1-2m in real world
            inferred_scale = max(1.0, d_median * 3.0)
            log_print(f"[TSDF] Pose scale too small ({scene_scale:.3f}m), "
                      f"inferring from depth stats: {inferred_scale:.2f}m")
            scene_scale = inferred_scale

    if scene_scale < 0.3:
        log_print(f"[TSDF] Warning: Small scene scale detected ({scene_scale:.3f}m), using default 2.5m")
        scene_scale = 2.5
    elif scene_scale > 20.0:
        log_print(f"[TSDF] Warning: Large scene scale detected ({scene_scale:.3f}m), capping at 5.0m")
        scene_scale = 5.0

    return scene_scale


def _voxel_downsample_points(points: np.ndarray, colors: np.ndarray, max_points: int = 500000,
                              voxel_size: float = 0.008) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) <= max_points:
        return points, colors
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        bbox = np.max(points, axis=0) - np.min(points, axis=0)
        auto_voxel = max(voxel_size, float(np.linalg.norm(bbox) * 0.003))
        pcd = pcd.voxel_down_sample(voxel_size=auto_voxel)
        pts = np.asarray(pcd.points)
        cls = np.asarray(pcd.colors)
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
            pts = pts[idx]
            cls = cls[idx]
        return pts, cls
    except Exception:
        idx = np.linspace(0, len(points) - 1, max_points, dtype=int)
        return points[idx], colors[idx]


def _select_projection_indices(valid: np.ndarray, frame: np.ndarray, max_count: int) -> np.ndarray:
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) <= max_count:
        return valid_indices

    if frame.dtype in (np.float32, np.float64):
        img = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) if frame.max() <= 1.5 else np.clip(frame, 0, 255).astype(np.uint8)
    else:
        img = frame.astype(np.uint8, copy=False)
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


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs: int = 10, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.out_dim = (3 if include_input else 0) + 3 * 2 * num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        results = []
        if self.include_input:
            results.append(x)
        for i in range(self.num_freqs):
            for fn in [torch.sin, torch.cos]:
                results.append(fn(2**i * x))
        return torch.cat(results, dim=-1)


class NeRFMLP(nn.Module):
    def __init__(self, pos_encoding_dim: int, view_encoding_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.pos_encoding_dim = pos_encoding_dim
        self.view_encoding_dim = view_encoding_dim
        
        self.layers = nn.Sequential(
            nn.Linear(pos_encoding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        self.density_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim + view_encoding_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, d: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x_encoded = self.layers(x)
        density = F.softplus(self.density_head(x_encoded))
        
        if d is not None:
            color = self.color_head(torch.cat([x_encoded, d], dim=-1))
        else:
            color = torch.zeros_like(x_encoded[..., :3])
        
        return color, density


class NeRFReconstructor:
    def __init__(self, scene_radius: float = 3.0):
        self.scene_radius = scene_radius
        self.pos_encoder = PositionalEncoding(num_freqs=8)
        self.view_encoder = PositionalEncoding(num_freqs=4)
        self.mlp = NeRFMLP(
            pos_encoding_dim=self.pos_encoder.out_dim,
            view_encoding_dim=self.view_encoder.out_dim,
            hidden_dim=128
        ).to(device)
        
        self.optimizer = torch.optim.Adam(self.mlp.parameters(), lr=5e-4)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=800, gamma=0.5)

    def _generate_rays(self, height: int, width: int, focal: float, pose: torch.Tensor):
        # pose is W2C; invert to get C2W for ray generation
        c2w = torch.linalg.inv(pose)
        i, j = torch.meshgrid(
            torch.arange(width, device=device, dtype=torch.float32),
            torch.arange(height, device=device, dtype=torch.float32),
            indexing='xy'
        )
        dirs = torch.stack([(i - width * 0.5) / focal, -(j - height * 0.5) / focal, -torch.ones_like(i)], dim=-1)
        dirs = dirs @ c2w[:3, :3].T
        dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
        origins = c2w[:3, -1].expand(dirs.shape)
        return origins, dirs

    def _sample_points(self, origins: torch.Tensor, dirs: torch.Tensor, num_samples: int = 32):
        near = 0.01
        far = self.scene_radius * 1.5
        t_vals = torch.linspace(near, far, num_samples, device=device)
        t_vals = t_vals.expand(list(origins.shape[:-1]) + [num_samples])
        points = origins[..., None, :] + dirs[..., None, :] * t_vals[..., :, None]
        return points, t_vals

    def _render_rays(self, origins: torch.Tensor, dirs: torch.Tensor, num_samples: int = 32):
        points, t_vals = self._sample_points(origins, dirs, num_samples)
        points_flat = points.reshape(-1, 3)
        dirs_expanded = dirs.unsqueeze(-2).expand(points.shape)
        dirs_flat = dirs_expanded.reshape(-1, 3)
        
        x_encoded = self.pos_encoder(points_flat)
        d_encoded = self.view_encoder(dirs_flat)
        
        colors, densities = self.mlp(x_encoded, d_encoded)
        
        colors = colors.reshape(points.shape[:-1] + (3,))
        densities = densities.reshape(points.shape[:-1])
        
        deltas = t_vals[..., 1:] - t_vals[..., :-1]
        delta_last = torch.tensor([1e10], device=device).expand(deltas[..., :1].shape)
        deltas = torch.cat([deltas, delta_last], dim=-1)
        
        alpha = 1.0 - torch.exp(-densities * deltas)
        weights = alpha * torch.cumprod(torch.cat([torch.ones(alpha.shape[:-1] + (1,), device=device), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
        
        rgb = torch.sum(weights[..., None] * colors, dim=-2)
        return rgb

    def _compute_camera_poses(self, num_frames: int):
        angles = torch.linspace(0, 2 * np.pi, num_frames, device=device)
        radius = 2.0
        
        poses = torch.eye(4, device=device).unsqueeze(0).repeat(num_frames, 1, 1)
        poses[:, 0, 3] = radius * torch.cos(angles)
        poses[:, 2, 3] = radius * torch.sin(angles)
        
        look_at = torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float32)
        up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
        
        for i in range(num_frames):
            z_axis = look_at - poses[i, :3, 3]
            z_axis = z_axis / (z_axis.norm() + 1e-8)
            x_axis = torch.cross(up, z_axis)
            x_axis = x_axis / (x_axis.norm() + 1e-8)
            y_axis = torch.cross(z_axis, x_axis)
            y_axis = y_axis / (y_axis.norm() + 1e-8)
            poses[i, :3, :3] = torch.stack([x_axis, y_axis, z_axis], dim=-1)
        
        return poses

    def train(self, frames: List[np.ndarray], num_iterations: int = 1500, batch_size: int = 1024, 
              progress_callback: Optional[Callable[[int, int, float], None]] = None,
              poses: Optional[np.ndarray] = None):
        if not frames:
            raise ValueError("No frames provided")
        
        height, width = frames[0].shape[:2]
        focal = 0.5 * width / np.tan(0.5 * np.pi / 3)

        if poses is not None:
            poses = torch.from_numpy(poses.astype(np.float32)).to(device)
        else:
            log_print("[NeRF] No poses provided, estimating from features...")
            from .nerf_reconstructor import SimpleNeRFReconstructor
            recon = SimpleNeRFReconstructor()
            poses_est = recon._estimate_camera_poses_from_features(
                frames, focal=focal, rescale=True, depth_hint=0.5
            )  # NeRF fallback: no depth_maps available, uses heuristic scale
            poses = torch.from_numpy(poses_est.astype(np.float32)).to(device)
        
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        
        self.mlp.train()
        total_frames = len(frames)
        
        num_frames_per_batch = min(4, total_frames)
        rays_per_frame = batch_size // num_frames_per_batch
        
        for iteration in range(num_iterations):
            self.optimizer.zero_grad(set_to_none=True)
            
            frame_picks = torch.randperm(total_frames, device=device)[:num_frames_per_batch]
            
            all_sample_origins = []
            all_sample_dirs = []
            all_target_rgb = []
            
            for fid in frame_picks:
                y_idx = torch.randint(0, height, (rays_per_frame,), device=device)
                x_idx = torch.randint(0, width, (rays_per_frame,), device=device)
                origins, dirs = self._generate_rays(height, width, focal, poses[fid])
                all_sample_origins.append(origins[y_idx, x_idx])
                all_sample_dirs.append(dirs[y_idx, x_idx])
                frame_np = frames[fid.item()]
                frame_tensor = torch.from_numpy(frame_np).float().to(device) / 255.0
                all_target_rgb.append(frame_tensor[y_idx, x_idx])
            
            sample_origins = torch.cat(all_sample_origins, dim=0)
            sample_dirs = torch.cat(all_sample_dirs, dim=0)
            target_rgb = torch.cat(all_target_rgb, dim=0)
            
            with torch.amp.autocast("cuda", enabled=True):
                pred_rgb = self._render_rays(sample_origins, sample_dirs, num_samples=64)
                loss = F.mse_loss(pred_rgb, target_rgb)
            
            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()
            self.scheduler.step()
            
            if progress_callback and (iteration + 1) % 50 == 0:
                progress_callback(iteration + 1, num_iterations, float(loss.item()))
            
            if (iteration + 1) % 200 == 0:
                log_print(f"NeRF training: [{iteration + 1}/{num_iterations}] Loss: {loss.item():.6f}")
        
        self.mlp.eval()
        torch.cuda.empty_cache()

    def generate_point_cloud(self, num_points: int = 50000, 
                            progress_callback: Optional[Callable[[int, int], None]] = None) -> Tuple[np.ndarray, np.ndarray]:
        self.mlp.eval()
        
        grid_size = int(np.cbrt(num_points)) + 1
        half_range = self.scene_radius * 1.2
        x = torch.linspace(-half_range, half_range, grid_size, device=device)
        y = torch.linspace(-half_range, half_range, grid_size, device=device)
        z = torch.linspace(-half_range, half_range, grid_size, device=device)
        
        xx, yy, zz = torch.meshgrid(x, y, z, indexing='ij')
        points = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=-1)
        
        chunk_size = 16384
        num_chunks = (len(points) + chunk_size - 1) // chunk_size
        all_colors = []
        all_densities = []
        
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
            for i in range(num_chunks):
                chunk = points[i*chunk_size:(i+1)*chunk_size]
                x_encoded = self.pos_encoder(chunk)
                dummy_view = torch.zeros_like(chunk)
                d_encoded = self.view_encoder(dummy_view)
                colors, densities = self.mlp(x_encoded, d_encoded)
                all_colors.append(colors)
                all_densities.append(densities)
                
                if progress_callback:
                    progress_callback(i + 1, num_chunks)
        
        colors = torch.cat(all_colors, dim=0)
        densities = torch.cat(all_densities, dim=0)
        
        mask = densities.squeeze() > 0.06
        points_out = points[mask].cpu().numpy()
        colors_out = colors[mask].cpu().numpy()
        
        torch.cuda.empty_cache()
        return points_out, colors_out

    def reconstruct(self, frames: List[np.ndarray], num_iterations: int = 1500,
                   progress_callback: Optional[Callable[[str, int, int, float], None]] = None,
                   poses: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        log_print("[NeRF] Starting training (RTX 5060 optimized)...")
        
        def train_progress(current, total, loss):
            if progress_callback:
                progress_callback("training", current, total, loss)
        
        self.train(frames, num_iterations=num_iterations, batch_size=1024,
                   progress_callback=train_progress, poses=poses)
        
        log_print("[NeRF] Generating point cloud...")
        
        def pc_progress(current, total):
            if progress_callback:
                progress_callback("point_cloud", current, total, 0.0)
        
        points, colors = self.generate_point_cloud(num_points=50000, progress_callback=pc_progress)
        
        log_print(f"[NeRF] Point cloud generated: {len(points)} points")
        return points, colors


class SimpleNeRFReconstructor:
    def __init__(self):
        self.use_nerfacc = nerfacc is not None

    def _estimate_camera_poses(self, num_frames: int):
        # Synthesize a circular orbit pose chain in OpenCV/COLMAP convention
        # (+Y down, +Z forward).  Used as a fallback when feature-based pose
        # estimation cannot run.
        angles = np.linspace(0, 2 * np.pi, num_frames)
        radius = 2.0

        poses = np.tile(np.eye(4), (num_frames, 1, 1))
        poses[:, 0, 3] = radius * np.cos(angles)
        poses[:, 2, 3] = radius * np.sin(angles)

        look_at = np.array([0, 0, 0])
        up = np.array([0, -1, 0])  # OpenCV: +Y points down

        for i in range(num_frames):
            z_axis = look_at - poses[i, :3, 3]
            z_axis /= np.linalg.norm(z_axis)
            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            poses[i, :3, :3] = np.column_stack([x_axis, y_axis, z_axis])

        return poses

    @staticmethod
    def _recover_translation_scale(pts1, pts2, K, R, t_unit, depth_map1, depth_map2):
        """Recover physical translation scale by aligning triangulated depth
        with depth-map back-projected depth.

        Steps:
          1. Triangulate matched points with (R, t_unit) → 3D points (unit t)
          2. Back-project matched points via depth map → 3D points (depth units)
          3. Compute robust scale s such that s * tri_depth ≈ map_depth
        """
        h, w = depth_map1.shape[:2]

        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([R, t_unit.reshape(3, 1)])

        pts_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        pts_3d = (pts_4d[:3] / pts_4d[3]).T

        depths1_tri = pts_3d[:, 2]
        pts_in_cam2 = (R @ pts_3d.T + t_unit.reshape(3, 1)).T
        depths2_tri = pts_in_cam2[:, 2]
        valid_tri = (depths1_tri > 0.01) & (depths2_tri > 0.01)

        if np.sum(valid_tri) < 30:
            return None

        pts1_int = pts1[valid_tri].astype(np.int32)
        pts1_int[:, 0] = np.clip(pts1_int[:, 0], 0, w - 1)
        pts1_int[:, 1] = np.clip(pts1_int[:, 1], 0, h - 1)
        depth_values = depth_map1[pts1_int[:, 1], pts1_int[:, 0]]

        depth_valid = (depth_values > 0.01) & np.isfinite(depth_values)
        if np.sum(depth_valid) < 20:
            return None

        tri_depths = depths1_tri[valid_tri][depth_valid]
        map_depths = depth_values[depth_valid]

        ratios = map_depths / (tri_depths + 1e-8)
        ratios = ratios[(ratios > 0.01) & (ratios < 100.0)]
        if len(ratios) < 10:
            return None

        scale = float(np.median(ratios))
        scale = np.clip(scale, 0.01, 50.0)

        return float(scale)

    def _estimate_camera_poses_from_features(self, frames: List[np.ndarray], focal: float,
                                             rescale: bool = True,
                                             depth_hint: float = 0.5,
                                             depth_maps=None) -> np.ndarray:
        if len(frames) < 2:
            return self._estimate_camera_poses(len(frames))

        h, w = frames[0].shape[:2]
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)

        try:
            feature_detector = cv2.SIFT_create(nfeatures=10000, nOctaveLayers=6, contrastThreshold=0.01, edgeThreshold=8)
            use_sift = True
            norm_type = cv2.NORM_L2
        except Exception:
            feature_detector = cv2.ORB_create(nfeatures=10000, scaleFactor=1.1, nlevels=12, edgeThreshold=5)
            use_sift = False
            norm_type = cv2.NORM_HAMMING

        # Use depth_hint to derive a physically meaningful translation scale.
        # recoverPose returns unit-norm t; scale it so the camera baseline is
        # proportional to the median scene depth. Typical orbiting capture:
        # baseline ≈ depth * 2*sin(Δθ/2), with Δθ ≈ total_arc / (num_frames-1).
        # For ~180° over len(frames), Δθ/2 ≈ π/(2*len(frames)), sin(x)≈x
        # giving baseline ≈ depth * π / len(frames). We use 0.5π as a
        # conservative default arc fraction.
        num_frames = len(frames)
        arc_fraction = 0.33
        expected_baseline = depth_hint * np.pi * arc_fraction / max(num_frames - 1, 1)
        trans_scale = float(np.clip(expected_baseline, 0.03, 1.5))
        log_print(f"[Pose] depth_hint={depth_hint:.3f}, trans_scale={trans_scale:.4f}")

        all_poses = [np.eye(4, dtype=np.float64)]
        keypoints_list = []
        descriptors_list = []

        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)
            kp, des = feature_detector.detectAndCompute(gray, None)
            if use_sift and des is not None:
                des = des.astype(np.float32)
            keypoints_list.append(kp)
            descriptors_list.append(des)

        last_success_pose = all_poses[-1]
        last_success_translation = np.zeros(3, dtype=np.float64)

        for i in range(1, len(frames)):
            des1 = descriptors_list[i - 1]
            des2 = descriptors_list[i]
            kp1 = keypoints_list[i - 1]
            kp2 = keypoints_list[i]

            if des1 is None or des2 is None or len(des1) < 30 or len(des2) < 30:
                all_poses.append(self._fallback_pose(all_poses, i, last_success_translation))
                continue

            if use_sift:
                bf = cv2.BFMatcher(norm_type)
                raw_matches = bf.knnMatch(des1, des2, k=2)
                good_matches = []
                for m, n in raw_matches:
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
                matches = sorted(good_matches, key=lambda x: x.distance)[:800]
            else:
                bf = cv2.BFMatcher(norm_type, crossCheck=True)
                matches = bf.match(des1, des2)
                matches = sorted(matches, key=lambda x: x.distance)[:800]

            if len(matches) < 30:
                all_poses.append(self._fallback_pose(all_poses, i, last_success_translation))
                continue

            pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

            F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.99)
            if F is None or mask is None or np.sum(mask) < 15:
                all_poses.append(self._fallback_pose(all_poses, i, last_success_translation))
                continue

            E = K.T @ F @ K
            _, R, t_unit, _ = cv2.recoverPose(E, pts1, pts2, K)

            # Try depth-constrained scale recovery first
            scale = None
            if depth_maps is not None and len(depth_maps) >= i + 1:
                inlier_mask = mask.ravel() > 0
                if np.sum(inlier_mask) >= 30:
                    scale = SimpleNeRFReconstructor._recover_translation_scale(
                        pts1[inlier_mask], pts2[inlier_mask],
                        K, R, t_unit,
                        depth_maps[i - 1], depth_maps[i]
                    )

            if scale is not None and scale > 0:
                trans = t_unit.flatten() * scale
                log_print(f"[Pose] Frame {i}: depth-constrained scale={scale:.4f}")
            else:
                trans = t_unit.flatten() * trans_scale
                log_print(f"[Pose] Frame {i}: heuristic scale={trans_scale:.4f}")

            Rt = np.eye(4, dtype=np.float64)
            Rt[:3, :3] = R
            Rt[:3, 3] = trans

            new_pose = all_poses[-1] @ Rt
            all_poses.append(new_pose)

            last_success_pose = new_pose
            last_success_translation = Rt[:3, 3].copy()

        poses = np.array(all_poses)
        if len(poses) >= 4:
            poses = _bundle_adjustment(frames, poses, focal)
        return poses

    def _fallback_pose(self, all_poses: List[np.ndarray], frame_idx: int,
                       last_success_translation: np.ndarray) -> np.ndarray:
        # If we have a reliable motion estimate from previous frames, extrapolate it.
        if len(all_poses) >= 2 and np.linalg.norm(last_success_translation) > 1e-6:
            prev = all_poses[-1]
            prev_prev = all_poses[-2]
            delta_R = prev_prev[:3, :3].T @ prev[:3, :3]
            new_pose = prev.copy()
            new_pose[:3, :3] = prev[:3, :3] @ delta_R
            new_pose[:3, 3] = prev[:3, 3] + prev[:3, :3] @ last_success_translation
            return new_pose

        # No successful motion yet — apply a meaningful perturbation so that
        # triangulation / TSDF fusion doesn't degenerate to a single viewpoint.
        prev_pose = all_poses[-1].copy()
        n = len(all_poses)
        angle = 2.0 * np.pi * n / max(n, 24)
        drift = np.array([np.cos(angle), 0.0, np.sin(angle)], dtype=np.float64) * 0.02
        prev_pose[:3, 3] += drift
        return prev_pose

    def _project_to_3d_filtered(self, frames: List[np.ndarray], depth_maps: np.ndarray,
                                 poses: np.ndarray, focal: float, masks=None):
        all_points = []
        all_colors = []

        h, w = frames[0].shape[:2]

        for i, (frame, depth, pose) in enumerate(zip(frames, depth_maps, poses)):
            depth_flat = depth.flatten()
            valid_mask = depth_flat > 0.005
            if np.sum(valid_mask) > 100:
                depth_threshold = np.percentile(depth_flat[valid_mask], 5)
            else:
                depth_threshold = 0.005
            valid = depth_flat > depth_threshold
            if masks is not None and i < len(masks) and masks[i] is not None:
                mask_flat = masks[i].reshape(-1).astype(bool)
                masked_valid = valid & mask_flat
                if int(np.sum(masked_valid)) >= 100:
                    valid = masked_valid

            if not np.any(valid):
                continue

            yy, xx = np.mgrid[0:h, 0:w]
            # OpenCV/COLMAP convention: +X right, +Y down, +Z forward
            x = (xx - w/2) / focal
            y = (yy - h/2) / focal

            valid_indices = _select_projection_indices(valid, frame, max_count=140000)

            points_cam = np.stack([
                (x.flatten() * depth_flat)[valid_indices],
                (y.flatten() * depth_flat)[valid_indices],
                depth_flat[valid_indices]
            ], axis=1)

            points_world = (pose[:3, :3].T @ (points_cam.T - pose[:3, 3:4])).T

            frame_rgb = frame.reshape(-1, 3).astype(np.float32)
            if frame.dtype == np.uint8 or frame.max() > 1.5:
                frame_rgb = frame_rgb / 255.0
            colors = frame_rgb[valid_indices]

            all_points.append(points_world)
            all_colors.append(colors)

        if not all_points:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        points = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)

        return points, colors

    def reconstruct(self, frames: List[np.ndarray],
                   progress_callback: Optional[Callable[[str, int, int, float], None]] = None) -> Tuple[np.ndarray, np.ndarray]:
        if len(frames) < 2:
            raise ValueError("At least 2 frames required")

        frames = _preprocess_for_reconstruction(frames)

        h, w = frames[0].shape[:2]
        max_dim = 1280
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            log_print(f"[SimpleNeRF] Downsampling frames {w}x{h} -> {new_w}x{new_h}...")
            frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
            h, w = new_h, new_w

        focal = 0.5 * w / np.tan(0.5 * np.pi / 3)

        log_print("[SimpleNeRF] Computing depth maps with MiDaS...")
        if progress_callback:
            progress_callback("depth", 0, len(frames), 0.0)
        depth_maps = MiDaSDepthEstimator.estimate_depth_maps(
            frames,
            progress_callback=lambda cur, tot: progress_callback("depth", cur, tot, 0.0) if progress_callback else None
        )
        all_valid = depth_maps[depth_maps > 0.01]
        depth_median = float(np.median(all_valid)) if len(all_valid) > 0 else 0.5

        log_print("[SimpleNeRF] Estimating camera poses from features...")
        poses = self._estimate_camera_poses_from_features(frames, focal=focal, rescale=True,
                                                          depth_hint=depth_median,
                                                          depth_maps=depth_maps)

        depth_scale = 2.0 / (depth_median + 1e-8)
        scaled_depth_maps = depth_maps * depth_scale

        foreground_masks = None
        try:
            from .foreground_masks import estimate_foreground_masks
            foreground_masks = estimate_foreground_masks(frames, scaled_depth_maps)
        except Exception as e:
            log_print(f"[SimpleNeRF] Foreground mask skipped: {e}")

        log_print("[SimpleNeRF] Projecting to 3D...")
        points, colors = self._project_to_3d_filtered(
            frames, scaled_depth_maps, poses, focal, masks=foreground_masks
        )

        if len(points) > 200000:
            log_print(f"[SimpleNeRF] Downsampling point cloud {len(points)} -> ~200000 (voxel)...")
            points, colors = _voxel_downsample_points(points, colors, max_points=200000)

        try:
            points, colors = _filter_point_cloud(points, colors)
            log_print(f"[SimpleNeRF] After filtering: {len(points)} points")
        except Exception:
            pass

        log_print(f"[SimpleNeRF] Point cloud generated: {len(points)} points")
        return points, colors


def reconstruct_with_nerf(frames: List[np.ndarray], use_full_nerf: bool = False,
                          progress_callback: Optional[Callable[[str, int, int, float], None]] = None) -> Tuple[np.ndarray, np.ndarray, bool]:
    if use_full_nerf:
        if torch.cuda.is_available():
            log_print("[NeRF] Full reconstruction (GPU optimized)...")
            processed = _preprocess_for_reconstruction(frames)
            h, w = processed[0].shape[:2]
            max_dim = 480
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                processed = [cv2.resize(f, (new_w, new_h)) for f in processed]
                h, w = new_h, new_w
            focal = 0.5 * w / np.tan(0.5 * np.pi / 3)
            recon_simple = SimpleNeRFReconstructor()
            depth_maps = MiDaSDepthEstimator.estimate_depth_maps(processed)
            all_valid = depth_maps[depth_maps > 0.01]
            depth_median = float(np.median(all_valid)) if len(all_valid) > 0 else 0.5
            pose_est = recon_simple._estimate_camera_poses_from_features(
                processed, focal=focal, rescale=True, depth_hint=depth_median,
                depth_maps=depth_maps
            )
            trans_range = float(np.linalg.norm(
                np.max(pose_est[:, :3, 3], axis=0) - np.min(pose_est[:, :3, 3], axis=0)
            ))
            scene_radius = max(1.5, trans_range * 1.2)
            reconstructor = NeRFReconstructor(scene_radius=scene_radius)
            points, colors = reconstructor.reconstruct(
                processed, num_iterations=800,
                progress_callback=progress_callback,
                poses=pose_est
            )
            return points, colors, True
        else:
            log_print("[NeRF] WARNING: CUDA not available, falling back to simplified reconstruction")
    log_print("[NeRF] Simplified reconstruction...")
    reconstructor = SimpleNeRFReconstructor()
    points, colors = reconstructor.reconstruct(frames, progress_callback=progress_callback)
    return points, colors, False


def _preprocess_for_reconstruction(frames: List[np.ndarray]) -> List[np.ndarray]:
    processed = []
    for frame in frames:
        if frame.dtype == np.float32 or frame.dtype == np.float64:
            if frame.max() <= 1.0:
                f = (frame * 255).astype(np.uint8)
            else:
                f = frame.astype(np.uint8)
        else:
            f = frame.copy()

        # Mild denoise: COLMAP/SIFT prefers real texture noise. Stronger settings
        # (h=5/templ=7/search=21) wiped out low-contrast object texture and caused
        # SfM registration failures on the chair backside.
        f = cv2.fastNlMeansDenoisingColored(f, None, 3, 3, 5, 13)

        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        f = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

        processed.append(f)
    return processed


def reconstruct_with_pretrained(frames: List[np.ndarray],
                                progress_callback: Optional[Callable[[str, int, int, float], None]] = None,
                                single_frame: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    cache_key = _video_frames_hash(frames)
    sfx = "_single" if single_frame else "_multi"
    cached = _load_cached_result(cache_key, sfx)
    if cached is not None:
        return cached[0], cached[1]

    frames = _preprocess_for_reconstruction(frames)

    h, w = frames[0].shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        log_print(f"[MiDaS] Downsampling {w}x{h} -> {new_w}x{new_h}")
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
        h, w = new_h, new_w

    focal = 0.5 * w / np.tan(0.5 * np.pi / 3)

    if single_frame:
        log_print("[MiDaS] Single-frame reconstruction (pre-trained depth model)")
        best_idx = _pick_best_frame(frames)
        log_print(f"[MiDaS] Using frame {best_idx + 1}/{len(frames)}")
        if progress_callback:
            progress_callback("depth", 1, 3, 0.0)
        depth_map = MiDaSDepthEstimator.estimate_depth(frames[best_idx], normalize=True)
        pose = np.eye(4)
        points, colors = _single_frame_to_3d(frames[best_idx], depth_map, pose, focal)
        if progress_callback:
            progress_callback("depth", 3, 3, 0.0)
    else:
        log_print("[MiDaS] Multi-view reconstruction (pre-trained depth model)")
        recon = SimpleNeRFReconstructor()
        log_print("[MiDaS] Computing depth maps...")
        if progress_callback:
            progress_callback("depth", 0, len(frames), 0.0)
        depth_maps = MiDaSDepthEstimator.estimate_depth_maps(
            frames,
            progress_callback=lambda cur, tot: progress_callback("depth", cur, tot, 0.0) if progress_callback else None
        )
        all_valid = depth_maps[depth_maps > 0.01]
        depth_median = float(np.median(all_valid)) if len(all_valid) > 0 else 0.5

        log_print("[MiDaS] Estimating camera poses...")
        poses = recon._estimate_camera_poses_from_features(frames, focal=focal, rescale=True,
                                                           depth_hint=depth_median,
                                                           depth_maps=depth_maps)

        depth_scale = 2.0 / (depth_median + 1e-8)
        scaled_depth_maps = depth_maps * depth_scale

        foreground_masks = None
        try:
            from .foreground_masks import estimate_foreground_masks
            foreground_masks = estimate_foreground_masks(frames, scaled_depth_maps)
        except Exception as e:
            log_print(f"[MiDaS] Foreground mask skipped: {e}")

        log_print("[MiDaS] Projecting to 3D...")
        if progress_callback:
            progress_callback("depth", len(frames), len(frames), 0.0)
        points, colors = recon._project_to_3d_filtered(
            frames, scaled_depth_maps, poses, focal, masks=foreground_masks
        )

    if len(points) > 200000:
        points, colors = _voxel_downsample_points(points, colors, max_points=200000)

    try:
        points, colors = _filter_point_cloud(points, colors)
        log_print(f"[MiDaS] After filtering: {len(points)} points")
    except Exception:
        pass

    _save_cached_result(cache_key, points, colors, sfx)
    log_print(f"[MiDaS] Point cloud generated: {len(points)} points")
    return points, colors


def _pick_best_frame(frames: List[np.ndarray]) -> int:
    best_idx = 0
    best_score = -1.0
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.shape[-1] == 3 else frame
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var > best_score:
            best_score = laplacian_var
            best_idx = i
    return best_idx


def _single_frame_to_3d(frame: np.ndarray, depth_map: np.ndarray, pose: np.ndarray, focal: float):
    h, w = depth_map.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # OpenCV/COLMAP convention: +X right, +Y down, +Z forward
    x = (xx - w / 2) / focal
    y = (yy - h / 2) / focal

    median_depth = np.median(depth_map[depth_map > 0.01])
    if median_depth < 1e-6:
        median_depth = 0.5
    scaled_depth = depth_map / (median_depth + 1e-8) * 2.0

    points_cam = np.stack([x * scaled_depth, y * scaled_depth, scaled_depth], axis=2).reshape(-1, 3)
    points_world = (pose[:3, :3].T @ (points_cam.T - pose[:3, 3:4])).T

    if frame.dtype == np.float32 or frame.dtype == np.float64:
        if frame.max() <= 1.0:
            colors = frame.reshape(-1, 3).astype(np.float32)
        else:
            colors = frame.reshape(-1, 3).astype(np.float32) / 255.0
    else:
        colors = frame.reshape(-1, 3).astype(np.float32) / 255.0

    return points_world, colors


def _project_to_3d_scaled(frames: List[np.ndarray], depth_maps: np.ndarray,
                          poses: np.ndarray, focal: float):
    all_points = []
    all_colors = []
    h, w = depth_maps.shape[1:3]

    ref_depth = depth_maps[0]
    ref_center = ref_depth[h // 4:3 * h // 4, w // 4:3 * w // 4]
    ref_center = ref_center[ref_center > 0.01]
    ref_median = float(np.median(ref_center)) if len(ref_center) > 0 else 0.5
    if ref_median < 1e-6:
        ref_median = 0.5
    ref_scale = 2.0 / (ref_median + 1e-8)

    for i, (frame, depth, pose) in enumerate(zip(frames, depth_maps, poses)):
        frame_center = depth[h // 4:3 * h // 4, w // 4:3 * w // 4]
        frame_center = frame_center[frame_center > 0.01]
        frame_median = float(np.median(frame_center)) if len(frame_center) > 0 else ref_median
        if frame_median < 1e-6:
            frame_median = ref_median
        frame_scale = ref_scale * (ref_median / (frame_median + 1e-8))

        scaled_depth = depth * frame_scale
        yy, xx = np.mgrid[0:h, 0:w]
        # OpenCV/COLMAP convention: +X right, +Y down, +Z forward
        x = (xx - w / 2) / focal
        y = (yy - h / 2) / focal

        points_cam = np.stack([x * scaled_depth, y * scaled_depth, scaled_depth], axis=2).reshape(-1, 3)
        points_world = (pose[:3, :3].T @ (points_cam.T - pose[:3, 3:4])).T

        if frame.dtype == np.float32 or frame.dtype == np.float64:
            if frame.max() <= 1.0:
                c = frame.reshape(-1, 3).astype(np.float32)
            else:
                c = frame.reshape(-1, 3).astype(np.float32) / 255.0
        else:
            c = frame.reshape(-1, 3).astype(np.float32) / 255.0

        all_points.append(points_world)
        all_colors.append(c)

    return np.concatenate(all_points, axis=0), np.concatenate(all_colors, axis=0)


def cluster_point_cloud(points: np.ndarray, colors: np.ndarray,
                        eps: Optional[float] = None,
                        min_samples: int = 80) -> List[Tuple[np.ndarray, np.ndarray]]:
    if len(points) < min_samples * 2:
        return [(points, colors)]

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import DBSCAN

    # Remove NaN / Inf points that would break clustering
    finite = np.isfinite(points).all(axis=1)
    if not np.all(finite):
        log_print(f"[Cluster] Removing {np.sum(~finite)} non-finite points before clustering")
        points = points[finite]
        colors = colors[finite]
        if len(points) < min_samples * 2:
            return [(points, colors)]

    if eps is None:
        bbox_size = np.max(points, axis=0) - np.min(points, axis=0)
        eps = float(np.linalg.norm(bbox_size) * 0.025)
        if not np.isfinite(eps) or eps <= 0.0:
            eps = 0.1

    scaler = StandardScaler()
    points_scaled = scaler.fit_transform(points)

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(points_scaled)

    unique_labels = np.unique(labels)
    if len(unique_labels) <= 2 and -1 in unique_labels:
        return [(points, colors)]

    clusters: List[Tuple[np.ndarray, np.ndarray]] = []
    for label in unique_labels:
        if label == -1:
            continue
        mask = labels == label
        cluster_points = points[mask]
        cluster_colors = colors[mask]
        if len(cluster_points) >= min_samples:
            clusters.append((cluster_points, cluster_colors))

    if len(clusters) <= 1:
        return [(points, colors)]

    return clusters


class ZoeDepthEstimator:
    _model = None
    _device = None
    _processor = None
    _model_source = ""

    @classmethod
    def _ensure_loaded(cls):
        if cls._model is not None:
            return cls._model
        # Try CUDA first; fall back to CPU if the GPU is too old or too new
        # for the installed PyTorch build (e.g. Blackwell RTX 50-series needs
        # PyTorch >=2.12 with CUDA >=12.8).
        cls._device = torch.device("cpu")
        if _torch_cuda_usable():
            try:
                _test = torch.zeros(1, device="cuda")
                cls._device = torch.device("cuda")
            except Exception:
                log_print("[Depth] GPU not supported by this PyTorch build, using CPU")

        try:
            from zoedepth.models.builder import build_model
            from zoedepth.utils.config import get_config
            conf = get_config("zoedepth_nk", "infer")
            cls._model = build_model(conf).to(cls._device)
            cls._model.eval()
            cls._model_source = "zoedepth_pkg"
            log_print("[Depth] Loaded: local zoedepth package (metric depth)")
            return cls._model
        except ImportError:
            pass

        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            model_name = "depth-anything/Depth-Anything-V2-Small-hf"
            cls._processor = AutoImageProcessor.from_pretrained(model_name)
            cls._model = AutoModelForDepthEstimation.from_pretrained(model_name).to(cls._device)
            cls._model.eval()
            cls._model_source = "depth_anything_v2"
            log_print("[Depth] Loaded: Depth-Anything-V2 via HuggingFace")
            return cls._model
        except Exception as e2:
            log_print(f"[Depth] Depth-Anything-V2 load failed: {e2}")

        raise ImportError(
            "[Depth] 无法加载任何深度估计模型。\n"
            "请安装: pip install transformers timm"
        )

    @classmethod
    def estimate_depth(cls, frame_rgb: np.ndarray) -> np.ndarray:
        model = cls._ensure_loaded()
        if frame_rgb.dtype == np.float32 or frame_rgb.dtype == np.float64:
            if frame_rgb.max() <= 1.0:
                img = (frame_rgb * 255).astype(np.uint8)
            else:
                img = frame_rgb.astype(np.uint8)
        else:
            img = frame_rgb
        h, w = img.shape[:2]
        try:
            if cls._model_source == "depth_anything_v2":
                pil_img = Image.fromarray(img)
                inputs = cls._processor(images=pil_img, return_tensors="pt")
                inputs = {k: v.to(cls._device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = model(**inputs)
                    pred = outputs.predicted_depth
                pred = F.interpolate(
                    pred.unsqueeze(1), size=(h, w),
                    mode="bicubic", align_corners=False
                ).squeeze()
                depth = pred.cpu().numpy().astype(np.float32)
            else:
                pil_img = Image.fromarray(img)
                with torch.no_grad():
                    depth = model.infer_pil(pil_img, output_type="numpy")
                if depth.ndim == 3:
                    depth = depth.squeeze()
                if depth.shape[:2] != (h, w):
                    depth = cv2.resize(depth.astype(np.float32), (w, h))
            return depth.astype(np.float32)
        except Exception as e:
            log_print(f"[Depth] Inference failed, falling back to MiDaS: {e}")
            return MiDaSDepthEstimator.estimate_depth(frame_rgb)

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


def reconstruct_with_tsdf(frames: List[np.ndarray],
                          progress_callback=None) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    frames = _preprocess_for_reconstruction(frames)

    if len(frames) < 5:
        raise ValueError("TSDF reconstruction requires at least 5 frames")

    h, w = frames[0].shape[:2]
    max_dim = 960
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        log_print(f"[TSDF] Downsampling {w}x{h} -> {new_w}x{new_h}")
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
        h, w = new_h, new_w

    # Use same FOV=60° convention as all other reconstruction paths
    focal_length_px = 0.5 * w / np.tan(0.5 * np.pi / 3)
    log_print(f"[TSDF] Using focal length: {focal_length_px:.1f} px (FOV=60)")

    depth_source = "unknown"
    log_print("[TSDF] Computing depth maps...")
    if progress_callback:
        progress_callback("depth", 0, len(frames), 0.0)
    
    try:
        depth_maps = ZoeDepthEstimator.estimate_depth_maps(
            frames,
            progress_callback=lambda cur, tot: progress_callback("depth", cur, tot, 0.0) if progress_callback else None
        )
        depth_source = ZoeDepthEstimator._model_source
        log_print(f"[TSDF] Depth source: {depth_source}")
    except Exception:
        log_print("[TSDF] Depth model failed, falling back to MiDaS")
        depth_maps = MiDaSDepthEstimator.estimate_depth_maps(
            frames,
            progress_callback=lambda cur, tot: progress_callback("depth", cur, tot, 0.0) if progress_callback else None
        )
        depth_source = "midas_fallback"

    # Multi-view depth alignment — only needed for relative depth estimators.
    # Metric depth (ZoeDepth) is already consistent across viewpoints.
    if depth_source == "zoedepth_pkg":
        log_print("[TSDF] Using metric depth — skipping multi-view alignment")
    else:
        log_print(f"[TSDF] Applying multi-view depth alignment (source: {depth_source})")
        depth_maps = _process_depth_multiview(depth_maps)

    log_print("[TSDF] Estimating camera poses...")
    recon = SimpleNeRFReconstructor()
    # Use actual median depth from the multi-view-processed maps as hint
    _valid = depth_maps[depth_maps > 0.01]
    _tsdf_depth_hint = float(np.median(_valid)) if len(_valid) > 0 else 0.5
    poses = recon._estimate_camera_poses_from_features(
        frames, focal=focal_length_px, rescale=True, depth_hint=_tsdf_depth_hint,
        depth_maps=depth_maps
    )

    poses = _validate_and_adjust_poses(poses)

    pose_stats = _analyze_poses(poses)
    log_print(f"[TSDF] Pose analysis: trans_range={pose_stats['trans_range']:.3f}m, rot_range={pose_stats['rot_range']:.2f}deg")

    try:
        import open3d as o3d

        # Estimate scene scale from pose trajectory and depth statistics.
        # The pose translations from feature matching are in small arbitrary
        # units (~0.03–0.15 per frame).  Scale them to match the physical
        # depth range so the TSDF volume is correctly sized.
        _valid_depth = depth_maps[(depth_maps > 0.01) & np.isfinite(depth_maps)]
        init_depth_median = float(np.median(_valid_depth)) if len(_valid_depth) > 100 else 0.5
        if init_depth_median < 0.01:
            init_depth_median = 0.5

        if depth_source == "zoedepth_pkg":
            # Metric depth: depth values are already in real meters.
            # Only scale the poses to match the physical depth range.
            pose_scale = 2.0 / (init_depth_median + 1e-8)
            poses_world = poses.copy()
            poses_world[:, :3, 3] *= pose_scale
            depth_world = depth_maps  # keep metric values as-is

            scene_scale = _estimate_scene_scale(poses_world, depth_world)
            voxel_size = max(0.005, scene_scale * 0.008)
            depth_trunc = max(3.0, scene_scale * 2.5)
            sdf_trunc = voxel_size * 4

            # Use metric depth directly — clip to trunc range for TSDF
            depth_maps_scaled = depth_world
            poses_scaled = poses_world
            target_depth_range = depth_trunc  # metric, already in meters
        else:
            # Relative depth with unified scale (median ≈ 2.0).
            # Scale poses to match the depth range directly.
            pose_scale = 2.0 / (init_depth_median + 1e-8)
            poses_world = poses.copy()
            poses_world[:, :3, 3] *= pose_scale
            depth_world = depth_maps * pose_scale

            scene_scale = _estimate_scene_scale(poses_world, depth_world)
            voxel_size = max(0.005, scene_scale * 0.008)
            depth_trunc = max(3.0, scene_scale * 2.5)
            sdf_trunc = voxel_size * 4

            depth_maps_scaled = depth_world
            poses_scaled = poses_world
            target_depth_range = depth_trunc

        foreground_masks = None
        try:
            from .foreground_masks import estimate_foreground_masks
            foreground_masks = estimate_foreground_masks(frames, depth_maps_scaled)
            coverage = [float(np.mean(m)) for m in foreground_masks if m is not None]
            if coverage:
                log_print(f"[TSDF] Foreground mask coverage: {np.mean(coverage):.1%}")
        except Exception as e:
            log_print(f"[TSDF] Foreground mask skipped: {e}")

        log_print(f"[TSDF] Depth range: 0 to {target_depth_range:.2f}m")

        if progress_callback:
            progress_callback("tsdf", 0, len(frames), 0.0)

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, focal_length_px, focal_length_px, w / 2, h / 2)
        depth_scale_value = 65535.0 / depth_trunc

        for i, (frame, depth_map, pose) in enumerate(zip(frames, depth_maps_scaled, poses_scaled)):
            depth_valid = np.isfinite(depth_map) & (depth_map > 0.05) & (depth_map < depth_trunc)
            if foreground_masks is not None and i < len(foreground_masks) and foreground_masks[i] is not None:
                mask = foreground_masks[i]
                if mask.shape != depth_map.shape[:2]:
                    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                masked_valid = depth_valid & mask
                if int(np.sum(masked_valid)) >= 100:
                    depth_valid = masked_valid
            if int(np.sum(depth_valid)) < 100:
                continue

            scaled_depth = np.where(depth_valid, np.clip(depth_map, 0.05, depth_trunc), 0.0)

            depth_uint16 = (scaled_depth * depth_scale_value).astype(np.uint16)
            color_uint8 = frame.astype(np.uint8)

            color_o3d = o3d.geometry.Image(color_uint8)
            depth_o3d = o3d.geometry.Image(depth_uint16)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d, depth_o3d,
                depth_scale=depth_scale_value,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False
            )

            # Poses in this pipeline are world-to-camera, which is what Open3D expects.
            volume.integrate(rgbd, intrinsic, pose)

            if progress_callback and (i + 1) % 3 == 0:
                progress_callback("tsdf", i + 1, len(frames), 0.0)

        if progress_callback:
            progress_callback("tsdf", len(frames), len(frames), 0.0)

        log_print("[TSDF] Extracting mesh from volume...")
        if progress_callback:
            progress_callback("extract", 1, 3, 0.0)
        mesh_o3d = volume.extract_triangle_mesh()
        mesh_o3d.compute_vertex_normals()

        vertices = np.asarray(mesh_o3d.vertices)
        faces = np.asarray(mesh_o3d.triangles)

        if len(vertices) == 0 or len(faces) == 0:
            raise RuntimeError("TSDF mesh empty")

        # Remove vertices with NaN / Inf (can happen at volume boundaries)
        finite_verts = np.isfinite(vertices).all(axis=1)
        if not np.all(finite_verts):
            log_print(f"[TSDF] Removing {np.sum(~finite_verts)} non-finite vertices")
            keep_vert_indices = np.where(finite_verts)[0]
            old_to_new = {old: new for new, old in enumerate(keep_vert_indices)}
            vertices = vertices[keep_vert_indices]
            new_faces = []
            for face in faces:
                if all(v in old_to_new for v in face):
                    new_faces.append([old_to_new[v] for v in face])
            faces = np.array(new_faces, dtype=faces.dtype)
            mesh_o3d = o3d.geometry.TriangleMesh()
            mesh_o3d.vertices = o3d.utility.Vector3dVector(vertices)
            mesh_o3d.triangles = o3d.utility.Vector3iVector(faces)
            if len(vertices) == 0 or len(faces) == 0:
                raise RuntimeError("TSDF mesh empty after NaN removal")

        log_print(f"[TSDF] Raw mesh: {len(vertices)} vertices, {len(faces)} faces")
        if progress_callback:
            progress_callback("extract", 2, 3, 0.0)

        raw_faces = len(faces)
        target_faces = 120000
        if raw_faces > target_faces:
            if raw_faces > 1000000:
                log_print(f"[TSDF] {raw_faces} faces is too large for quadric, using vertex clustering...")
                mesh_o3d = mesh_o3d.simplify_vertex_clustering(
                    voxel_size=voxel_size * 3,
                    contraction=o3d.geometry.SimplificationContraction.Average
                )
                mesh_o3d.compute_vertex_normals()
                vertices = np.asarray(mesh_o3d.vertices)
                faces = np.asarray(mesh_o3d.triangles)
                if len(faces) > target_faces * 4:
                    mesh_o3d = mesh_o3d.simplify_vertex_clustering(
                        voxel_size=voxel_size * 6,
                        contraction=o3d.geometry.SimplificationContraction.Average
                    )
                    mesh_o3d.compute_vertex_normals()
                    vertices = np.asarray(mesh_o3d.vertices)
                    faces = np.asarray(mesh_o3d.triangles)
            else:
                log_print(f"[TSDF] Simplifying mesh from {raw_faces} → ~{target_faces} faces...")
                try:
                    mesh_o3d = mesh_o3d.simplify_quadric_decimation(target_faces)
                    mesh_o3d.compute_vertex_normals()
                    vertices = np.asarray(mesh_o3d.vertices)
                    faces = np.asarray(mesh_o3d.triangles)
                except Exception as se:
                    log_print(f"[TSDF] Quadric decimation failed ({se}), trying vertex clustering...")
                    mesh_o3d = mesh_o3d.simplify_vertex_clustering(
                        voxel_size=voxel_size * 4,
                        contraction=o3d.geometry.SimplificationContraction.Average
                    )
                    mesh_o3d.compute_vertex_normals()
                    vertices = np.asarray(mesh_o3d.vertices)
                    faces = np.asarray(mesh_o3d.triangles)

        vertex_colors = np.asarray(mesh_o3d.vertex_colors)
        if vertex_colors.size > 0 and vertex_colors.max() <= 1.0:
            vertex_colors = (vertex_colors * 255).astype(np.uint8)

        if len(vertices) > 1000:
            log_print(f"[TSDF] Post-processing mesh...")
            try:
                mesh_o3d = mesh_o3d.remove_degenerate_triangles()
                try:
                    mesh_o3d = mesh_o3d.remove_duplicate_triangles()
                except AttributeError:
                    pass
                try:
                    mesh_o3d = mesh_o3d.remove_duplicate_vertices()
                except AttributeError:
                    pass
                try:
                    mesh_o3d = mesh_o3d.remove_non_manifold_edges()
                except AttributeError:
                    pass
                
                try:
                    mesh_o3d = mesh_o3d.filter_smooth_laplacian(number_of_iterations=1)
                except AttributeError:
                    pass
                mesh_o3d.compute_vertex_normals()
                
                vertices = np.asarray(mesh_o3d.vertices)
                faces = np.asarray(mesh_o3d.triangles)
                vertex_colors = np.asarray(mesh_o3d.vertex_colors)
                if vertex_colors.size > 0 and vertex_colors.max() <= 1.0:
                    vertex_colors = (vertex_colors * 255).astype(np.uint8)
                log_print(f"[TSDF] Post-processed: {len(vertices)} vertices, {len(faces)} faces")
            except Exception as e:
                log_print(f"[TSDF] Post-processing skipped: {e}")
        
        if len(vertex_colors) == 0:
            vertex_colors = np.ones((len(vertices), 3), dtype=np.uint8) * 200

        if progress_callback:
            progress_callback("extract", 3, 3, 0.0)
        log_print(f"[TSDF] Final mesh: {len(vertices)} vertices, {len(faces)} faces")
        return vertices, faces, vertex_colors

    except Exception as e:
        log_print(f"[TSDF] TSDF fusion failed ({e}), falling back to point cloud + Poisson")
        # Use globally-consistent depth scaling (not per-frame) and match
        # the pose translations to the same world units.
        fallback_scale = 2.5
        scaled_depths = depth_maps * fallback_scale
        fallback_poses = poses.copy()
        fallback_poses[:, :3, 3] *= fallback_scale

        fallback_masks = None
        try:
            from .foreground_masks import estimate_foreground_masks
            fallback_masks = estimate_foreground_masks(frames, scaled_depths)
        except Exception:
            pass
        points, colors = _project_pairwise(
            frames, scaled_depths, fallback_poses, focal_length_px, masks=fallback_masks
        )
        return points, None, colors


def _project_pairwise(frames, depth_maps, poses, focal, masks=None):
    all_points = []
    all_colors = []
    h, w = frames[0].shape[:2]

    for i, (frame, depth, pose) in enumerate(zip(frames, depth_maps, poses)):
        yy, xx = np.mgrid[0:h, 0:w]
        x = (xx - w / 2) / focal
        y = -(yy - h / 2) / focal
        depth_flat = depth.flatten()
        valid = depth_flat > 0.02
        if masks is not None and i < len(masks) and masks[i] is not None:
            mask_flat = masks[i].reshape(-1).astype(bool)
            masked_valid = valid & mask_flat
            if int(np.sum(masked_valid)) >= 100:
                valid = masked_valid
        if not np.any(valid):
            continue
        valid_indices = _select_projection_indices(valid, frame, max_count=140000)
        points_cam = np.stack([
            (x.flatten() * depth_flat)[valid_indices],
            (y.flatten() * depth_flat)[valid_indices],
            depth_flat[valid_indices]
        ], axis=1)
        points_world = (pose[:3, :3].T @ (points_cam.T - pose[:3, 3:4])).T
        if frame.dtype == np.float32 or frame.dtype == np.float64:
            if frame.max() > 1.5:
                c = frame.reshape(-1, 3).astype(np.float32) / 255.0
            else:
                c = frame.reshape(-1, 3).astype(np.float32)
        else:
            c = frame.reshape(-1, 3).astype(np.float32) / 255.0
        all_points.append(points_world)
        all_colors.append(c[valid_indices])
    if not all_points:
        return np.zeros((0, 3)), np.zeros((0, 3))
    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    if len(points) > 200000:
        points, colors = _voxel_downsample_points(points, colors, max_points=200000)
    return points, colors
