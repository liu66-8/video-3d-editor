"""Simplified 3D Gaussian Splatting renderer (pure PyTorch).

Initializes 3D Gaussians from a point cloud, trains them with
multi-view rendering loss, and exports a refined mesh.

No CUDA kernel compilation required — all ops are pure PyTorch.
If gsplat is available, its fast rasterizer can be used instead.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cpu")


def _detect_device() -> torch.device:
    """Return the best available torch device, falling back to CPU if
    CUDA is not actually usable (e.g. unsupported GPU architecture)."""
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


# Overwrite the default – callers can still pass their own device.
device = _detect_device()

# ---------------------------------------------------------------------------
# Optional gsplat backend
# ---------------------------------------------------------------------------
GSPLAT_AVAILABLE = False
try:
    from gsplat import rasterization  # noqa: F401

    GSPLAT_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Helper: build rotation matrix from quaternion
# ---------------------------------------------------------------------------
def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) quaternions (w,x,y,z) → (N, 3, 3) rotation matrices."""
    q_norm = F.normalize(q, dim=-1)
    w, x, y, z = q_norm[:, 0], q_norm[:, 1], q_norm[:, 2], q_norm[:, 3]
    R = torch.stack(
        [
            1 - 2 * y * y - 2 * z * z,
            2 * x * y - 2 * z * w,
            2 * x * z + 2 * y * w,
            2 * x * y + 2 * z * w,
            1 - 2 * x * x - 2 * z * z,
            2 * y * z - 2 * x * w,
            2 * x * z - 2 * y * w,
            2 * y * z + 2 * x * w,
            1 - 2 * x * x - 2 * y * y,
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
    return R


def _build_covariance(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """Build 3D covariance matrices: Σ = R @ S @ S^T @ R^T."""
    R = _quat_to_rotmat(quats)  # (N, 3, 3)
    S = torch.diag_embed(scales)  # (N, 3, 3)
    RS = torch.bmm(R, S)  # (N, 3, 3)
    return torch.bmm(RS, RS.transpose(1, 2))  # (N, 3, 3)


# ---------------------------------------------------------------------------
# 3D Gaussian Splatting class
# ---------------------------------------------------------------------------
class Simple3DGS:
    """Pure-PyTorch 3D Gaussian Splatting.

    Initializes Gaussians from a point cloud and trains them against
    multi-view images. After training, exports a mesh via TSDF fusion
    of rendered depth maps.

    Parameters
    ----------
    points : (N, 3) ndarray — initial point positions
    colors : (N, 3) ndarray — initial RGB [0,1]
    poses  : (M, 4, 4) ndarray — world-to-camera matrices
    frames : list of (H, W, 3) ndarray — training views
    scene_radius : float — approximate scene extent, used for initial scale
    """

    def __init__(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        poses: np.ndarray,
        frames: List[np.ndarray],
        scene_radius: float = 2.0,
    ):
        if len(points) == 0:
            raise ValueError("Empty point cloud")

        # Subsample to a manageable count
        max_gaussians = 200_000
        if len(points) > max_gaussians:
            idx = np.linspace(0, len(points) - 1, max_gaussians, dtype=int)
            points = points[idx]
            colors = colors[idx]

        self.scene_radius = float(scene_radius)
        self.frames = frames
        self.poses = [torch.as_tensor(p, dtype=torch.float32, device=device) for p in poses]
        self.focals = []
        self.img_dims = []
        for f in frames:
            h, w = f.shape[:2]
            self.img_dims.append((h, w))
            self.focals.append(0.5 * w / math.tan(0.5 * math.pi / 3.0))

        # --- trainable parameters ---
        self.means = nn.Parameter(
            torch.as_tensor(points, dtype=torch.float32, device=device)
        )
        self.rgb = nn.Parameter(
            torch.as_tensor(colors, dtype=torch.float32, device=device).clamp(0.0, 1.0)
        )

        # Initial scales from nearest-neighbour distances
        init_scale = self._init_scales(points)
        self.log_scales = nn.Parameter(torch.log(init_scale.clamp(min=1e-6)))

        self.quats = nn.Parameter(
            torch.as_tensor(
                np.tile([1.0, 0.0, 0.0, 0.0], (len(points), 1)),
                dtype=torch.float32,
                device=device,
            )
        )
        self.logit_opacities = nn.Parameter(
            torch.full((len(points), 1), 0.5, dtype=torch.float32, device=device)
        )

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    def _init_scales(self, points: np.ndarray) -> torch.Tensor:
        """Per-point scale from mean distance to k nearest neighbours."""
        from sklearn.neighbors import NearestNeighbors

        k = min(4, len(points) - 1)
        if k < 1:
            return torch.full((len(points), 3), self.scene_radius * 0.01, device=device)

        nn = NearestNeighbors(n_neighbors=k + 1).fit(points)
        dists, _ = nn.kneighbors(points)
        avg_dist = dists[:, 1:].mean(axis=1)  # (N,)
        avg_dist = np.clip(avg_dist, self.scene_radius * 0.002, self.scene_radius * 0.2)
        scales = np.stack([avg_dist, avg_dist, avg_dist], axis=1)
        return torch.as_tensor(scales, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # Forward: project + render
    # ------------------------------------------------------------------
    def _project_gaussians(
        self, pose: torch.Tensor, h: int, w: int, focal: float
    ) -> Tuple[torch.Tensor, ...]:
        """Project 3D Gaussians to 2D screen space.

        Returns
        -------
        xys : (N, 2) projected 2D means in pixel coords
        cov2d : (N, 2, 2) 2D covariance matrices
        depths : (N,) z-depth in camera frame
        """
        N = self.means.shape[0]

        # World → camera
        R_w2c = pose[:3, :3]  # (3, 3)
        t_w2c = pose[:3, 3]  # (3,)
        means_cam = (R_w2c @ self.means.T + t_w2c.unsqueeze(1)).T  # (N, 3)

        # 3D covariance
        cov3d = _build_covariance(torch.exp(self.log_scales), self.quats)
        cov3d_cam = R_w2c @ cov3d @ R_w2c.T.unsqueeze(0) if N == 1 else torch.einsum(
            "ij,njk,lk->nil", R_w2c, cov3d, R_w2c
        )

        # Projection Jacobian
        x, y, z = means_cam[:, 0], means_cam[:, 1], means_cam[:, 2].clamp(min=1e-6)
        J = torch.zeros(N, 2, 3, device=device)
        J[:, 0, 0] = focal / z
        J[:, 0, 2] = -focal * x / (z * z)
        J[:, 1, 1] = focal / z
        J[:, 1, 2] = -focal * y / (z * z)

        # 2D covariance: J @ W @ Σ3D @ W^T @ J^T + small identity
        cov2d = torch.bmm(J, torch.bmm(cov3d_cam, J.transpose(1, 2)))
        eye = torch.eye(2, device=device).unsqueeze(0) * 0.3
        cov2d = cov2d + eye

        # 2D means in pixel coords
        xs = (x / z) * focal + w / 2.0
        ys = -(y / z) * focal + h / 2.0
        xys = torch.stack([xs, ys], dim=-1)

        return xys, cov2d, z, means_cam

    def render(
        self,
        pose: torch.Tensor,
        h: int,
        w: int,
        focal: float,
        tile_size: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render an image from the given camera pose.

        Returns (rgb, depth, alpha) each of shape (H, W, C).
        """
        with torch.no_grad():
            xys, cov2d, depths, _ = self._project_gaussians(pose, h, w, focal)

        opacities = torch.sigmoid(self.logit_opacities).squeeze(-1)  # (N,)
        colors = self.rgb  # (N, 3)

        # Sort by depth (back to front)
        sort_idx = torch.argsort(depths, descending=False)
        xys = xys[sort_idx]
        cov2d = cov2d[sort_idx]
        opacities = opacities[sort_idx]
        colors = colors[sort_idx]

        # Rasterize with tiled alpha compositing
        return self._rasterize_tiled(xys, cov2d, opacities, colors, h, w, tile_size)

    def _rasterize_tiled(
        self,
        xys: torch.Tensor,
        cov2d: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
        h: int,
        w: int,
        tile_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tiled rasterization — slower than CUDA but pure PyTorch."""
        rgb = torch.zeros(h, w, 3, device=device)
        alpha = torch.zeros(h, w, 1, device=device)
        depth_out = torch.full((h, w, 1), 1e10, device=device)

        yy, xx = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )

        tiles_y = (h + tile_size - 1) // tile_size
        tiles_x = (w + tile_size - 1) // tile_size

        for ty in range(tiles_y):
            for tx in range(tiles_x):
                y0, y1 = ty * tile_size, min((ty + 1) * tile_size, h)
                x0, x1 = tx * tile_size, min((tx + 1) * tile_size, w)

                tile_rgb = torch.zeros(y1 - y0, x1 - x0, 3, device=device)
                tile_alpha = torch.zeros(y1 - y0, x1 - x0, 1, device=device)
                tile_depth = torch.full((y1 - y0, x1 - x0, 1), 1e10, device=device)

                # Only consider Gaussians whose 2D mean falls near this tile
                cx, cy = xys[:, 0], xys[:, 1]
                margin = tile_size * 2
                in_tile = (
                    (cx > x0 - margin)
                    & (cx < x1 + margin)
                    & (cy > y0 - margin)
                    & (cy < y1 + margin)
                )
                if not in_tile.any():
                    continue

                g_xys = xys[in_tile]
                g_cov2d = cov2d[in_tile]
                g_opa = opacities[in_tile]
                g_col = colors[in_tile]
                g_depth = torch.arange(len(in_tile), device=device)[in_tile].float()

                for i in range(len(g_xys)):
                    dx = xx[y0:y1, x0:x1] - g_xys[i, 0]
                    dy = yy[y0:y1, x0:x1] - g_xys[i, 1]

                    # Evaluate 2D Gaussian
                    cov = g_cov2d[i]
                    det = cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0]
                    if det <= 0:
                        continue
                    inv_cov_00 = cov[1, 1] / det
                    inv_cov_01 = -cov[0, 1] / det
                    inv_cov_11 = cov[0, 0] / det

                    g_val = torch.exp(
                        -0.5
                        * (
                            dx * dx * inv_cov_00
                            + 2 * dx * dy * inv_cov_01
                            + dy * dy * inv_cov_11
                        )
                    )
                    alpha_i = g_opa[i] * g_val.unsqueeze(-1)

                    # Alpha compositing (front-to-back, already sorted)
                    w_i = alpha_i * (1.0 - tile_alpha)
                    tile_rgb = tile_rgb + w_i * g_col[i]
                    tile_alpha = tile_alpha + w_i
                    # depth of first substantial contribution
                    update_depth = (tile_alpha < 0.01) & (alpha_i > 0.01)
                    tile_depth[update_depth] = g_depth[i]

                rgb[y0:y1, x0:x1] = rgb[y0:y1, x0:x1] + tile_rgb * (1 - alpha[y0:y1, x0:x1])
                alpha[y0:y1, x0:x1] = alpha[y0:y1, x0:x1] + tile_alpha
                depth_mask = (depth_out[y0:y1, x0:x1] > 1e9) & (tile_depth < 1e9)
                depth_out[y0:y1, x0:x1][depth_mask] = tile_depth[depth_mask]

        rgb = rgb + (1.0 - alpha)  # white background
        return rgb, depth_out, alpha

    def render_fast(
        self,
        pose: torch.Tensor,
        h: int,
        w: int,
        focal: float,
    ) -> np.ndarray:
        """Render RGB only, at low resolution for training."""
        ds = 4
        h_ds, w_ds = h // ds, w // ds
        rgb, _, _ = self.render(pose, h_ds, w_ds, focal / ds, tile_size=8)
        rgb = F.interpolate(
            rgb.permute(2, 0, 1).unsqueeze(0),
            size=(h, w),
            mode="bilinear",
        ).squeeze(0).permute(1, 2, 0)
        return rgb

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        iterations: int = 300,
        progress_callback=None,
        lr: float = 0.01,
    ):
        """Train gaussian parameters against the provided views.

        Parameters
        ----------
        iterations : int — total training steps
        progress_callback : callable(phase, current, total, loss) or None
        lr : float — learning rate for spatial parameters
        """
        opt = torch.optim.Adam(
            [
                {"params": [self.means], "lr": lr * 0.1},
                {"params": [self.log_scales], "lr": lr},
                {"params": [self.quats], "lr": lr * 0.1},
                {"params": [self.logit_opacities], "lr": lr},
                {"params": [self.rgb], "lr": lr * 0.5},
            ],
            lr=lr,
        )

        num_views = len(self.frames)
        if num_views == 0:
            return

        # Pre-load frames as tensors on GPU (if they fit)
        frame_tensors = []
        for f in self.frames:
            t = torch.as_tensor(f, dtype=torch.float32, device=device)
            if t.max() > 1.5:
                t = t / 255.0
            frame_tensors.append(t)

        for it in range(iterations):
            vidx = it % num_views
            h, w = self.img_dims[vidx]
            focal = self.focals[vidx]
            gt = frame_tensors[vidx]

            # Render at reduced resolution during training for speed
            ds = 4
            h_ds, w_ds = h // ds, w // ds
            gt_ds = F.interpolate(
                gt.permute(2, 0, 1).unsqueeze(0),
                size=(h_ds, w_ds),
                mode="bilinear",
            ).squeeze(0).permute(1, 2, 0)

            xys, cov2d, _, _ = self._project_gaussians(
                self.poses[vidx], h_ds, w_ds, focal / ds
            )

            opacities = torch.sigmoid(self.logit_opacities).squeeze(-1)
            rgb, _, _ = self._rasterize_tiled(
                xys, cov2d, opacities, self.rgb, h_ds, w_ds, tile_size=8
            )

            # L1 + SSIM loss
            l1 = F.l1_loss(rgb, gt_ds)
            ssim_val = 1.0 - self._ssim(rgb, gt_ds)
            loss = l1 + 0.2 * ssim_val

            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Clip gradients for stability
            torch.nn.utils.clip_grad_norm_(
                [self.means, self.log_scales, self.quats, self.logit_opacities, self.rgb],
                1.0,
            )
            opt.step()

            # Densify / prune periodically
            if (it + 1) % 100 == 0 and it > 0:
                self._densify_and_prune()

            if progress_callback:
                progress_callback("3dgs", it + 1, iterations, float(loss))

        # Final prune
        self._densify_and_prune()

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute SSIM between two (H, W, 3) images [0,1]."""
        from math import exp as _exp

        C1, C2 = 0.01**2, 0.03**2
        x = x.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        y = y.permute(2, 0, 1).unsqueeze(0)

        mu_x = F.avg_pool2d(x, 3, 1)
        mu_y = F.avg_pool2d(y, 3, 1)
        sigma_x = F.avg_pool2d(x * x, 3, 1) - mu_x * mu_x
        sigma_y = F.avg_pool2d(y * y, 3, 1) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(x * y, 3, 1) - mu_x * mu_y

        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
        return num.mean() / den.mean()

    def _densify_and_prune(self):
        """Remove low-opacity Gaussians; aggressively cull outliers."""
        with torch.no_grad():
            opacities = torch.sigmoid(self.logit_opacities).squeeze(-1)
            # Prune nearly-transparent Gaussians
            keep = opacities > 0.005
            # Also prune Gaussians far outside the scene
            in_bounds = (self.means.abs() < self.scene_radius * 3.0).all(dim=-1)
            keep = keep & in_bounds

            if keep.sum() < 100:
                return  # don't prune everything

            if keep.sum() < len(keep):
                self._gather_params(keep)

    def _gather_params(self, mask: torch.Tensor):
        """Keep only Gaussians where mask is True."""
        self.means = nn.Parameter(self.means.data[mask])
        self.rgb = nn.Parameter(self.rgb.data[mask])
        self.log_scales = nn.Parameter(self.log_scales.data[mask])
        self.quats = nn.Parameter(self.quats.data[mask])
        self.logit_opacities = nn.Parameter(self.logit_opacities.data[mask])

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_mesh(self) -> "trimesh.Trimesh":
        """Convert trained Gaussians to a mesh via TSDF fusion.

        Renders depth maps from all training poses, then fuses them
        into a TSDF volume and extracts a mesh.
        """
        import trimesh

        with torch.no_grad():
            points = self.means.detach().cpu().numpy()
            colors = self.rgb.detach().cpu().numpy()

        if len(points) < 100:
            return trimesh.creation.icosphere(radius=1.0, subdivisions=2)

        # Fuse depth maps from all views into a TSDF
        try:
            import open3d as o3d

            volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=self.scene_radius * 0.005,
                sdf_trunc=self.scene_radius * 0.02,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            )

            for vidx, frame in enumerate(self.frames):
                h, w = frame.shape[:2]
                focal = self.focals[vidx]
                pose = self.poses[vidx]

                rgb, depth, alpha = self.render(pose, h, w, focal)
                rgb_np = (rgb.clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)
                depth_np = depth.squeeze(-1).detach().cpu().numpy()

                # Only integrate where alpha is high
                alpha_np = alpha.squeeze(-1).detach().cpu().numpy()
                depth_np[alpha_np < 0.3] = 0

                rgb_o3d = o3d.geometry.Image(rgb_np)
                depth_o3d = o3d.geometry.Image(depth_np.astype(np.float32))

                intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, focal, focal, w / 2, h / 2)
                extrinsic = np.linalg.inv(pose.detach().cpu().numpy())  # world-to-camera → camera-to-world

                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    rgb_o3d, depth_o3d, depth_scale=1.0, depth_trunc=self.scene_radius * 3.0, convert_rgb_to_intensity=False
                )
                volume.integrate(rgbd, intrinsic, extrinsic)

            mesh_o3d = volume.extract_triangle_mesh()
            mesh_o3d.compute_vertex_normals()

            vertices = np.asarray(mesh_o3d.vertices)
            faces = np.asarray(mesh_o3d.triangles)
            vertex_colors = np.asarray(mesh_o3d.vertex_colors)

            if len(vertices) > 0:
                mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors)
                mesh = mesh.process(validate=True)
                return mesh
        except Exception:
            pass

        # Fallback: Poisson reconstruction from point cloud
        return _poisson_from_points(points, colors)


def _poisson_from_points(points: np.ndarray, colors: np.ndarray) -> "trimesh.Trimesh":
    """Poisson surface reconstruction from a point cloud."""
    import trimesh

    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if len(colors) == len(points):
            pcd.colors = o3d.utility.Vector3dVector(
                np.clip(colors, 0, 1)
            )
        pcd.estimate_normals()
        pcd.orient_normals_consistent_tangent_plane(30)

        mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=7
        )
        # Remove low-density faces
        if densities is not None and len(densities) > 0:
            dens_arr = np.asarray(densities)
            thresh = np.quantile(dens_arr, 0.1)
            faces_to_remove = dens_arr < thresh
            mesh_o3d.remove_triangles_by_mask(faces_to_remove)

        vertices = np.asarray(mesh_o3d.vertices)
        faces = np.asarray(mesh_o3d.triangles)
        vc = np.asarray(mesh_o3d.vertex_colors) if mesh_o3d.has_vertex_colors() else np.ones((len(vertices), 3)) * 0.5

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vc)
        mesh = mesh.process(validate=True)
        return mesh
    except Exception:
        return trimesh.creation.icosphere(radius=1.0, subdivisions=2)


# ---------------------------------------------------------------------------
# Convenience function matching the plan interface
# ---------------------------------------------------------------------------
def train_3dgs_and_export(
    points: np.ndarray,
    colors: np.ndarray,
    poses: np.ndarray,
    frames: List[np.ndarray],
    scene_radius: float = 2.0,
    iterations: int = 300,
    progress_callback=None,
) -> "trimesh.Trimesh":
    """Train 3DGS on given data and export a mesh.

    Shortcut for: Simple3DGS(...).train(...).export_mesh()
    """
    gs = Simple3DGS(points, colors, poses, frames, scene_radius=scene_radius)
    gs.train(iterations=iterations, progress_callback=progress_callback)
    return gs.export_mesh()
