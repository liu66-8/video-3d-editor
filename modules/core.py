from __future__ import annotations

import os
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh
from sklearn.cluster import KMeans

try:
    from config.config import get_config
    _cfg = get_config()
    POISSON_DEPTH = _cfg.get("reconstruction.poisson_depth", 8)
except Exception:
    POISSON_DEPTH = 8

MATERIALS = {
    "金属": {"color": [0.78, 0.8, 0.86], "metallic": 1.0, "roughness": 0.08, "gloss": 0.95},
    "木质": {"color": [0.58, 0.38, 0.22], "metallic": 0.0, "roughness": 0.78, "gloss": 0.18},
    "塑料": {"color": [0.9, 0.15, 0.15], "metallic": 0.0, "roughness": 0.34, "gloss": 0.38},
    "玻璃": {"color": [0.72, 0.88, 0.98], "metallic": 0.0, "roughness": 0.03, "gloss": 0.98},
    "石材": {"color": [0.56, 0.56, 0.59], "metallic": 0.0, "roughness": 0.92, "gloss": 0.08},
    "陶瓷": {"color": [0.92, 0.92, 0.88], "metallic": 0.0, "roughness": 0.5, "gloss": 0.32},
}

LIGHT_TYPES = ["环境光", "方向光", "点光源"]


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float
    codec: str = ""


@dataclass
class SceneInstance:
    instance_id: int
    label: str
    mesh: trimesh.Trimesh
    material_name: str = "默认"
    visible: bool = True


@dataclass
class LightItem:
    light_id: int
    light_type: str
    color: str = "#ffffff"
    intensity: float = 1.0
    position: Tuple[float, float, float] = (20.0, 20.0, 20.0)
    enabled: bool = True


@dataclass
class SceneState:
    mesh: Optional[trimesh.Trimesh] = None
    instances: List[SceneInstance] = field(default_factory=list)
    lights: List[LightItem] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class RecognitionResult:
    labels: List[str]
    probabilities: List[float]


@dataclass
class ReconstructionResult:
    mesh: trimesh.Trimesh
    points: np.ndarray
    colors: np.ndarray
    frame_count: int
    quality: str
    method: str = ""
    instance_meshes: List[SceneInstance] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def extract_frames(video_path: str, max_frames: int = 24) -> Tuple[List[np.ndarray], VideoInfo]:
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

    duration = frame_count / fps if fps > 0 else 0.0

    frames: List[np.ndarray] = []

    if frame_count <= 0:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(frames) > max_frames:
            step = max(1, len(frames) // max_frames)
            frames = [frames[i] for i in range(0, len(frames), step)][:max_frames]
        frame_count = len(frames)
    else:
        if frame_count <= max_frames:
            indices_step = np.arange(0, frame_count)
        else:
            step = max(1, frame_count // max_frames)
            end_frame = frame_count - max(1, step // 4)
            indices = np.linspace(0, end_frame, max_frames, dtype=int)
            indices_step = indices

        indices = indices_step[:max_frames]

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
        ret, prev_frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB))
        prev_idx = int(indices[0])

        for idx in indices[1:]:
            if int(idx) > prev_idx + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                prev_idx = int(idx)
            else:
                break

    cap.release()

    if len(frames) == 0:
        raise RuntimeError("无法从视频中提取帧")

    frame_count = max(frame_count, len(frames))

    return frames, VideoInfo(
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration=duration,
        codec=fourcc_str
    )


def preprocess_frames(frames: List[np.ndarray], target_size: Tuple[int, int] = (384, 384)) -> List[np.ndarray]:
    processed = []
    target_h, target_w = target_size
    for frame in frames:
        h, w = frame.shape[:2]
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        if new_h != target_h or new_w != target_w:
            padded = np.zeros((target_h, target_w, 3), dtype=resized.dtype)
            y_off = (target_h - new_h) // 2
            x_off = (target_w - new_w) // 2
            padded[y_off:y_off+new_h, x_off:x_off+new_w] = resized
            resized = padded

        denoised = cv2.fastNlMeansDenoisingColored(resized, None, 10, 10, 7, 21)

        lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        eq = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

        normalized = eq.astype(np.float32) / 255.0

        processed.append(normalized)
    return processed


def build_point_cloud_from_frames(frames: List[np.ndarray]):
    """从视频帧生成稠密点云"""
    if not frames:
        return np.zeros((0, 3)), np.zeros((0, 3))
    
    all_points = []
    all_colors = []
    h, w = frames[0].shape[0], frames[0].shape[1]
    
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
        
        yy, xx = np.mgrid[0:h, 0:w]
        xx_norm = (xx - w/2) / (w/2)
        yy_norm = (yy - h/2) / (h/2)
        radial = np.sqrt(xx_norm ** 2 + yy_norm ** 2)
        
        base_depth = 0.8 - gray * 0.4
        edge_depth = grad_mag * 0.25
        radial_depth = radial * 0.15
        motion_depth = (i / len(frames)) * 0.3
        
        depth = base_depth + edge_depth + radial_depth + motion_depth
        depth = np.clip(depth, 0.2, 2.0)
        
        coords = np.stack([
            xx_norm * depth, 
            yy_norm * depth, 
            depth
        ], axis=2).reshape(-1, 3)
        
        colors = frame.reshape(-1, 3)
        
        edge_conf = grad_mag.flatten()
        keep_mask = edge_conf > np.percentile(edge_conf, 25)
        all_points.append(coords[keep_mask])
        all_colors.append(colors[keep_mask])
    
    if not all_points:
        return np.zeros((0, 3)), np.zeros((0, 3))
    
    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)
        
        pcd, _ = pcd.remove_radius_outlier(nb_points=16, radius=0.05)
        
        pcd = pcd.voxel_down_sample(voxel_size=0.015)
        
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
    except (ImportError, Exception) as e:
        if len(points) > 80000:
            idx = np.random.choice(len(points), 80000, replace=False)
            points = points[idx]
            colors = colors[idx]
    
    return points, colors


def _smooth_mesh_geometry(mesh: trimesh.Trimesh, normalize: bool = True) -> trimesh.Trimesh:
    try:
        mesh = mesh.process(validate=True)
    except Exception:
        pass
    if normalize:
        try:
            mesh = mesh.smoothed()
        except Exception:
            pass
    try:
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        if len(vertices) and len(faces):
            centroid = vertices.mean(axis=0, keepdims=True)
            vertices = vertices - centroid
            if normalize:
                max_extent = np.max(np.linalg.norm(vertices, axis=1))
                if max_extent > 1e-6:
                    vertices = vertices / max_extent * 1.2
            vc = None
            if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
                vc = mesh.visual.vertex_colors
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces,
                                  vertex_colors=vc, process=False)
    except Exception:
        pass
    return mesh


def _build_instance_meshes_from_points(points: np.ndarray, colors: np.ndarray) -> List[SceneInstance]:
    from .nerf_reconstructor import cluster_point_cloud

    # DBSCAN is O(n²) — subsample to avoid MemoryError
    max_cluster_pts = 15000
    if len(points) > max_cluster_pts:
        idx = np.linspace(0, len(points) - 1, max_cluster_pts, dtype=int)
        pts_sample = points[idx]
        cols_sample = colors[idx]
    else:
        pts_sample = points
        cols_sample = colors

    clusters = cluster_point_cloud(pts_sample, cols_sample)

    if len(clusters) <= 1:
        return []

    instances: List[SceneInstance] = []
    for idx, (cluster_pts, cluster_colors) in enumerate(clusters):
        if len(cluster_pts) < 50:
            continue
        try:
            sub_mesh = point_cloud_to_mesh(cluster_pts, cluster_colors)
            instances.append(SceneInstance(
                instance_id=idx,
                label=f"物体{idx + 1}",
                mesh=sub_mesh
            ))
        except Exception:
            pass

    return instances


def _clean_reconstruction_point_cloud(points: np.ndarray, colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """清理重建点云：去除背景/地面/远离主体的离群点，保留主体最大簇。"""
    if len(points) == 0:
        return points, colors

    if colors is None or len(colors) != len(points):
        colors = np.ones((len(points), 3), dtype=np.float32) * 0.5

    finite = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    if len(points) < 200:
        return points, colors

    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    dist_keep = dist <= np.percentile(dist, 99)
    points = points[dist_keep]
    colors = colors[dist_keep]
    if len(points) < 200:
        return points, colors

    # 裁剪明显的底部平面/背景漂浮点，只保留主体高度范围。
    z_low, z_high = np.percentile(points[:, 2], [1.0, 99.0])
    z_keep = (points[:, 2] >= z_low) & (points[:, 2] <= z_high)
    points = points[z_keep]
    colors = colors[z_keep]
    if len(points) < 200:
        return points, colors

    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        bbox = np.max(points, axis=0) - np.min(points, axis=0)
        eps = max(float(np.linalg.norm(bbox) * 0.025), 0.025)
        labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=40, print_progress=False))
        valid_labels = labels[labels >= 0]
        if len(valid_labels) > 0:
            counts = np.bincount(valid_labels)
            largest = int(np.argmax(counts))
            keep = labels == largest
            if np.sum(keep) >= max(150, int(0.2 * len(points))):
                points = points[keep]
                colors = colors[keep]
    except Exception:
        pass

    return points, colors


def _keep_largest_mesh_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """保留最大连通网格，去掉Poisson/凸包产生的小碎片。"""
    try:
        components = mesh.split(only_watertight=False)
        if not components:
            return mesh
        largest = max(components, key=lambda m: len(m.faces))
        if len(largest.faces) >= max(20, int(0.2 * len(mesh.faces))):
            return largest
    except Exception:
        pass
    return mesh


def point_cloud_to_mesh(points, colors):
    """点云到网格的重建 - 优先使用Open3D Poisson重建"""
    points, colors = _clean_reconstruction_point_cloud(np.asarray(points), np.asarray(colors))
    if len(points) == 0:
        return trimesh.creation.icosphere(radius=1.0, subdivisions=2)

    mesh = None

    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=40)
        )
        pcd.orient_normals_towards_camera_location(
            camera_location=np.array([0.0, 0.0, 3.0])
        )

        mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=POISSON_DEPTH, width=0, scale=1.1, linear_fit=True
        )

        vertices = np.asarray(mesh_o3d.vertices)
        faces = np.asarray(mesh_o3d.triangles)

        if len(vertices) > 0 and len(faces) > 0:
            density_threshold = np.quantile(densities, 0.02)
            vertices_to_remove = densities < density_threshold
            mesh_o3d.remove_vertices_by_mask(vertices_to_remove)

            mesh_o3d = mesh_o3d.remove_degenerate_triangles()
            mesh_o3d = mesh_o3d.remove_duplicate_triangles()
            mesh_o3d = mesh_o3d.remove_duplicate_vertices()
            mesh_o3d = mesh_o3d.remove_non_manifold_edges()

            mesh_o3d.compute_vertex_normals()

            poisson_verts = np.asarray(mesh_o3d.vertices)
            poisson_faces = np.asarray(mesh_o3d.triangles)
            from scipy.spatial import cKDTree
            tree = cKDTree(points)
            _, nn_idx = tree.query(poisson_verts, k=1)
            vertex_colors = (colors[nn_idx] * 255).astype(np.uint8)
            mesh = trimesh.Trimesh(
                vertices=poisson_verts,
                faces=poisson_faces,
                vertex_colors=vertex_colors
            )

            mesh = _smooth_mesh_geometry(mesh)
            mesh = _keep_largest_mesh_component(mesh)
            mesh = _smooth_mesh_geometry(mesh)

            if not mesh.is_empty and len(mesh.faces) > 0:
                return mesh
    except Exception:
        pass

    try:
        from scipy.spatial import Delaunay
        import itertools

        center = points.mean(axis=0)
        points_centered = points - center
        scale = np.max(np.linalg.norm(points_centered, axis=1))
        if scale == 0:
            scale = 1.0
        points_normalized = points_centered / scale

        tri = Delaunay(points_normalized)
        alpha = 0.25
        tetras = tri.simplices

        valid_faces = []
        face_counts = {}
        for tetra in tetras:
            edges = []
            for i, j in itertools.combinations(range(4), 2):
                edges.append(np.linalg.norm(points_normalized[tetra[i]] - points_normalized[tetra[j]]))
            avg_edge = np.mean(edges)
            if avg_edge < alpha:
                for face in itertools.combinations(tetra, 3):
                    face_key = tuple(sorted(face))
                    face_counts[face_key] = face_counts.get(face_key, 0) + 1

        for face_key, count in face_counts.items():
            if count == 1:
                valid_faces.append(list(face_key))

        if valid_faces:
            mesh = trimesh.Trimesh(
                vertices=points,
                faces=np.array(valid_faces),
                vertex_colors=(colors * 255).astype(np.uint8)
            )
            mesh.process(validate=True)
            if not mesh.is_empty:
                mesh = _smooth_mesh_geometry(mesh)
                mesh = _keep_largest_mesh_component(mesh)
                return _smooth_mesh_geometry(mesh)
    except Exception:
        pass

    try:
        import open3d as o3d
        pcd_fallback = o3d.geometry.PointCloud()
        pcd_fallback.points = o3d.utility.Vector3dVector(points)
        pcd_fallback.colors = o3d.utility.Vector3dVector(colors)
        pcd_fallback.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
        radii = [0.02, 0.04, 0.08]
        mesh_o3d_bp = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd_fallback, o3d.utility.DoubleVector(radii)
        )
        if len(mesh_o3d_bp.vertices) > 0 and len(mesh_o3d_bp.triangles) > 0:
            from scipy.spatial import cKDTree
            bp_verts = np.asarray(mesh_o3d_bp.vertices)
            tree = cKDTree(points)
            _, nn_idx = tree.query(bp_verts, k=1)
            mesh = trimesh.Trimesh(
                vertices=bp_verts,
                faces=np.asarray(mesh_o3d_bp.triangles),
                vertex_colors=(colors[nn_idx] * 255).astype(np.uint8)
            )
            mesh = _smooth_mesh_geometry(mesh)
            mesh = _keep_largest_mesh_component(mesh)
            return _smooth_mesh_geometry(mesh)
    except Exception:
        pass

    cloud = trimesh.points.PointCloud(points, colors=(colors * 255).astype(np.uint8))
    mesh = cloud.convex_hull
    if mesh.is_empty or len(mesh.faces) == 0:
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
    mesh = _smooth_mesh_geometry(mesh)
    mesh = _keep_largest_mesh_component(mesh)
    return _smooth_mesh_geometry(mesh)


def _clean_reconstruction_point_cloud(points: np.ndarray, colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Clean outliers without discarding chair legs, arms, or caster wheels."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32) if colors is not None else None
    if len(points) == 0:
        return points, np.zeros((0, 3), dtype=np.float32)
    if colors is None or len(colors) != len(points):
        colors = np.ones((len(points), 3), dtype=np.float32) * 0.5

    finite = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    if len(points) < 200:
        return points, colors

    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    keep = dist <= np.percentile(dist, 99.5)
    points = points[keep]
    colors = colors[keep]
    if len(points) < 200:
        return points, colors

    lo, hi = np.percentile(points[:, 2], [0.5, 99.5])
    keep = (points[:, 2] >= lo) & (points[:, 2] <= hi)
    points = points[keep]
    colors = colors[keep]

    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=3.0)
        points = np.asarray(pcd.points).astype(np.float32)
        colors = np.asarray(pcd.colors).astype(np.float32)
    except Exception:
        pass

    return points, colors


def _mesh_scene_extent(points: np.ndarray) -> float:
    if len(points) == 0:
        return 1.0
    bbox = np.max(points, axis=0) - np.min(points, axis=0)
    extent = float(np.linalg.norm(bbox))
    return extent if np.isfinite(extent) and extent > 1e-6 else 1.0


def _keep_significant_mesh_components(mesh: trimesh.Trimesh, min_faces_ratio: float = 0.006) -> trimesh.Trimesh:
    try:
        components = mesh.split(only_watertight=False)
        if not components:
            return mesh
        total_faces = max(1, len(mesh.faces))
        min_faces = max(24, int(total_faces * min_faces_ratio))
        kept = [m for m in components if len(m.faces) >= min_faces]
        if not kept:
            kept = sorted(components, key=lambda m: len(m.faces), reverse=True)[:8]
        if len(kept) == 1:
            return kept[0]
        return trimesh.util.concatenate(kept)
    except Exception:
        return mesh


def _prepare_meshing_pcd(points: np.ndarray, colors: np.ndarray):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0).astype(np.float64))

    extent = _mesh_scene_extent(points)
    voxel = max(extent * 0.0018, 0.006)
    if len(points) > 160000:
        pcd = pcd.voxel_down_sample(voxel_size=voxel)
    elif len(points) > 90000:
        pcd = pcd.voxel_down_sample(voxel_size=voxel * 0.7)

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=3.6)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(extent * 0.018, 0.05),
            max_nn=40,
        )
    )
    try:
        pcd.orient_normals_consistent_tangent_plane(30)
    except Exception:
        pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
    return pcd


def _mesh_from_o3d(mesh_o3d, source_points: np.ndarray, source_colors: np.ndarray) -> trimesh.Trimesh:
    vertices = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    if len(vertices) == 0 or len(faces) == 0:
        return trimesh.Trimesh()

    from scipy.spatial import cKDTree
    tree = cKDTree(source_points)
    _, nn_idx = tree.query(vertices, k=1)
    vertex_colors = (np.clip(source_colors[nn_idx], 0.0, 1.0) * 255).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)
    try:
        mesh = mesh.process(validate=True)
    except Exception:
        pass
    return _keep_significant_mesh_components(mesh)


def _ball_pivoting_mesh(points: np.ndarray, colors: np.ndarray) -> Optional[trimesh.Trimesh]:
    try:
        import open3d as o3d
        from scipy.spatial import cKDTree

        pcd = _prepare_meshing_pcd(points, colors)
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors)
        if len(pts) < 100:
            return None

        sample_count = min(8000, len(pts))
        sample_idx = np.linspace(0, len(pts) - 1, sample_count, dtype=int)
        tree = cKDTree(pts)
        dists, _ = tree.query(pts[sample_idx], k=2)
        nn = dists[:, 1]
        nn = nn[np.isfinite(nn) & (nn > 1e-8)]
        if len(nn) == 0:
            return None
        radius = float(np.percentile(nn, 65))
        radii = [radius * f for f in (1.15, 1.7, 2.6, 4.0, 6.5, 10.0)]
        mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(radii)
        )
        mesh_o3d = mesh_o3d.remove_degenerate_triangles()
        mesh_o3d = mesh_o3d.remove_duplicate_triangles()
        mesh_o3d = mesh_o3d.remove_duplicate_vertices()
        mesh_o3d.compute_vertex_normals()
        mesh = _mesh_from_o3d(mesh_o3d, pts, cols)
        if not mesh.is_empty and len(mesh.faces) >= 100:
            return mesh
    except Exception:
        return None
    return None


def _poisson_mesh(points: np.ndarray, colors: np.ndarray) -> Optional[trimesh.Trimesh]:
    try:
        import open3d as o3d

        pcd = _prepare_meshing_pcd(points, colors)
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors)
        if len(pts) < 100:
            return None

        mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=POISSON_DEPTH, width=0, scale=1.04, linear_fit=True
        )
        densities = np.asarray(densities)
        if len(densities) == len(mesh_o3d.vertices):
            mesh_o3d.remove_vertices_by_mask(densities < np.quantile(densities, 0.035))
        mesh_o3d = mesh_o3d.remove_degenerate_triangles()
        mesh_o3d = mesh_o3d.remove_duplicate_triangles()
        mesh_o3d = mesh_o3d.remove_duplicate_vertices()
        mesh_o3d = mesh_o3d.remove_non_manifold_edges()
        mesh_o3d.compute_vertex_normals()
        mesh = _mesh_from_o3d(mesh_o3d, pts, cols)
        if not mesh.is_empty and len(mesh.faces) >= 100:
            return mesh
    except Exception:
        return None
    return None


def _alpha_shape_mesh(points: np.ndarray, colors: np.ndarray) -> Optional[trimesh.Trimesh]:
    try:
        import open3d as o3d
        from scipy.spatial import cKDTree

        pcd = _prepare_meshing_pcd(points, colors)
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors)
        if len(pts) < 100:
            return None

        sample_count = min(8000, len(pts))
        sample_idx = np.linspace(0, len(pts) - 1, sample_count, dtype=int)
        tree = cKDTree(pts)
        dists, _ = tree.query(pts[sample_idx], k=2)
        nn = dists[:, 1]
        nn = nn[np.isfinite(nn) & (nn > 1e-8)]
        if len(nn) == 0:
            return None

        base = float(np.percentile(nn, 80))
        for factor in (4.5, 7.0, 11.0, 17.0, 25.0):
            mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                pcd, alpha=base * factor
            )
            mesh_o3d = mesh_o3d.remove_degenerate_triangles()
            mesh_o3d = mesh_o3d.remove_duplicate_triangles()
            mesh_o3d = mesh_o3d.remove_duplicate_vertices()
            mesh_o3d.compute_vertex_normals()
            mesh = _mesh_from_o3d(mesh_o3d, pts, cols)
            if not mesh.is_empty and len(mesh.faces) >= 500:
                return mesh
    except Exception:
        return None
    return None


def point_cloud_to_mesh(points, colors):
    """Convert point cloud to mesh while preserving thin chair structures."""
    points, colors = _clean_reconstruction_point_cloud(points, colors)
    if len(points) == 0:
        return trimesh.creation.icosphere(radius=1.0, subdivisions=2)

    mesh = _ball_pivoting_mesh(points, colors)
    if mesh is not None and len(mesh.faces) >= 1000:
        return mesh

    mesh = _alpha_shape_mesh(points, colors)
    if mesh is not None:
        return mesh

    mesh = _poisson_mesh(points, colors)
    if mesh is not None:
        return mesh

    cloud = trimesh.points.PointCloud(points, colors=(np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8))
    try:
        mesh = cloud.convex_hull
        return _keep_significant_mesh_components(mesh)
    except Exception:
        return trimesh.creation.icosphere(radius=1.0, subdivisions=2)


def reconstruct_from_video(frames: List[np.ndarray]) -> ReconstructionResult:
    from .nerf_reconstructor import _preprocess_for_reconstruction, SimpleNeRFReconstructor, MiDaSDepthEstimator

    processed = _preprocess_for_reconstruction(frames)

    h, w = processed[0].shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        processed = [cv2.resize(f, (new_w, new_h)) for f in processed]
        h, w = new_h, new_w

    focal = 0.5 * w / np.tan(0.5 * np.pi / 3)

    depth_maps = MiDaSDepthEstimator.estimate_depth_maps(processed)
    all_valid = depth_maps[depth_maps > 0.01]
    depth_median = float(np.median(all_valid)) if len(all_valid) > 0 else 0.5

    recon = SimpleNeRFReconstructor()
    if len(processed) >= 2:
        poses = recon._estimate_camera_poses_from_features(processed, focal=focal, rescale=True,
                                                           depth_hint=depth_median,
                                                           depth_maps=depth_maps)
    else:
        poses = np.array([np.eye(4)])

    depth_scale = 2.0 / (depth_median + 1e-8)
    scaled_depth_maps = depth_maps * depth_scale

    points, colors = recon._project_to_3d_filtered(processed, scaled_depth_maps, poses, focal)

    if len(points) > 500000:
        from .nerf_reconstructor import _voxel_downsample_points
        points, colors = _voxel_downsample_points(points, colors, max_points=min(500000, len(points)))

    try:
        from .nerf_reconstructor import _filter_point_cloud
        points, colors = _filter_point_cloud(points, colors)
    except Exception:
        pass

    mesh = point_cloud_to_mesh(points, colors)
    instance_meshes = _build_instance_meshes_from_points(points, colors)
    quality = "high" if len(frames) >= 8 else "medium" if len(frames) >= 4 else "basic"
    return ReconstructionResult(mesh=mesh, points=points, colors=colors, frame_count=len(frames),
                               quality=quality, method="传统SfM", instance_meshes=instance_meshes)


def reconstruct_from_video_nerf(frames: List[np.ndarray], use_full_nerf: bool = False, 
                                progress_callback=None) -> ReconstructionResult:
    from .nerf_reconstructor import reconstruct_with_nerf
    
    points, colors, actually_full = reconstruct_with_nerf(frames, use_full_nerf=use_full_nerf, 
                                          progress_callback=progress_callback)
    
    if len(points) == 0:
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
        quality = "basic"
        method = "NeRF (降级)" if use_full_nerf and not actually_full else "NeRF"
        instance_meshes = []
    else:
        mesh = point_cloud_to_mesh(points, colors)
        instance_meshes = _build_instance_meshes_from_points(points, colors)
        if actually_full:
            quality = "high"
            method = "NeRF (完整版)"
        elif use_full_nerf:
            quality = "medium"
            method = "NeRF (简化版 - CUDA不可用)"
        else:
            quality = "medium"
            method = "NeRF (简化版)"
    
    return ReconstructionResult(mesh=mesh, points=points, colors=colors, frame_count=len(frames),
                               quality=quality, method=method, instance_meshes=instance_meshes)


def reconstruct_from_video_pretrained(frames: List[np.ndarray], 
                                      progress_callback=None,
                                      single_frame: bool = False) -> ReconstructionResult:
    from .nerf_reconstructor import reconstruct_with_pretrained
    
    points, colors = reconstruct_with_pretrained(frames, progress_callback=progress_callback,
                                                  single_frame=single_frame)
    
    if len(points) == 0:
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
        quality = "basic"
        method = "MiDaS (故障回退)"
        instance_meshes = []
    else:
        mesh = point_cloud_to_mesh(points, colors)
        instance_meshes = _build_instance_meshes_from_points(points, colors)
        quality = "high"
        method = "MiDaS (单帧)" if single_frame else "MiDaS (多视角)"
    
    return ReconstructionResult(mesh=mesh, points=points, colors=colors, frame_count=len(frames),
                               quality=quality, method=method, instance_meshes=instance_meshes)


def reconstruct_video_tsdf(frames: List[np.ndarray],
                           progress_callback=None) -> ReconstructionResult:
    from .nerf_reconstructor import reconstruct_with_tsdf

    result = reconstruct_with_tsdf(frames, progress_callback=progress_callback)
    vertices, faces_or_none, vertex_colors = result

    if faces_or_none is not None:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces_or_none,
                               vertex_colors=vertex_colors, process=False)
        try:
            mesh = mesh.process(validate=True)
        except Exception:
            pass
        mesh = _smooth_mesh_geometry(mesh, normalize=False)
        points = vertices
        if vertex_colors.dtype == np.uint8 or (vertex_colors.size > 0 and vertex_colors.max() > 1.5):
            colors = vertex_colors.astype(np.float32) / 255.0
        else:
            colors = vertex_colors.astype(np.float32)
        quality = "high"
        method = "Depth-V2 + TSDF融合"
    else:
        points = vertices
        colors = vertex_colors if vertex_colors is not None and len(vertex_colors) == len(points) else np.ones((len(points), 3), dtype=np.float32) * 0.5
        if len(points) == 0:
            mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
            quality = "basic"
        else:
            mesh = point_cloud_to_mesh(points, colors)
            quality = "medium"
        method = "Depth-V2 + Poisson (TSDF降级)"

    instance_meshes = _build_instance_meshes_from_points(points, colors) if len(points) > 0 else []
    return ReconstructionResult(mesh=mesh, points=points, colors=colors, frame_count=len(frames),
                               quality=quality, method=method, instance_meshes=instance_meshes)


def load_mesh(file_obj):
    if file_obj is None:
        raise ValueError("文件对象不能为空")
    
    suffix = Path(file_obj.name).suffix.lower()
    valid_exts = ['.obj', '.ply', '.stl', '.glb', '.gltf', '.off']
    if suffix not in valid_exts:
        raise ValueError(f"不支持的文件格式: {suffix}，支持格式: {', '.join(valid_exts)}")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_obj.read())
        temp_path = tmp.name
    
    try:
        mesh = trimesh.load(temp_path, force="mesh")
    except Exception as e:
        os.unlink(temp_path)
        raise RuntimeError(f"加载模型失败: {str(e)}")
    
    os.unlink(temp_path)
    
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.dump()))
    
    if mesh is None or (hasattr(mesh, 'is_empty') and mesh.is_empty):
        raise RuntimeError("加载的模型为空")
    
    return mesh


def mesh_to_vertices_faces(mesh):
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def _mesh_from_face_mask(mesh, face_mask):
    sub = mesh.submesh([face_mask], append=True, repair=True)
    if isinstance(sub, list):
        sub = sub[0]
    return sub


def segment_instances(mesh):
    """实例分割 - 结合连通区域分析和几何特征聚类"""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    
    if len(vertices) < 20:
        return [SceneInstance(instance_id=0, label="实例1", mesh=mesh.copy())]
    
    # 构建网格的邻接关系
    vertex_adjacency = [[] for _ in range(len(vertices))]
    for face in faces:
        for i in range(3):
            a, b = face[i], face[(i+1)%3]
            if b not in vertex_adjacency[a]:
                vertex_adjacency[a].append(b)
            if a not in vertex_adjacency[b]:
                vertex_adjacency[b].append(a)
    
    # 使用BFS进行连通区域分析
    visited = np.zeros(len(vertices), dtype=bool)
    components = []
    
    for i in range(len(vertices)):
        if not visited[i]:
            queue = deque([i])
            visited[i] = True
            component = []
            while queue:
                v = queue.popleft()
                component.append(v)
                for neighbor in vertex_adjacency[v]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            components.append(component)
    
    # 过滤太小的连通分量
    min_component_size = max(20, len(vertices) // 80)
    valid_components = [c for c in components if len(c) >= min_component_size]
    
    # 如果连通分量太少，使用K-Means细分
    if len(valid_components) < 2:
        k = min(8, max(2, len(vertices) // 500))
        k = max(2, k)
        
        feature_parts = [
            vertices,
            np.linalg.norm(vertices, axis=1, keepdims=True)
        ]
        if mesh.vertex_normals is not None and len(mesh.vertex_normals) == len(vertices):
            feature_parts.append(np.asarray(mesh.vertex_normals) * 0.5)
        if mesh.visual and hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            vc = mesh.visual.vertex_colors
            if len(vc) == len(vertices):
                feature_parts.append(vc[:, :3].astype(np.float32) / 255.0 * 0.3)
        features = np.hstack(feature_parts)
        
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(features)
        
        instances = []
        for idx, label in enumerate(np.unique(labels)):
            mask = labels == label
            face_mask = np.any(mask[faces], axis=1)
            if np.sum(face_mask) == 0:
                continue
            sub = _mesh_from_face_mask(mesh, face_mask)
            if len(sub.vertices) < 10:
                continue
            instances.append(SceneInstance(instance_id=idx, label=f"实例{idx + 1}", mesh=sub))
        
        return instances if instances else [SceneInstance(instance_id=0, label="实例1", mesh=mesh.copy())]
    
    # 基于连通分量创建实例
    instances = []
    for idx, component in enumerate(valid_components):
        vertex_mask = np.zeros(len(vertices), dtype=bool)
        vertex_mask[component] = True
        face_mask = np.any(vertex_mask[faces], axis=1)
        
        if np.sum(face_mask) == 0:
            continue
        
        sub = _mesh_from_face_mask(mesh, face_mask)
        
        if len(sub.vertices) < 10:
            continue
        
        instances.append(SceneInstance(instance_id=idx, label=f"实例{idx + 1}", mesh=sub))
    
    return instances if instances else [SceneInstance(instance_id=0, label="实例1", mesh=mesh.copy())]


def _material_tint(mesh: trimesh.Trimesh, material_name: str) -> np.ndarray:
    """基于物理属性的材质着色"""
    material = MATERIALS[material_name]
    base = np.array(material["color"], dtype=np.float32)
    vertices = np.asarray(mesh.vertices)
    
    if len(vertices) == 0:
        return np.tile(np.append(base, 1.0) * 255, (0, 1))
    
    center = vertices.mean(axis=0, keepdims=True)
    dist = np.linalg.norm(vertices - center, axis=1)
    dist_norm = dist / (dist.max() + 1e-6)
    
    height = vertices[:, 2]
    height_norm = (height - height.min()) / (height.max() - height.min() + 1e-6)
    
    roughness = material.get("roughness", 0.5)
    metallic = material.get("metallic", 0.0)
    
    if material_name == "金属":
        shade = 0.75 + 0.25 * (1.0 - dist_norm) * (1.0 - roughness)
        specular_highlights = 0.15 * (1.0 - dist_norm) * metallic
        rgb = np.clip(base[None, :] * shade[:, None] + specular_highlights[:, None], 0.0, 1.0)
    
    elif material_name == "玻璃":
        shade = 0.85 + 0.15 * height_norm
        transparency = 0.3 * (1.0 - roughness)
        rgb = np.clip(base[None, :] * shade[:, None], 0.7, 1.0)
    
    elif material_name == "木质":
        grain_pattern = np.sin(vertices[:, 0] * 8) * np.cos(vertices[:, 1] * 8) * 0.05
        shade = 0.78 + 0.18 * (0.6 * dist_norm + 0.4 * height_norm) + grain_pattern
        rgb = np.clip(base[None, :] * np.clip(shade[:, None], 0.6, 1.0), 0.0, 1.0)
    
    elif material_name == "塑料":
        shade = 0.85 + 0.12 * (1.0 - 0.5 * dist_norm + 0.5 * height_norm)
        rgb = np.clip(base[None, :] * shade[:, None], 0.0, 1.0)
    
    elif material_name == "石材":
        noise = np.random.RandomState(42).uniform(-0.08, 0.08, len(vertices))
        shade = 0.70 + 0.20 * (0.5 * dist_norm + 0.5 * height_norm) + noise
        rgb = np.clip(base[None, :] * np.clip(shade[:, None], 0.55, 1.0), 0.0, 1.0)
    
    elif material_name == "陶瓷":
        shade = 0.88 + 0.10 * (1.0 - dist_norm)
        rgb = np.clip(base[None, :] * shade[:, None], 0.0, 1.0)
    
    else:
        shade = 0.82 + 0.14 * (1.0 - 0.5 * dist_norm + 0.5 * height_norm)
        rgb = np.clip(base[None, :] * shade[:, None], 0.0, 1.0)
    
    alpha = np.ones((len(rgb), 1), dtype=np.float32)
    if material_name == "玻璃":
        transparency = 0.3 * (1.0 - roughness)
        alpha *= (1.0 - transparency)
    
    return np.hstack([rgb, alpha]) * 255.0


def apply_material(mesh, material_name):
    mesh = mesh.copy()
    mesh.visual.vertex_colors = _material_tint(mesh, material_name).astype(np.uint8)
    return mesh


def apply_material_to_instance(instance: SceneInstance, material_name: str) -> SceneInstance:
    new_instance = SceneInstance(
        instance_id=instance.instance_id,
        label=instance.label,
        mesh=apply_material(instance.mesh, material_name),
        material_name=material_name,
        visible=instance.visible,
    )
    return new_instance


def export_mesh(mesh, export_path: str):
    mesh.export(export_path)
    return export_path


def export_scene_instances(instances: List[SceneInstance], export_path: str):
    meshes = [inst.mesh for inst in instances if inst.visible]
    if not meshes:
        meshes = [trimesh.creation.icosphere(radius=0.5)]
    scene = trimesh.util.concatenate(meshes)
    scene.export(export_path)
    return export_path


def primitive_scene_mesh():
    box = trimesh.creation.box(extents=(1.0, 0.7, 0.5))
    sphere = trimesh.creation.icosphere(radius=0.35, subdivisions=2)
    sphere.apply_translation((0.8, 0.1, 0.2))
    cylinder = trimesh.creation.cylinder(radius=0.18, height=0.9, sections=32)
    cylinder.apply_translation((-0.8, 0.0, 0.15))
    scene = trimesh.util.concatenate([box, sphere, cylinder])
    return _smooth_mesh_geometry(scene)


def default_lights() -> List[LightItem]:
    return [
        LightItem(light_id=0, light_type="环境光", intensity=0.6, color="#ffffff", position=(0.0, 0.0, 0.0)),
        LightItem(light_id=1, light_type="方向光", intensity=1.0, color="#fff6e8", position=(20.0, 20.0, 20.0)),
    ]


def compose_scene_mesh(scene_state: SceneState) -> Optional[trimesh.Trimesh]:
    if scene_state is None:
        return None
    
    if scene_state.instances and len(scene_state.instances) > 0:
        meshes = [inst.mesh for inst in scene_state.instances if inst.visible]
        if meshes and len(meshes) > 0:
            try:
                return _smooth_mesh_geometry(trimesh.util.concatenate(meshes))
            except Exception as e:
                return scene_state.mesh

    return scene_state.mesh


# ---------------------------------------------------------------------------
# End-to-End 重建 (DUSt3R / COLMAP + Depth-Anything-V2 + 3DGS)
# ---------------------------------------------------------------------------
def reconstruct_e2e(
    frames: List[np.ndarray],
    progress_callback=None,
    backend: str = "auto",
    use_tsdf: bool = True,
    use_sam: bool = False,
) -> ReconstructionResult:
    """端到端三维重建：COLMAP SfM + Depth-Anything-V2-Large + TSDF 融合 + SAM 实例分割.

    默认使用 TSDF 体素融合直接出网格（秒级），比 3DGS（分钟级）快 100 倍以上，
    且质量相当。实例分割默认使用 SAM 替代 DBSCAN。

    Parameters
    ----------
    frames : 输入 RGB 帧列表
    progress_callback : callable(phase, current, total, loss) 或 None
    backend : "auto", "pycolmap", 或 "dust3r"
    use_tsdf : 是否用 TSDF 融合出网格（推荐），关闭则用 Poisson
    use_sam : 是否用 SAM 做实例分割（推荐），关闭则用 DBSCAN
    """
    from .e2e_reconstructor import EndToEndReconstructor

    recon = EndToEndReconstructor(backend=backend)

    try:
        points, colors, poses, depth_maps, intrinsics, valid_pose_mask = recon.reconstruct(
            frames, progress_callback=progress_callback
        )
    except ImportError as e:
        raise ImportError(
            f"端到端重建不可用：{e}\n\n"
            "请安装依赖：\n"
            "  pip install pycolmap\n"
            "如需 DUSt3R 后端，还需从 GitHub 克隆安装 dust3r。"
        )

    if len(points) == 0:
        mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
        return ReconstructionResult(
            mesh=mesh, points=points, colors=colors,
            frame_count=len(frames), quality="basic",
            method="端到端 (失败降级)"
        )

    pts_centroid = points.mean(axis=0)
    pts_radius = float(np.percentile(np.linalg.norm(points - pts_centroid, axis=1), 95))
    scene_radius = max(pts_radius, 1.0)

    mesh = None
    method_name = "端到端 (COLMAP+DAv2)"

    if use_tsdf and depth_maps is not None and len(depth_maps) >= 4:
        if progress_callback:
            progress_callback("tsdf", 0, 1, 0.0)

        try:
            mesh = _tsdf_fuse_mesh(
                frames, depth_maps, poses, scene_radius,
                progress_callback=progress_callback,
                intrinsics=intrinsics,
                valid_pose_mask=valid_pose_mask,
            )
            method_name = "端到端 (COLMAP+DAv2+TSDF)"
        except Exception as e:
            from .nerf_reconstructor import log_print
            log_print(f"[E2E] TSDF fusion failed ({e}), falling back to Poisson")

    if mesh is None:
        mesh = point_cloud_to_mesh(points, colors)
        method_name = "端到端 (COLMAP+DAv2+Poisson)"

    # ---- instance segmentation ----
    instance_meshes = []
    if use_sam and len(points) > 0 and depth_maps is not None and len(depth_maps) > 0:
        from .sam_segmenter import SAM2_AVAILABLE, segment_and_build_instances
        if SAM2_AVAILABLE:
            dw = depth_maps[0].shape[1]
            focal = 0.5 * dw / np.tan(0.5 * np.pi / 3)
            if progress_callback:
                progress_callback("sam", 0, 1, 0.0)
            instance_meshes = segment_and_build_instances(
                frames, depth_maps, poses, points, colors, focal,
                progress_callback=progress_callback,
            )
            method_name += "+SAM2"

    quality = "high" if len(points) > 50000 else "medium"

    return ReconstructionResult(
        mesh=mesh, points=points, colors=colors,
        frame_count=len(frames), quality=quality,
        method=method_name, instance_meshes=instance_meshes,
        diagnostics={
            **(getattr(EndToEndReconstructor, "_last_diagnostics", {}) or {}),
            "valid_pose_mask_count": int(np.sum(valid_pose_mask)) if valid_pose_mask is not None else None,
            "scene_radius": float(scene_radius),
            "mesh_vertices": int(len(np.asarray(mesh.vertices))) if mesh is not None and hasattr(mesh, "vertices") else 0,
            "method": method_name,
        },
    )


def _tsdf_fuse_mesh(frames, depth_maps, poses, scene_radius, progress_callback=None,
                    intrinsics: dict | None = None,
                    valid_pose_mask=None):
    """TSDF 体素融合：将多帧 RGB-D 直接融合成网格。

    比 3DGS 快 100x，比 Poisson 重建质量更高。

    Parameters
    ----------
    intrinsics : dict | None
        COLMAP-optimised camera intrinsics {fx, fy, cx, cy, width, height}.
        If provided, used in preference to a synthetic 60° FOV pinhole — this
        avoids 5%–20% per-frame drift caused by COLMAP's depth maps being
        aligned to a different focal than the one we re-project with.
    valid_pose_mask : Sequence[bool] | None
        Per-frame validity flags from COLMAP registration.  Frames flagged as
        invalid (un-registered) are skipped so they don't smear the volume.
    """
    import open3d as o3d
    from .nerf_reconstructor import log_print

    # Depth maps may be at a different resolution than the original frames
    dh, dw = depth_maps[0].shape[:2]
    h, w = frames[0].shape[:2]
    max_tsdf_dim = 720
    if max(dh, dw) > max_tsdf_dim:
        scale = max_tsdf_dim / max(dh, dw)
        new_dw, new_dh = int(dw * scale), int(dh * scale)
        depth_maps = np.array([
            cv2.resize(d.astype(np.float32), (new_dw, new_dh), interpolation=cv2.INTER_AREA)
            for d in depth_maps
        ])
        dh, dw = new_dh, new_dw
        log_print(f"[TSDF] Downsample depth maps to {dw}x{dh} for fusion")
    need_resize = (dh != h or dw != w)

    # Use COLMAP-optimised intrinsics when available (preferred); otherwise
    # synthesise a 60° FOV pinhole as a last resort. Scale intrinsics from the
    # COLMAP image space into the TSDF (depth-map) image space.
    if intrinsics is not None:
        sx = dw / float(intrinsics.get("width", dw))
        sy = dh / float(intrinsics.get("height", dh))
        fx = float(intrinsics["fx"]) * sx
        fy = float(intrinsics["fy"]) * sy
        cx = float(intrinsics["cx"]) * sx
        cy = float(intrinsics["cy"]) * sy
        log_print(f"[TSDF] Using COLMAP intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    else:
        fx = fy = 0.5 * dw / np.tan(0.5 * np.pi / 3)
        cx = dw / 2.0
        cy = dh / 2.0
        log_print(f"[TSDF] WARN: no COLMAP intrinsics, using 60° FOV pinhole fx={fx:.1f}")

    if valid_pose_mask is None:
        valid_pose_mask = np.ones(len(frames), dtype=bool)
    else:
        valid_pose_mask = np.asarray(valid_pose_mask, dtype=bool)

    from .e2e_reconstructor import estimate_foreground_masks
    foreground_masks = estimate_foreground_masks(frames, depth_maps, max_depth_percentile=85.0)

    masked_depth_values = []
    for i, d in enumerate(depth_maps):
        if i < len(valid_pose_mask) and not valid_pose_mask[i]:
            continue
        valid = (d > 0.001) & np.isfinite(d)
        if i < len(foreground_masks) and foreground_masks[i] is not None:
            valid &= foreground_masks[i]
        if np.any(valid):
            masked_depth_values.append(d[valid])
    if masked_depth_values:
        valid_depth_values = np.concatenate(masked_depth_values)
    else:
        valid_depth_values = depth_maps[(depth_maps > 0.001) & np.isfinite(depth_maps)]
    if len(valid_depth_values) < 100:
        raise RuntimeError("TSDF has too few valid depth pixels")
    depth_trunc = float(np.percentile(valid_depth_values, 99.5) * 1.05)
    depth_trunc = max(depth_trunc, float(np.percentile(valid_depth_values, 95)))

    # Estimate natural point density to set voxel size adaptively
    # Sample valid depth pixels from a few frames, project to 3D, measure NN distance
    sample_pts = []
    for i in range(0, len(depth_maps), max(1, len(depth_maps) // 4)):
        if i < len(valid_pose_mask) and not valid_pose_mask[i]:
            continue
        d = depth_maps[i]
        valid = np.isfinite(d) & (d > 0.001)
        if i < len(foreground_masks) and foreground_masks[i] is not None:
            valid &= foreground_masks[i]
        if valid.sum() < 500:
            continue
        yy, xx = np.where(valid)
        n_sample = min(2000, len(yy))
        idx = np.linspace(0, len(yy) - 1, n_sample, dtype=int)
        yy_s, xx_s = yy[idx], xx[idx]
        z = d[yy_s, xx_s]
        # OpenCV convention: +Y down (consistent with Open3D's TSDF integration below)
        x = (xx_s - cx) * z / fx
        y = (yy_s - cy) * z / fy
        sample_pts.append(np.stack([x, y, z], axis=1))

    if sample_pts:
        all_sample = np.concatenate(sample_pts, axis=0)
        from scipy.spatial import cKDTree
        tree = cKDTree(all_sample)
        dists, _ = tree.query(all_sample, k=2)
        med_nn = float(np.median(dists[:, 1]))
        # Voxel slightly larger than median NN to avoid over-sampling noise
        voxel_length = max(med_nn * 1.5, scene_radius * 0.0015)
    else:
        voxel_length = scene_radius * 0.005

    # sdf_trunc must be large enough to bridge depth noise across views.
    # 6× voxel is a robust default; floor at 1.2% of scene_radius for very fine voxels.
    sdf_trunc = max(voxel_length * 6.0, scene_radius * 0.012)
    # Clamp to reasonable range
    voxel_length = float(np.clip(voxel_length, scene_radius * 0.0015, scene_radius * 0.012))
    sdf_trunc = float(np.clip(sdf_trunc, voxel_length * 4, scene_radius * 0.06))

    log_print(
        f"[TSDF] voxel={voxel_length:.4f}, sdf_trunc={sdf_trunc:.4f}, "
        f"depth_trunc={depth_trunc:.2f}, scene_radius={scene_radius:.2f}, "
        f"valid_frames={int(np.sum(valid_pose_mask[:len(frames)]))}/{len(frames)}"
    )

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    total = len(frames)
    valid_frames = 0
    for i, (frame, depth, pose) in enumerate(zip(frames, depth_maps, poses)):
        if progress_callback:
            progress_callback("tsdf", i + 1, total, 0.0)

        # Skip frames COLMAP could not register — their pose is np.eye(4)
        # which would project all points to the world origin and corrupt the volume.
        if i < len(valid_pose_mask) and not valid_pose_mask[i]:
            continue

        # Resize frame to match depth map resolution if needed
        if need_resize:
            frame_resized = cv2.resize(frame, (dw, dh))
        else:
            frame_resized = frame

        # Filter invalid depths
        depth_finite = np.isfinite(depth) & (depth > 0.001)
        if i < len(foreground_masks) and foreground_masks[i] is not None:
            depth_finite &= foreground_masks[i]
        if depth_finite.sum() < 100:
            continue
        valid_frames += 1
        depth_clean = np.where(depth_finite, depth, 0.0).astype(np.float32)

        color_uint8 = frame_resized.astype(np.uint8) if frame_resized.dtype == np.uint8 else (np.clip(frame_resized, 0, 1) * 255).astype(np.uint8)

        rgb_o3d = o3d.geometry.Image(color_uint8)
        depth_o3d = o3d.geometry.Image(depth_clean)

        intrinsic = o3d.camera.PinholeCameraIntrinsic(dw, dh, fx, fy, cx, cy)
        # world-to-camera → camera-to-world for Open3D
        # Open3D expects world-to-camera extrinsics; COLMAP already returns W2C.
        extrinsic = pose

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, extrinsic)

    log_print(f"[TSDF] Integrated {valid_frames}/{total} frames, extracting mesh...")
    mesh_o3d = volume.extract_triangle_mesh()
    mesh_o3d.compute_vertex_normals()

    # Keep only the largest connected component to remove TSDF debris (floating
    # voxel chunks from depth-noise islands).
    try:
        labels, counts, _ = mesh_o3d.cluster_connected_triangles()
        if len(counts) > 0:
            labels_np = np.asarray(labels)
            counts_np = np.asarray(counts)
            biggest = int(np.argmax(counts_np))
            keep_thresh = max(int(counts_np[biggest] * 0.05), 200)
            keep_clusters = set(np.where(counts_np >= keep_thresh)[0].tolist())
            triangles_to_remove = np.array([lbl not in keep_clusters for lbl in labels_np], dtype=bool)
            removed = int(np.sum(triangles_to_remove))
            if 0 < removed < len(labels_np):
                mesh_o3d.remove_triangles_by_mask(triangles_to_remove)
                mesh_o3d.remove_unreferenced_vertices()
                log_print(
                    f"[TSDF] Cluster cleanup: kept {len(keep_clusters)}/{len(counts_np)} clusters, "
                    f"removed {removed} stray triangles"
                )
    except Exception as e:
        log_print(f"[TSDF] Cluster cleanup skipped: {e}")

    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_degenerate_triangles()

    vertices = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    vertex_colors = np.asarray(mesh_o3d.vertex_colors)

    if len(vertices) < 10:
        raise RuntimeError("TSDF produced empty mesh")

    log_print(f"[TSDF] Mesh: {len(vertices)} vertices, {len(faces)} faces")

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors)
    try:
        mesh = mesh.process(validate=True)
    except Exception:
        pass
    return _smooth_mesh_geometry(mesh, normalize=False)
