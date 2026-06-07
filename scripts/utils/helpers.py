
"""
通用辅助工具函数
"""
import os
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np


def get_file_hash(file_path: str, algorithm: str = 'md5') -> str:
    """计算文件哈希值"""
    hash_obj = hashlib.new(algorithm)
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def ensure_dir(path: str) -> Path:
    """确保目录存在"""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_file_extension(filename: str) -> str:
    """获取文件扩展名（小写）"""
    return Path(filename).suffix.lower()


def validate_video_file(file_path: str) -> Tuple[bool, str]:
    """验证视频文件"""
    path = Path(file_path)
    if not path.exists():
        return False, "文件不存在"
    
    valid_exts = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    ext = get_file_extension(file_path)
    
    if ext not in valid_exts:
        return False, f"不支持的视频格式: {ext}"
    
    return True, "有效"


def validate_model_file(file_path: str) -> Tuple[bool, str]:
    """验证3D模型文件"""
    path = Path(file_path)
    if not path.exists():
        return False, "文件不存在"
    
    valid_exts = ['.obj', '.ply', '.stl', '.glb', '.gltf', '.off']
    ext = get_file_extension(file_path)
    
    if ext not in valid_exts:
        return False, f"不支持的模型格式: {ext}"
    
    return True, "有效"


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """归一化点云到单位球体"""
    if len(points) == 0:
        return points
    
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    
    max_dist = np.max(np.linalg.norm(points_centered, axis=1))
    if max_dist > 0:
        points_normalized = points_centered / max_dist
    else:
        points_normalized = points_centered
    
    return points_normalized
