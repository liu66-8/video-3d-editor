"""
完整工作流模块
实现端到端三维处理流程
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any
import tempfile
import os

import trimesh
import numpy as np

from .core import (
    VideoInfo,
    SceneState,
    SceneInstance,
    LightItem,
    extract_frames,
    preprocess_frames,
    build_point_cloud_from_frames,
    point_cloud_to_mesh,
    load_mesh,
    export_mesh,
    segment_instances,
    apply_material,
    apply_material_to_instance,
    compose_scene_mesh,
    default_lights,
    MATERIALS
)

from .training import recognize_mesh, recognize_instances


@dataclass
class WorkflowResult:
    success: bool
    message: str
    scene_state: Optional[SceneState] = None
    recognition_result: Optional[Dict[str, float]] = None
    exported_files: List[str] = None
    steps_completed: List[str] = None
    
    def __post_init__(self):
        if self.exported_files is None:
            self.exported_files = []
        if self.steps_completed is None:
            self.steps_completed = []


def complete_workflow(
    video_path: Optional[str] = None,
    model_path: Optional[str] = None,
    output_dir: str = "outputs/exports",
    random_seed: int = 42
) -> WorkflowResult:
    """
    执行完整的端到端工作流
    
    Args:
        video_path: 输入视频路径
        model_path: 输入3D模型路径
        output_dir: 输出目录
        random_seed: 随机种子
    
    Returns:
        WorkflowResult包含执行结果
    """
    np.random.seed(random_seed)
    result = WorkflowResult(success=False, message="")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        if model_path and Path(model_path).exists():
            result.steps_completed.append("加载外部3D模型")
            mesh = load_mesh(model_path)
            result.message += "已加载外部模型；"
        elif video_path and Path(video_path).exists():
            result.steps_completed.append("视频导入")
            frames, info = extract_frames(video_path, max_frames=24)
            result.steps_completed.append("视频预处理")
            processed = preprocess_frames(frames)
            result.steps_completed.append("点云生成")
            points, colors = build_point_cloud_from_frames(processed)
            result.steps_completed.append("3D网格重建")
            mesh = point_cloud_to_mesh(points, colors)
            result.message += "已从视频重建3D模型；"
        else:
            raise ValueError("必须提供视频路径或模型路径")
        
        initial_path = output_path / "initial_model.glb"
        export_mesh(mesh, str(initial_path))
        result.exported_files.append(str(initial_path))
        
        result.steps_completed.append("实例识别")
        recognition = recognize_mesh(mesh)
        result.recognition_result = recognition
        top_class = max(recognition.items(), key=lambda x: x[1])[0]
        result.message += f"识别结果: {top_class}；"
        
        result.steps_completed.append("实例分割")
        instances = segment_instances(mesh)

        result.steps_completed.append("每个实例的识别")
        instance_recogs = recognize_instances(instances)
        for i, inst in enumerate(instances):
            if i < len(instance_recogs):
                recog = instance_recogs[i]
                top_class = max(recog.items(), key=lambda x: x[1])[0] if recog else "未知"
                top_prob = recog.get(top_class, 0.0)
                inst.label = f"{top_class}({top_prob:.0%})"
        
        result.steps_completed.append("材质替换")
        material_names = list(MATERIALS.keys())
        for i, instance in enumerate(instances):
            mat_idx = i % len(material_names)
            instances[i] = apply_material_to_instance(instance, material_names[mat_idx])
        
        result.steps_completed.append("光照设置")
        lights = default_lights()
        
        scene_state = SceneState(
            mesh=mesh,
            instances=instances,
            lights=lights,
            metadata={"workflow": "complete"}
        )
        
        result.steps_completed.append("结果导出")
        final_mesh = compose_scene_mesh(scene_state)
        
        final_path = output_path / "final_scene.glb"
        export_mesh(final_mesh, str(final_path))
        result.exported_files.append(str(final_path))
        
        obj_path = output_path / "final_scene.obj"
        export_mesh(final_mesh, str(obj_path))
        result.exported_files.append(str(obj_path))
        
        result.scene_state = scene_state
        result.success = True
        result.message += "完整工作流执行完成！"
        
        return result
        
    except Exception as e:
        result.success = False
        result.message += f"执行失败: {str(e)}"
        return result


def batch_workflow(
    video_dir: str,
    output_dir: str,
    export_formats: List[str] = None
) -> List[WorkflowResult]:
    """
    批量执行工作流
    
    Args:
        video_dir: 视频目录
        output_dir: 输出目录
        export_formats: 导出格式列表
    
    Returns:
        执行结果列表
    """
    if export_formats is None:
        export_formats = ['.glb', '.obj']
    
    video_path = Path(video_dir)
    results = []
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = [f for f in video_path.iterdir() 
                  if f.suffix.lower() in video_extensions]
    
    for video_file in video_files:
        result = complete_workflow(
            video_path=str(video_file),
            output_dir=str(Path(output_dir) / video_file.stem)
        )
        results.append(result)
    
    return results