"""
包含子模块:
- core: 核心3D处理、渲染、材质、光照
- training: 模型训练与推理
- workflow: 完整工作流演示
- nerf_reconstructor: NeRF 三维重建
"""

from .core import (
    MATERIALS,
    LIGHT_TYPES,
    VideoInfo,
    SceneInstance,
    LightItem,
    SceneState,
    RecognitionResult,
    ReconstructionResult,
    extract_frames,
    preprocess_frames,
    build_point_cloud_from_frames,
    point_cloud_to_mesh,
    reconstruct_from_video,
    reconstruct_from_video_nerf,
    reconstruct_from_video_pretrained,
    reconstruct_video_tsdf,
    reconstruct_e2e,
    load_mesh,
    mesh_to_vertices_faces,
    segment_instances,
    apply_material,
    apply_material_to_instance,
    export_mesh,
    export_scene_instances,
    primitive_scene_mesh,
    default_lights,
    compose_scene_mesh
)

from .training import (
    CLASSES,
    MODELNET10_URL,
    ModelNet10Dataset,
    PointNetImproved,
    TrainResult,
    download_modelnet10,
    train_modelnet10,
    load_trained_model,
    recognize_mesh,
    recognize_instances
)

from .workflow import (
    WorkflowResult,
    complete_workflow,
    batch_workflow
)

from .nerf_reconstructor import (
    NeRFReconstructor,
    SimpleNeRFReconstructor,
    reconstruct_with_nerf,
    reconstruct_with_pretrained,
    MiDaSDepthEstimator
)

__all__ = [
    # core
    'MATERIALS',
    'LIGHT_TYPES',
    'VideoInfo',
    'SceneInstance',
    'LightItem',
    'SceneState',
    'RecognitionResult',
    'ReconstructionResult',
    'extract_frames',
    'preprocess_frames',
    'build_point_cloud_from_frames',
    'point_cloud_to_mesh',
    'reconstruct_from_video',
    'reconstruct_from_video_nerf',
    'reconstruct_from_video_pretrained',
    'reconstruct_video_tsdf',
    'reconstruct_e2e',
    'load_mesh',
    'mesh_to_vertices_faces',
    'segment_instances',
    'apply_material',
    'apply_material_to_instance',
    'export_mesh',
    'export_scene_instances',
    'primitive_scene_mesh',
    'default_lights',
    'compose_scene_mesh',
    # training
    'CLASSES',
    'MODELNET10_URL',
    'ModelNet10Dataset',
    'PointNetImproved',
    'TrainResult',
    'download_modelnet10',
    'train_modelnet10',
    'load_trained_model',
    'recognize_mesh',
    'recognize_instances',
    # workflow
    'WorkflowResult',
    'complete_workflow',
    'batch_workflow',
    # nerf
    'NeRFReconstructor',
    'SimpleNeRFReconstructor',
    'reconstruct_with_nerf',
    'reconstruct_with_pretrained',
    'MiDaSDepthEstimator',
    # e2e
    'EndToEndReconstructor',
    'Simple3DGS',
    # sam segmentation
    'SAMSegmenter',
    'segment_and_build_instances',
    'build_instance_meshes_from_sam',
]
from .e2e_reconstructor import EndToEndReconstructor
from .gsplat_renderer import Simple3DGS
from .sam_segmenter import SAMSegmenter, segment_and_build_instances, build_instance_meshes_from_sam