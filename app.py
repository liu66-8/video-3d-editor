from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import warnings
warnings.filterwarnings("ignore")
from modules.core import (
    MATERIALS,
    SceneState,
    LightItem,
    VideoInfo,
    apply_material,
    apply_material_to_instance,
    compose_scene_mesh,
    default_lights,
    export_mesh,
    export_scene_instances,
    extract_frames,
    load_mesh,
    mesh_to_vertices_faces,
    reconstruct_from_video,
    reconstruct_from_video_nerf,
    reconstruct_from_video_pretrained,
    reconstruct_video_tsdf,
    reconstruct_e2e,
    primitive_scene_mesh,
    segment_instances,
)
from modules.training import CLASSES, MODELNET10_URL, download_modelnet10, recognize_mesh, recognize_instances, train_modelnet10
from modules.workflow import complete_workflow

APP_TITLE = "三维可视化与智能编辑系统"
WORK_DIR = Path("outputs")
WORK_DIR.mkdir(exist_ok=True)


def _frame_sharpness_score(frame: np.ndarray) -> float:
    if frame.dtype != np.uint8:
        img = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
    else:
        img = frame
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_overlap_score(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    if frame_a.dtype != np.uint8:
        a = (frame_a * 255).astype(np.uint8) if frame_a.max() <= 1.0 else frame_a.astype(np.uint8)
    else:
        a = frame_a
    if frame_b.dtype != np.uint8:
        b = (frame_b * 255).astype(np.uint8) if frame_b.max() <= 1.0 else frame_b.astype(np.uint8)
    else:
        b = frame_b

    gray_a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a
    gray_b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY) if b.ndim == 3 else b

    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(gray_a, None)
    kp2, des2 = orb.detectAndCompute(gray_b, None)

    if des1 is None or des2 is None or len(kp1) < 20 or len(kp2) < 20:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = bf.knnMatch(des1, des2, k=2)
    good = 0
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good += 1

    norm = max(1, min(len(kp1), len(kp2)))
    return float(good / norm)


def _quality_filter_frames(sampled_frames: list[np.ndarray], sampled_indices: list[int], target_frames: int):
    """Minimal quality filter: only remove truly bad frames (motion blur, extreme
    over/under-exposure).  No overlap-based dedup — COLMAP *needs* overlapping views
    for triangulation; removing them destroys the reconstruction.

    If we still have more than 2× target, uniform-sub-sample to keep runtime reasonable.
    """
    if len(sampled_frames) <= 2:
        return sampled_frames, sampled_indices

    # ---- 1. remove only truly blurred frames (bottom 10% sharpness) ----
    sharpness = np.array([_frame_sharpness_score(f) for f in sampled_frames], dtype=np.float32)
    sharp_threshold = float(np.percentile(sharpness, 10))

    keep_frames = []
    keep_indices = []
    for f, idx, s in zip(sampled_frames, sampled_indices, sharpness):
        if s >= sharp_threshold:
            keep_frames.append(f)
            keep_indices.append(idx)

    # Safety: if we'd lose more than half, fall back to top-N by sharpness
    if len(keep_frames) < max(4, int(0.5 * target_frames)):
        order = np.argsort(-sharpness)
        need = max(4, min(target_frames, len(sampled_frames)))
        sel = sorted(order[:need].tolist())
        keep_frames = [sampled_frames[i] for i in sel]
        keep_indices = [sampled_indices[i] for i in sel]

    # ---- 2. cap to 2× target with uniform spacing (not dedup!) ----
    if len(keep_frames) > target_frames * 2:
        pick = np.linspace(0, len(keep_frames) - 1, target_frames * 2, dtype=int)
        keep_frames = [keep_frames[i] for i in pick]
        keep_indices = [keep_indices[i] for i in pick]

    return keep_frames, keep_indices


st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    page_icon="🎯"
)

st.markdown("""
<style>
/* ===== 1. 全局重置 ===== */
html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a1a;
    color: #e8e8f0;
}
.stApp > header {
    background: transparent !important;
}
.block-container {
    max-width: 1400px;
    padding: 1.2rem 2rem !important;
}
p, li, span, div:not([class*="st"]) {
    color: #c8c8d8;
}
h1, h2, h3, h4, h5, h6 {
    color: #f0f0ff !important;
    letter-spacing: 0.02em;
}
a {
    color: #818cf8 !important;
}

/* ===== 2. 侧边栏 ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #12122a 0%, #1a1a3a 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.15);
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #d0d0e8 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: #ffffff !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25) !important;
    min-height: 44px !important;
    transition: all 0.25s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
}
[data-testid="stSidebar"] .stRadio label {
    color: #d0d0e8 !important;
    font-size: 14px !important;
    padding: 6px 10px !important;
    border-radius: 8px !important;
    transition: background 0.2s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(99, 102, 241, 0.1);
}
[data-testid="stSidebar"] .stRadio [data-testid="stWidgetLabel"] {
    color: #a5b4fc !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

/* ===== 3. 侧边栏卡片 ===== */
.sidebar-card {
    background: rgba(30, 30, 60, 0.6) !important;
    backdrop-filter: blur(10px);
    border-radius: 16px !important;
    padding: 16px 18px !important;
    margin-bottom: 14px !important;
    border: 1px solid rgba(99, 102, 241, 0.12);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}
.sidebar-card h4 {
    margin-bottom: 12px !important;
    font-size: 15px !important;
    letter-spacing: 0.03em;
}
.status-item {
    background: rgba(40, 40, 80, 0.5) !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    margin-bottom: 8px !important;
    border-left: 3px solid #6366f1 !important;
    transition: all 0.2s ease;
}
.status-item:hover {
    background: rgba(60, 60, 120, 0.5) !important;
    border-left-color: #818cf8 !important;
}

/* ===== 4. 主区域通用卡片 ===== */
.main-card {
    background: rgba(20, 20, 45, 0.7);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(99, 102, 241, 0.10);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 20px;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.15);
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.main-card:hover {
    border-color: rgba(99, 102, 241, 0.25);
    box-shadow: 0 6px 32px rgba(0, 0, 0, 0.2);
}
.main-card h3, .main-card h4 {
    margin-bottom: 10px !important;
}
.card-icon {
    font-size: 20px;
    margin-right: 8px;
    vertical-align: middle;
}

/* ===== 5. 按钮美化 ===== */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    border: none !important;
    transition: all 0.25s ease !important;
    letter-spacing: 0.02em;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
}
.stButton > button:active {
    transform: translateY(0px);
}
div[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: #fff !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3) !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover {
    box-shadow: 0 6px 24px rgba(99, 102, 241, 0.5) !important;
}
div[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(99, 102, 241, 0.12) !important;
    color: #a5b4fc !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
}
div[data-testid="stButton"] button[kind="secondary"]:hover {
    background: rgba(99, 102, 241, 0.2) !important;
    border-color: rgba(99, 102, 241, 0.4) !important;
}

/* ===== 6. 文件上传 ===== */
[data-testid="stFileUploader"] {
    background: rgba(20, 20, 45, 0.5);
    border-radius: 16px;
    padding: 4px;
}
[data-testid="stFileUploader"] section {
    border: 2px dashed rgba(99, 102, 241, 0.3) !important;
    border-radius: 14px !important;
    padding: 1.8rem 1rem !important;
    text-align: center !important;
    transition: all 0.3s ease !important;
    background: rgba(99, 102, 241, 0.03) !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(99, 102, 241, 0.6) !important;
    background: rgba(99, 102, 241, 0.06) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderSizeLimit"] {
    display: none !important;
}
.upload-label {
    font-size: 14px;
    font-weight: 600;
    color: #c8c8e8;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.upload-hint {
    font-size: 12px;
    color: #7a7a9a;
    margin-top: -6px;
    margin-bottom: 4px;
}

/* ===== 7. 滑块 ===== */
.stSlider > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    height: 6px !important;
    border-radius: 3px !important;
}
.stSlider > div > div > div > div {
    background: #ffffff !important;
    width: 18px !important;
    height: 18px !important;
    border: 2px solid #6366f1 !important;
    box-shadow: 0 0 10px rgba(99, 102, 241, 0.4);
}
.stSlider label, .stSelectbox label, .stCheckbox label {
    color: #a5b4fc !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}

/* ===== 8. 选择框 ===== */
.stSelectbox > div > div {
    border-radius: 10px !important;
    background: rgba(30, 30, 60, 0.6) !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    color: #e0e0f0 !important;
}
.stSelectbox > div > div:hover {
    border-color: rgba(99, 102, 241, 0.35) !important;
}
.stSelectbox [data-baseweb="select"] span {
    color: #e0e0f0 !important;
}

/* ===== 9. 指标卡片 ===== */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30, 30, 70, 0.6), rgba(40, 40, 90, 0.4)) !important;
    border-radius: 14px !important;
    padding: 1rem 1.2rem !important;
    border: 1px solid rgba(99, 102, 241, 0.10);
    transition: all 0.25s ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(99, 102, 241, 0.25);
    transform: translateY(-1px);
}
[data-testid="stMetric"] label {
    color: #a5b4fc !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    font-size: 12px !important;
}

/* ===== 10. 进度条 ===== */
.stProgress > div > div {
    border-radius: 8px !important;
    background: rgba(40, 40, 80, 0.4) !important;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #06b6d4) !important;
    border-radius: 8px !important;
    transition: width 0.3s ease;
}

/* ===== 11. checkbox toggle ===== */
.stCheckbox {
    gap: 8px !important;
}
.stCheckbox [data-testid="stWidgetLabel"] {
    color: #c0c0d8 !important;
}

/* ===== 12. 分割线 ===== */
hr {
    border-color: rgba(99, 102, 241, 0.10) !important;
    margin: 1.2rem 0 !important;
}

/* ===== 13. 折叠面板 ===== */
.streamlit-expanderHeader {
    background: rgba(30, 30, 70, 0.4) !important;
    border-radius: 12px !important;
    color: #c8c8e8 !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
    border: 1px solid rgba(99, 102, 241, 0.08) !important;
    transition: all 0.2s ease;
}
.streamlit-expanderHeader:hover {
    background: rgba(40, 40, 90, 0.5) !important;
    border-color: rgba(99, 102, 241, 0.2) !important;
}
.streamlit-expanderContent {
    border: 1px solid rgba(99, 102, 241, 0.08) !important;
    border-top: none !important;
    border-radius: 0 0 12px 12px !important;
    padding: 12px 16px !important;
    background: rgba(20, 20, 50, 0.3) !important;
}

/* ===== 14. info/success/error 消息 ===== */
.stAlert {
    border-radius: 12px !important;
    border: none !important;
    padding: 0.8rem 1rem !important;
}
.st-emotion-cache-1y4p8pa {
    background: rgba(99, 102, 241, 0.1) !important;
    color: #a5b4fc !important;
}
.st-emotion-cache-10trblm {
    background: rgba(34, 197, 94, 0.1) !important;
    color: #86efac !important;
}
.st-emotion-cache-1wmy9hl {
    background: rgba(239, 68, 68, 0.1) !important;
    color: #fca5a5 !important;
}

/* ===== 15. loading spinner ===== */
.stSpinner {
    text-align: center;
    padding: 2rem 0;
}
.stSpinner > div {
    border-color: #6366f1 !important;
    border-right-color: transparent !important;
}

/* ===== 16. 隐藏连接弹窗 ===== */
[data-testid="stConnectionStatus"] {
    display: none !important;
}

/* ===== 17. 标签页小优化 ===== */
div[data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(20, 20, 50, 0.3);
    border-radius: 12px;
    padding: 4px;
}
div[data-baseweb="tab"] {
    border-radius: 10px !important;
    color: #a0a0c0 !important;
    font-weight: 500 !important;
    transition: all 0.2s ease;
}
div[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(99, 102, 241, 0.2) !important;
    color: #a5b4fc !important;
}

/* ===== 18. plotly 图表容器 ===== */
.js-plotly-plot {
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
}

/* ===== 19. 底部使用说明卡片 ===== */
.help-card {
    background: rgba(20, 20, 50, 0.5);
    border: 1px solid rgba(99, 102, 241, 0.08);
    border-radius: 14px;
    padding: 16px 20px;
    height: 100%;
    transition: all 0.25s ease;
}
.help-card:hover {
    border-color: rgba(99, 102, 241, 0.2);
    background: rgba(30, 30, 70, 0.5);
    transform: translateY(-2px);
}
.help-card p {
    margin-bottom: 4px;
    font-size: 14px;
    color: #b0b0c8;
}
.help-card strong {
    color: #c8c8e8;
    font-size: 15px;
}

/* ===== 20. 训练状态文字 ===== */
.train-status {
    background: rgba(20, 20, 50, 0.5);
    border-radius: 12px;
    padding: 12px 16px;
    border: 1px solid rgba(99, 102, 241, 0.1);
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
    color: #a5b4fc;
}
</style>
""", unsafe_allow_html=True)

if "scene" not in st.session_state:
    st.session_state.scene = SceneState(mesh=None, instances=[], lights=default_lights())
if "generated_mesh" not in st.session_state:
    st.session_state.generated_mesh = None
if "current_mesh" not in st.session_state:
    st.session_state.current_mesh = None
if "reconstruction_points" not in st.session_state:
    st.session_state.reconstruction_points = None
if "reconstruction_colors" not in st.session_state:
    st.session_state.reconstruction_colors = None
if "recognition" not in st.session_state:
    st.session_state.recognition = {}
if "instance_recognition" not in st.session_state:
    st.session_state.instance_recognition = {}
if "info" not in st.session_state:
    st.session_state.info = None
if "selected_instance_id" not in st.session_state:
    st.session_state.selected_instance_id = None
if "material_name" not in st.session_state:
    st.session_state.material_name = list(MATERIALS.keys())[0]
if "preview_mode" not in st.session_state:
    st.session_state.preview_mode = "真实光照"


def mesh_to_plotly(mesh, lights=None, ambient=0.65, intensity=1.4,
                   points=None, colors=None, prefer_points=False):
    if prefer_points and points is not None and len(points) > 0:
        pts = np.asarray(points)
        cols = np.asarray(colors) if colors is not None and len(colors) == len(pts) else None
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if cols is not None:
            cols = cols[finite]
        max_points = 60000
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
            pts = pts[idx]
            if cols is not None:
                cols = cols[idx]
        if cols is not None and len(cols) == len(pts):
            if cols.max() <= 1.5:
                cols = np.clip(cols, 0.0, 1.0)
            else:
                cols = np.clip(cols, 0, 255) / 255.0
            cols = np.clip(cols * 1.15 + 0.18, 0.0, 1.0)
            cols = (cols * 255).astype(np.uint8)
            marker_color = [f"rgb({r},{g},{b})" for r, g, b in cols[:, :3]]
        else:
            marker_color = "#dbeafe"
        fig = go.Figure(data=[go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=1.8, color=marker_color, opacity=0.92),
            name="重建点云",
        )])
        fig.update_layout(
            template="plotly_dark",
            scene=dict(
                aspectmode="data",
                xaxis=dict(visible=False, backgroundcolor="#0f172a"),
                yaxis=dict(visible=False, backgroundcolor="#0f172a"),
                zaxis=dict(visible=False, backgroundcolor="#0f172a"),
                bgcolor="#0f172a",
                camera=dict(eye=dict(x=1.7, y=1.5, z=1.3)),
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            height=500,
        )
        return fig

    vertices, faces = mesh_to_vertices_faces(mesh)
    if len(vertices) == 0 or len(faces) == 0:
        return go.Figure()
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]
    vc = None
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(vertices):
        rgb = mesh.visual.vertex_colors[:, :3]
        vc = [f"rgb({r},{g},{b})" for r, g, b in rgb]

    final_ambient = ambient
    final_intensity = intensity
    light_pos = dict(x=28 * intensity, y=20 * intensity, z=36 * intensity)
    combined_color_rgb = (1.0, 1.0, 1.0)

    if lights and len(lights) > 0:
        enabled_lights = [l for l in lights if l.light_type != "环境光" and l.enabled]
        ambient_lights = [l for l in lights if l.light_type == "环境光" and l.enabled]

        if ambient_lights:
            total_ambient = sum(l.intensity for l in ambient_lights)
            final_ambient = max(0.05, min(1.0, final_ambient + total_ambient * 0.3))

        if enabled_lights:
            main_light = enabled_lights[0]
            config_intensity = float(main_light.intensity) if float(main_light.intensity) > 1e-6 else 1.0

            combined_pos = np.array([main_light.position[0], main_light.position[1], main_light.position[2]], dtype=np.float64)
            combined_intensity = config_intensity
            total_weight = 1.0

            def _hex_to_rgb(hex_color):
                h = hex_color.lstrip('#')
                if len(h) != 6:
                    return (1.0, 1.0, 1.0)
                return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

            main_rgb = _hex_to_rgb(main_light.color or "#fff6e8")
            color_sum = np.array(main_rgb, dtype=np.float64) * config_intensity
            color_weight = config_intensity

            if len(enabled_lights) > 1:
                for light in enabled_lights[1:]:
                    li = max(float(light.intensity), 0.0)
                    light_pos_arr = np.array([light.position[0], light.position[1], light.position[2]], dtype=np.float64)
                    w = li / max(combined_intensity, 1e-6)
                    combined_pos = combined_pos * 0.7 + light_pos_arr * w * 0.3
                    combined_intensity += li * 0.3
                    total_weight += li
                    lrgb = _hex_to_rgb(light.color or "#fff6e8")
                    color_sum += np.array(lrgb, dtype=np.float64) * li
                    color_weight += li

            combined_color_rgb = tuple(float(v) for v in np.clip(color_sum / max(color_weight, 1e-6), 0.0, 1.0))
            if any(v < 0.01 for v in combined_color_rgb):
                combined_color_rgb = (1.0, 1.0, 1.0)

            light_pos = dict(
                x=float(combined_pos[0] * combined_intensity * intensity),
                y=float(combined_pos[1] * combined_intensity * intensity),
                z=float(combined_pos[2] * combined_intensity * intensity)
            )
            final_intensity = combined_intensity * intensity

    lighting = dict(
        ambient=min(1.0, final_ambient),
        diffuse=min(1.0, 0.65 + final_intensity * 0.25),
        specular=min(1.0, 0.45 + final_intensity * 0.4),
        roughness=max(0.08, 0.35 - final_intensity * 0.08),
        fresnel=0.3,
    )
    if vc is None or len(vc) == 0:
        display_color = f"rgb({int(combined_color_rgb[0] * 226)},{int(combined_color_rgb[1] * 232)},{int(combined_color_rgb[2] * 240)})"
    else:
        display_color = "#e2e8f0"

    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                vertexcolor=vc,
                color=display_color,
                opacity=1.0,
                lighting=lighting,
                lightposition=light_pos,
            )
        ]
    )

    if lights and len(lights) > 0:
        light_markers = []
        for light in lights:
            if light.light_type == "环境光" or not light.enabled:
                continue
            light_name = light.light_type
            light_color = light.color if light.color else "#ffffff"
            light_markers.append(go.Scatter3d(
                x=[light.position[0]], y=[light.position[1]], z=[light.position[2]],
                mode='markers+text',
                marker=dict(size=8, color=light_color, symbol='circle', opacity=0.9,
                           line=dict(color='white', width=1)),
                text=[f"💡{light_name}"],
                textposition="top center",
                textfont=dict(size=10, color=light_color),
                name=f"光源{light.light_id}"
            ))
        if light_markers:
            for marker in light_markers:
                fig.add_trace(marker)
    fig.update_layout(
        template="plotly_dark",
        scene=dict(
            aspectmode="data",
            xaxis=dict(visible=False, backgroundcolor="#0f172a"),
            yaxis=dict(visible=False, backgroundcolor="#0f172a"),
            zaxis=dict(visible=False, backgroundcolor="#0f172a"),
            bgcolor="#0f172a",
            camera=dict(eye=dict(x=1.7, y=1.5, z=1.3)),
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        height=500,
    )
    return fig


def refresh_scene_mesh():
    st.session_state.current_mesh = compose_scene_mesh(st.session_state.scene)


# ===== 侧边栏 =====
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:8px 0 4px;">
        <div style="font-size:32px;margin-bottom:4px;">🎯</div>
        <div style="font-size:16px;font-weight:700;color:#f0f0ff;letter-spacing:0.04em;">三维可视化系统</div>
        <div style="font-size:11px;color:#7a7a9a;margin-top:2px;">Video-Driven 3D Editing</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.markdown("##### 🎮 工作模式")
    mode = st.radio(
        "选择工作模式",
        ["三维编辑", "模型训练"],
        horizontal=False,
        index=0,
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.markdown("##### 📊 系统状态")
    model_status = "✅ 已加载" if st.session_state.current_mesh is not None else "❌ 未加载"
    instance_recog_count = len(st.session_state.instance_recognition)
    st.markdown(f"""
        <div class="status-item">
            <div style="color:#93a3cf;font-size:12px;">模型状态</div>
            <div style="color:#ffffff;font-size:15px;font-weight:700;">{model_status}</div>
        </div>
        <div class="status-item">
            <div style="color:#93a3cf;font-size:12px;">实例数量</div>
            <div style="color:#ffffff;font-size:15px;font-weight:700;">🧩 {len(st.session_state.scene.instances)}</div>
        </div>
        <div class="status-item">
            <div style="color:#93a3cf;font-size:12px;">整体识别</div>
            <div style="color:#ffffff;font-size:15px;font-weight:700;">📌 {len(st.session_state.recognition)} 类</div>
        </div>
        <div class="status-item">
            <div style="color:#93a3cf;font-size:12px;">实例识别</div>
            <div style="color:#ffffff;font-size:15px;font-weight:700;">🏷️ {instance_recog_count} 个</div>
        </div>
        <div class="status-item">
            <div style="color:#93a3cf;font-size:12px;">光源数量</div>
            <div style="color:#ffffff;font-size:15px;font-weight:700;">💡 {len(st.session_state.scene.lights)}</div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🎲 加载默认场景", use_container_width=True):
            st.session_state.scene.mesh = primitive_scene_mesh()
            st.session_state.scene.instances = []
            st.session_state.scene.lights = default_lights()
            st.session_state.scene.metadata = {}
            st.session_state.reconstruction_points = None
            st.session_state.reconstruction_colors = None
            refresh_scene_mesh()
            st.session_state.recognition = {}
            st.session_state.info = None
            st.success("✨ 已加载默认三维场景")

    with col_btn2:
        if st.button("🔄 重置系统", use_container_width=True):
            st.session_state.scene = SceneState(mesh=None, instances=[], lights=default_lights())
            st.session_state.generated_mesh = None
            st.session_state.current_mesh = None
            st.session_state.reconstruction_points = None
            st.session_state.reconstruction_colors = None
            st.session_state.recognition = {}
            st.session_state.instance_recognition = {}
            st.session_state.info = None
            st.session_state.selected_instance_id = None
            st.session_state.material_name = list(MATERIALS.keys())[0]
            st.success("🔁 系统已重置")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.markdown("##### ⚡ 端到端工作流")
    st.markdown("""
    <div style="font-size:12px;color:#9ca3af;margin-bottom:8px;">
    对当前模型执行完整处理流程：<br>实例识别 → 分割 → 材质分配 → 光照
    </div>
    """, unsafe_allow_html=True)
    if st.button("🚀 一键执行工作流", use_container_width=True, type="primary", 
                 disabled=(st.session_state.current_mesh is None)):
        try:
            current_mesh = st.session_state.current_mesh
            with st.spinner("🔍 识别中..."):
                st.session_state.recognition = recognize_mesh(current_mesh)
            with st.spinner("✂️ 分割中..."):
                st.session_state.scene.instances = segment_instances(current_mesh)
            with st.spinner("🏷️ 识别实例..."):
                instance_recogs = recognize_instances(st.session_state.scene.instances)
                st.session_state.instance_recognition = {}
                material_names = list(MATERIALS.keys())
                for i, inst in enumerate(st.session_state.scene.instances):
                    if i < len(instance_recogs):
                        recog = instance_recogs[i]
                        top_class = max(recog.items(), key=lambda x: x[1])[0] if recog else "未知"
                        top_prob = recog.get(top_class, 0.0)
                        st.session_state.scene.instances[i].label = f"{top_class}({top_prob:.0%})"
                        st.session_state.instance_recognition[inst.instance_id] = recog
                    mat_idx = i % len(material_names)
                    st.session_state.scene.instances[i] = apply_material_to_instance(
                        st.session_state.scene.instances[i], material_names[mat_idx]
                    )
            st.session_state.scene.lights = default_lights()
            refresh_scene_mesh()
            st.success(f"✅ 工作流完成！共 {len(st.session_state.scene.instances)} 个实例")
        except Exception as e:
            st.error(f"❌ 工作流错误: {str(e)}")
    st.markdown('</div>', unsafe_allow_html=True)

# ===== 顶部标题区域 =====
st.markdown("""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:6px;">
    <div style="font-size:34px;">🎥</div>
    <div>
        <div style="font-size:24px;font-weight:700;color:#f0f0ff;letter-spacing:0.02em;">视频驱动三维可视化与智能编辑系统</div>
        <div style="font-size:13px;color:#7a7a9a;margin-top:2px;">支持视频/模型导入 · 三维重建 · 实例分割 · 材质编辑 · 光照调节</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="height:2px;background:linear-gradient(90deg,transparent,rgba(99,102,241,0.3),rgba(139,92,246,0.3),transparent);margin:10px 0 20px;border-radius:1px;"></div>
""", unsafe_allow_html=True)

# ===== 文件上传区 =====
st.markdown('<div class="main-card">', unsafe_allow_html=True)
upload_cols = st.columns([1, 1], gap="large")
with upload_cols[0]:
    st.markdown('<div class="upload-label"><span>📹</span> 导入视频文件</div>', unsafe_allow_html=True)
    video_file = st.file_uploader(
        "视频文件上传",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        label_visibility="collapsed"
    )
    st.markdown('<div class="upload-hint">支持 MP4 · AVI · MOV · MKV · WebM &nbsp;|&nbsp; 单文件最大 200MB</div>', unsafe_allow_html=True)

with upload_cols[1]:
    st.markdown('<div class="upload-label"><span>🗂️</span> 导入三维模型</div>', unsafe_allow_html=True)
    mesh_file = st.file_uploader(
        "三维模型上传",
        type=["off", "obj", "ply", "stl", "glb", "gltf"],
        label_visibility="collapsed"
    )
    st.markdown('<div class="upload-hint">支持 OFF · OBJ · PLY · STL · GLB · GLTF &nbsp;|&nbsp; 单文件最大 200MB</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ===== 训练模式 =====
if mode == "模型训练":
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
        <div style="font-size:24px;">🧠</div>
        <div style="font-size:20px;font-weight:700;color:#f0f0ff;">模型训练 · ModelNet10 点云分类</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📚 数据集信息", expanded=False):
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">
            <div style="background:rgba(30,30,70,0.4);border-radius:10px;padding:12px;border:1px solid rgba(99,102,241,0.08);">
                <div style="color:#93a3cf;font-size:12px;">数据集地址</div>
                <div style="color:#c8c8e8;font-size:13px;word-break:break-all;">{MODELNET10_URL}</div>
            </div>
            <div style="background:rgba(30,30,70,0.4);border-radius:10px;padding:12px;border:1px solid rgba(99,102,241,0.08);">
                <div style="color:#93a3cf;font-size:12px;">数据集大小</div>
                <div style="color:#c8c8e8;font-size:20px;font-weight:700;">~450MB</div>
            </div>
            <div style="background:rgba(30,30,70,0.4);border-radius:10px;padding:12px;border:1px solid rgba(99,102,241,0.08);">
                <div style="color:#93a3cf;font-size:12px;">类别数量</div>
                <div style="color:#c8c8e8;font-size:20px;font-weight:700;">10 类</div>
                <div style="color:#7a7a9a;font-size:11px;margin-top:4px;">bathtub · bed · chair · desk · dresser · monitor · night_stand · sofa · table · toilet</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    train_cols = st.columns([1, 2.2], gap="large")

    with train_cols[0]:
        st.markdown("##### ⬇️ 数据集管理")
        if st.button("📥 下载 ModelNet10 数据集", use_container_width=True, type="primary"):
            with st.spinner("⏳ 正在下载数据集..."):
                try:
                    dataset_path = download_modelnet10()
                    st.success(f"✅ 数据集已准备完成: {dataset_path}")
                except Exception as e:
                    st.error(f"❌ 下载失败: {str(e)}")

    with train_cols[1]:
        st.markdown("##### ⚙️ 训练参数")
        param_cols = st.columns(2)

        with param_cols[0]:
            epochs = st.slider("训练轮数", 5, 100, 30, help="训练的迭代轮数")
            max_per_class = st.slider("每类样本数", 50, 399, 200, help="每种类别使用的最大样本数量")
            batch_size = st.slider("批次大小", 16, 128, 32, help="每次训练的样本批次")

        with param_cols[1]:
            num_points = st.slider("点云采样数", 512, 2048, 1024, step=512, help="每个点云的采样点数")
            lr = st.slider("学习率", 1e-4, 5e-3, 1e-3, format="%.4f", help="优化器学习率")
            dropout_rate = st.slider("Dropout比率", 0.0, 0.5, 0.3, format="%.2f", help="正则化Dropout比例")

        auto_download = st.checkbox("自动下载数据集（如果不存在）", value=False)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    if st.button("🚀 开始训练", use_container_width=True, type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        loss_chart = st.empty()

        loss_history = []
        acc_history = []

        def update_progress(epoch, total_epochs, loss, accuracy, extra_info=None):
            progress = epoch / total_epochs
            progress_bar.progress(progress)

            lr_val = extra_info.get('lr', lr) if extra_info else lr
            best_val = extra_info.get('best_acc', 0) if extra_info else 0
            epoch_time = extra_info.get('epoch_time', 0) if extra_info else 0

            status_text.markdown(f"""
            <div class="train-status">
                Epoch {epoch}/{total_epochs} &nbsp;│&nbsp;
                Loss: <span style="color:#f87171;font-weight:600;">{loss:.4f}</span> &nbsp;│&nbsp;
                Val Acc: <span style="color:#86efac;font-weight:600;">{accuracy:.2%}</span> &nbsp;│&nbsp;
                LR: {lr_val:.6f} &nbsp;│&nbsp;
                Best: <span style="color:#fbbf24;font-weight:600;">{best_val:.2%}</span> &nbsp;│&nbsp;
                ⏱ {epoch_time:.1f}s
            </div>
            """, unsafe_allow_html=True)

            loss_history.append(loss)
            acc_history.append(accuracy)

            if len(loss_history) > 1:
                import plotly.graph_objects as go
                from plotly.subplots import make_subplots

                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                   subplot_titles=("训练损失", "验证准确率"),
                                   vertical_spacing=0.12)

                fig.add_trace(go.Scatter(y=loss_history, name="Loss",
                                        mode="lines+markers",
                                        line=dict(color='#f87171', width=2),
                                        marker=dict(size=4, symbol='circle')),
                              row=1, col=1)
                fig.add_trace(go.Scatter(y=[a*100 for a in acc_history],
                                        name="Val Acc (%)", mode="lines+markers",
                                        line=dict(color='#34d399', width=2),
                                        marker=dict(size=4, symbol='diamond')),
                             row=2, col=1)

                fig.update_layout(
                    height=380,
                    showlegend=True,
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        font=dict(color="#c0c0d8")
                    ),
                    margin=dict(l=40, r=20, t=40, b=20)
                )
                fig.update_yaxes(title_text="Loss", row=1, col=1,
                                gridcolor='rgba(99,102,241,0.08)',
                                color="#93a3cf")
                fig.update_yaxes(title_text="准确率 (%)", row=2, col=1,
                                gridcolor='rgba(99,102,241,0.08)',
                                color="#93a3cf")
                fig.update_xaxes(title_text="训练轮次", row=2, col=1,
                                gridcolor='rgba(99,102,241,0.08)',
                                color="#93a3cf")
                loss_chart.plotly_chart(fig, use_container_width=True)

        result = train_modelnet10(
            epochs=epochs,
            max_per_class=max_per_class,
            batch_size=batch_size,
            num_points=num_points,
            lr=lr,
            weight_decay=1e-4,
            dropout_rate=dropout_rate,
            auto_download=auto_download,
            progress_callback=update_progress
        )

        st.success("🎉 训练完成！")

        with st.expander("📊 训练详情", expanded=True):
            metrics_cols1 = st.columns(4)
            with metrics_cols1[0]:
                st.metric("最终损失", f"{result.final_loss:.4f}",
                         delta=f"-{result.final_loss:.4f}", delta_color="inverse")
            with metrics_cols1[1]:
                st.metric("最终准确率", f"{result.final_acc:.2%}",
                         delta=f"+{result.final_acc:.2%}")
            with metrics_cols1[2]:
                st.metric("最佳准确率", f"{result.best_acc:.2%}",
                         delta=f"+{result.best_acc:.2%}", delta_color="normal")
            with metrics_cols1[3]:
                st.metric("最佳轮次", f"Epoch {result.best_epoch}")

            metrics_cols2 = st.columns(4)
            with metrics_cols2[0]:
                st.metric("训练样本", result.num_samples)
            with metrics_cols2[1]:
                st.metric("训练轮数", result.epochs)
            with metrics_cols2[2]:
                st.metric("点云采样", num_points)
            with metrics_cols2[3]:
                st.metric("批次大小", batch_size)

            st.markdown("---")
            st.markdown(f"""
            <div style="background:rgba(30,30,70,0.4);border-radius:10px;padding:12px 16px;border:1px solid rgba(99,102,241,0.08);">
                <div style="color:#93a3cf;font-size:12px;">模型保存路径</div>
                <div style="color:#c8c8e8;font-size:13px;margin-top:4px;word-break:break-all;">
                    🏆 最佳模型: <code>{result.best_model_path}</code><br>
                    📦 最终模型: <code>{result.checkpoint_path}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if result.test_report:
                st.markdown("##### 📋 测试集评估报告")
                st.text(result.test_report)
    st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

# ===== 视频处理 =====
if video_file is not None:
    try:
        suffix = Path(video_file.name).suffix.lower()
        temp_video = WORK_DIR / f"uploaded{suffix}"
        temp_video.write_bytes(video_file.getbuffer())
        frames, info = extract_frames(str(temp_video), max_frames=72)
        st.session_state.info = info

        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;margin:8px 0 16px;">
            <div style="font-size:20px;">📽️</div>
            <div style="font-size:18px;font-weight:700;color:#f0f0ff;">视频信息</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        info_cols = st.columns(6)
        with info_cols[0]:
            st.metric("帧率 (FPS)", round(info.fps, 2))
        with info_cols[1]:
            st.metric("总帧数", info.frame_count)
        with info_cols[2]:
            st.metric("宽度", f"{info.width}px")
        with info_cols[3]:
            st.metric("高度", f"{info.height}px")
        with info_cols[4]:
            st.metric("时长", f"{round(info.duration, 2)}s")
        with info_cols[5]:
            st.metric("编码格式", info.codec if info.codec else "未知")
        st.markdown('</div>', unsafe_allow_html=True)

        if frames:
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            st.markdown("##### 🖼️ 视频首帧预览")
            st.image(frames[0], caption="视频首帧", use_container_width=True)

            rec_cols = st.columns([1, 1, 1], gap="large")
            with rec_cols[0]:
                min_frames = 4 if len(frames) < 4 else 4
                max_frames = max(min_frames, min(60, len(frames)))
                default_frames = max(min_frames, min(48, len(frames)))
                target_frames = st.slider("重建抽帧数", min_frames, max_frames, default_frames,
                                        help="用于三维重建的视频帧数。越多帧提供越多的视角覆盖，显著提高 COLMAP 的环路闭合与三角化精度。建议 36-60 帧。")
            with rec_cols[1]:
                st.markdown("##### 🔧 重建算法")
                recon_method = st.selectbox("选择重建方法",
                                          [
                                              "端到端 (推荐)",
                                              "TSDF融合 (实验性, 无SfM)",
                                              "MiDaS 单帧预览",
                                              "传统方法 (已弃用)",
                                              "NeRF 简化版 (已弃用)",
                                              "NeRF 完整版 (已弃用)",
                                          ],
                                          index=0,
                                          help=(
                                              "端到端 (推荐)：COLMAP SfM 解算真实相机位姿 + Depth-Anything-V2-Large 稠密深度 + TSDF 体素融合。"
                                              "其他方法没有真正的 SfM，仅适合做 2.5D 单帧预览或调试。"
                                          ))
            with rec_cols[2]:
                st.markdown("##### ⚡ 重建选项")
                use_single_frame = st.checkbox(
                    "单帧模式（仅 MiDaS 单帧预览）",
                    value=False,
                    help="仅对 ‘MiDaS 单帧预览’ 选项生效：用最清晰的单帧做 2.5D 重建。‘端到端 (推荐)’ 始终为多视角。"
                )
                use_sam_foreground = st.checkbox(
                    "启用 SAM2 实例分割（更干净的物体分离, 首次需下载约 180MB）",
                    value=False,
                    help="开启后会用 SAM2 在重建后切分场景实例（如椅子/桌子分别成网格）。仅对端到端有效；首次启用时模型会自动下载。"
                )
                st.markdown("""
                <div style="display:flex;gap:10px;flex-wrap:wrap;">
                    <span style="background:rgba(34,197,94,0.12);color:#86efac;padding:4px 12px;border-radius:20px;font-size:13px;">✅ 去噪</span>
                    <span style="background:rgba(34,197,94,0.12);color:#86efac;padding:4px 12px;border-radius:20px;font-size:13px;">✅ 均衡化</span>
                    <span style="background:rgba(34,197,94,0.12);color:#86efac;padding:4px 12px;border-radius:20px;font-size:13px;">✅ 锐化</span>
                </div>
                """, unsafe_allow_html=True)

            # 均匀采样目标帧，避免仅取前段视频导致视角覆盖不足（重建畸形）
            if target_frames >= len(frames):
                selected_frames = frames
                selected_frame_indices = list(range(len(frames)))
            else:
                sampled_indices = np.linspace(0, len(frames) - 1, target_frames, dtype=int)
                # 去重并保证数量
                selected_frame_indices = []
                seen = set()
                for idx in sampled_indices.tolist():
                    if idx not in seen:
                        selected_frame_indices.append(idx)
                        seen.add(idx)
                # 若去重后数量不足，按顺序补齐
                if len(selected_frame_indices) < target_frames:
                    for idx in range(len(frames)):
                        if idx not in seen:
                            selected_frame_indices.append(idx)
                            seen.add(idx)
                        if len(selected_frame_indices) >= target_frames:
                            break
                selected_frame_indices = sorted(selected_frame_indices[:target_frames])
                selected_frames = [frames[i] for i in selected_frame_indices]

            selected_frames, selected_frame_indices = _quality_filter_frames(
                selected_frames, selected_frame_indices, target_frames
            )

            frame_coverage = 0.0
            if len(frames) > 1 and len(selected_frame_indices) > 1:
                frame_coverage = (selected_frame_indices[-1] - selected_frame_indices[0]) / (len(frames) - 1)
            st.caption(
                f"本次重建抽取帧索引范围: {selected_frame_indices[0]} ~ {selected_frame_indices[-1]}"
                f"（覆盖视频比例: {frame_coverage:.0%}，实际用于重建: {len(selected_frames)}帧）"
            )

            progress_placeholder = st.empty()
            status_text = progress_placeholder.markdown("""
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:20px;">⏳</span>
                <span style="font-size:16px;">准备重建...</span>
            </div>
            """, unsafe_allow_html=True)
            
            progress_bar = st.progress(0)
            
            def progress_callback(phase, current, total, loss):
                phase_names = {
                    "training": "神经网络训练",
                    "point_cloud": "生成点云",
                    "depth": "计算深度图",
                    "pose": "计算相机位姿",
                    "tsdf": "TSDF体素融合",
                    "extract": "提取并简化网格",
                    "3dgs": "3DGS精化训练",
                    "dust3r": "DUSt3R稠密重建",
                    "sam": "SAM实例分割",
                    "mesh": "生成实例网格",
                }
                phase_name = phase_names.get(phase, phase)
                progress = int((current / total) * 100)
                status_text = f"""
                <div style="display:flex;align-items:center;gap:10px;">
                    <span style="font-size:20px;">🔄</span>
                    <span style="font-size:16px;">{phase_name}: {current}/{total}</span>
                    {f'<span style="color:#fbbf24;font-size:14px;">(Loss: {loss:.6f})</span>' if loss > 0 else ''}
                </div>
                """
                progress_placeholder.markdown(status_text, unsafe_allow_html=True)
                progress_bar.progress(progress)
            
            try:
                if recon_method == "端到端 (推荐)":
                    progress_placeholder.markdown("""
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="font-size:20px;">🚀</span>
                        <span style="font-size:16px;">端到端重建: COLMAP SfM + Depth-Anything-V2-Large...</span>
                    </div>
                    """, unsafe_allow_html=True)
                    result = reconstruct_e2e(
                        selected_frames,
                        progress_callback=progress_callback,
                        use_tsdf=True,
                        use_sam=use_sam_foreground,
                    )
                    progress_bar.progress(100)
                elif recon_method == "TSDF融合 (实验性, 无SfM)":
                    progress_placeholder.markdown("""
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="font-size:20px;">🧊</span>
                        <span style="font-size:16px;">加载Depth-Anything-V2深度模型 + TSDF体素融合...</span>
                    </div>
                    """, unsafe_allow_html=True)
                    result = reconstruct_video_tsdf(selected_frames, progress_callback=progress_callback)
                    progress_bar.progress(100)
                elif recon_method == "MiDaS 单帧预览":
                    progress_placeholder.markdown("""
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="font-size:20px;">🔮</span>
                        <span style="font-size:16px;">加载预训练深度模型（首次需下载约120MB）...</span>
                    </div>
                    """, unsafe_allow_html=True)
                    result = reconstruct_from_video_pretrained(selected_frames,
                                                                progress_callback=progress_callback,
                                                                single_frame=use_single_frame)
                    progress_bar.progress(100)
                elif recon_method == "传统方法 (已弃用)":
                    progress_placeholder.markdown("""
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="font-size:20px;">🔄</span>
                        <span style="font-size:16px;">传统重建方法: 提取特征点...</span>
                    </div>
                    """, unsafe_allow_html=True)
                    result = reconstruct_from_video(selected_frames)
                    progress_bar.progress(100)
                elif recon_method == "NeRF 简化版 (已弃用)":
                    result = reconstruct_from_video_nerf(selected_frames, use_full_nerf=False,
                                                        progress_callback=progress_callback)
                    progress_bar.progress(100)
                else:
                    result = reconstruct_from_video_nerf(selected_frames, use_full_nerf=True,
                                                        progress_callback=progress_callback)
                    progress_bar.progress(100)
                
                progress_placeholder.markdown("""
                <div style="display:flex;align-items:center;gap:10px;">
                    <span style="font-size:20px;">✅</span>
                    <span style="font-size:16px;">重建完成！</span>
                </div>
                """, unsafe_allow_html=True)

                # 显示重建诊断（用于排查重建质量问题）
                diag = getattr(result, "diagnostics", None) or {}
                if diag:
                    diag_lines = [
                        f"**方法**: {diag.get('method', result.method)}",
                        f"**输入帧数**: {diag.get('num_frames', len(selected_frames))}",
                        f"**COLMAP 注册帧**: {diag.get('num_registered', 'N/A')} / {diag.get('num_frames', '?')}",
                        f"**点云点数**: {diag.get('num_points', len(result.points)):,}",
                        f"**网格顶点数**: {diag.get('mesh_vertices', 0):,}",
                        f"**场景半径**: {diag.get('scene_radius', 0):.3f}",
                    ]
                    if diag.get("intrinsics"):
                        K = diag["intrinsics"]
                        diag_lines.append(
                            f"**COLMAP 内参**: fx={K.get('fx',0):.1f}, "
                            f"fy={K.get('fy',0):.1f}, "
                            f"cx={K.get('cx',0):.1f}, "
                            f"cy={K.get('cy',0):.1f}"
                        )
                    n_reg = diag.get("num_registered", 0) or 0
                    n_in = diag.get("num_frames", 0) or 1
                    if n_reg < max(4, int(n_in * 0.5)):
                        diag_lines.append(
                            "⚠️ **COLMAP 注册帧过少**：通常意味着视频纹理太弱、运动太快或抖动太大。"
                            "建议慢速绕物体一圈、保证物体填满画面、避免纯白墙背景。"
                        )
                    if diag.get("mesh_vertices", 0) < 1000:
                        diag_lines.append("⚠️ **网格几乎为空**：TSDF 失败，已降级为点云显示。")
                    with st.expander("🔬 重建诊断（点击展开）", expanded=True):
                        for line in diag_lines:
                            st.markdown(line)
                
                st.session_state.scene.mesh = result.mesh
                st.session_state.generated_mesh = result.mesh
                st.session_state.current_mesh = result.mesh.copy()
                st.session_state.reconstruction_points = result.points
                st.session_state.reconstruction_colors = result.colors
                if result.instance_meshes:
                    st.session_state.scene.instances = result.instance_meshes
                    st.session_state.instance_recognition = {}
                else:
                    st.session_state.scene.instances = []
                st.session_state.scene.metadata = {
                    "reconstruction_quality": result.quality,
                    "reconstruction_method": result.method,
                    "reconstruction_frames": str(result.frame_count),
                    "reconstruction_points": str(len(result.points)),
                    "video_width": str(info.width),
                    "video_height": str(info.height),
                }
                method_info = f"（方法: {result.method}）"
                instance_info = ""
                if result.instance_meshes:
                    instance_info = f"，检测到 **{len(result.instance_meshes)}** 个独立物体"
                st.success(f"🎉 三维重建完成！质量评估: **{result.quality}**，点云数量: **{len(result.points)}** {method_info}{instance_info}")
                if "CUDA不可用" in result.method:
                    st.warning("⚠️ 当前环境无 CUDA，NeRF 完整版已自动降级为简化版。如需完整版请安装 GPU 版 PyTorch。")
            except Exception as e:
                progress_placeholder.markdown("""
                <div style="display:flex;align-items:center;gap:10px;">
                    <span style="font-size:20px;">❌</span>
                    <span style="font-size:16px;">重建失败！</span>
                </div>
                """, unsafe_allow_html=True)
                st.error(f"❌ 视频处理错误: {str(e)}")
                import traceback
                st.exception(e)
            finally:
                progress_bar.empty()
        
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"❌ 视频处理错误: {str(e)}")
        import traceback
        st.exception(e)

# ===== 模型加载 =====
if mesh_file is not None:
    try:
        with st.spinner("⏳ 加载模型中..."):
            mesh = load_mesh(mesh_file)
        st.session_state.scene.mesh = mesh
        st.session_state.generated_mesh = mesh
        st.session_state.current_mesh = mesh
        st.session_state.reconstruction_points = None
        st.session_state.reconstruction_colors = None
        st.success(f"✅ 三维模型 `{mesh_file.name}` 已成功导入")
    except Exception as e:
        st.error(f"❌ 模型加载错误: {str(e)}")
        import traceback
        st.exception(e)

# ===== 三维预览与编辑 =====
mesh = st.session_state.current_mesh
if mesh is not None:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    
    st.markdown("""
    <style>
    div.stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        justify-content: flex-start;
        padding: 4px;
        background: rgba(30, 30, 60, 0.5);
        border-radius: 12px;
        margin-bottom: 16px;
        border: 1px solid rgba(99, 102, 241, 0.15);
    }
    div.stTabs [data-baseweb="tab"] {
        background: rgba(40, 40, 80, 0.6);
        border-radius: 10px;
        padding: 10px 20px;
        font-size: 14px;
        font-weight: 600;
        color: #9ca3af;
        border: 1px solid transparent;
        transition: all 0.2s ease;
    }
    div.stTabs [data-baseweb="tab"]:hover {
        background: rgba(60, 60, 100, 0.7);
        color: #e2e8f0;
        border-color: rgba(99, 102, 241, 0.3);
    }
    div.stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.3), rgba(139, 92, 246, 0.3));
        color: #ffffff;
        border-color: rgba(99, 102, 241, 0.5);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2);
    }
    </style>
    """, unsafe_allow_html=True)
    
    preview_tabs = st.tabs(["🖥️ 三维预览", "🎯 实例管理", "💾 导出与材质"])

    with preview_tabs[0]:
        st.markdown("##### 🔆 显示控制")
        
        if "ambient_value" not in st.session_state:
            st.session_state.ambient_value = 0.65
        if "intensity_value" not in st.session_state:
            st.session_state.intensity_value = 1.4
            
        ctrl_cols = st.columns([1, 1, 2])
        with ctrl_cols[0]:
            st.session_state.ambient_value = st.slider("环境光强度", 0.0, 1.0, st.session_state.ambient_value)
        with ctrl_cols[1]:
            st.session_state.intensity_value = st.slider("光照强度", 0.1, 3.0, st.session_state.intensity_value)
        with ctrl_cols[2]:
            preview_options = ["真实光照", "柔和展示", "高对比预览"]
            try:
                preview_index = preview_options.index(st.session_state.preview_mode)
            except ValueError:
                preview_index = 0
            st.session_state.preview_mode = st.selectbox("预览模式", preview_options, index=preview_index)

        ambient = st.session_state.ambient_value
        intensity = st.session_state.intensity_value
        
        if st.session_state.preview_mode == "柔和展示":
            ambient = min(1.0, ambient + 0.15)
            intensity = max(0.6, intensity * 0.9)
        elif st.session_state.preview_mode == "高对比预览":
            ambient = max(0.2, ambient - 0.15)
            intensity = min(3.0, intensity * 1.15)

        current_mesh = st.session_state.current_mesh
        if current_mesh is None:
            current_mesh = mesh
        recon_points = st.session_state.reconstruction_points
        recon_colors = st.session_state.reconstruction_colors
        prefer_points = recon_points is not None and len(recon_points) > 0
        fig = mesh_to_plotly(
            current_mesh,
            lights=st.session_state.scene.lights,
            ambient=ambient,
            intensity=intensity,
            points=recon_points,
            colors=recon_colors,
            prefer_points=prefer_points,
        )
        st.plotly_chart(fig, use_container_width=True, theme="streamlit")

    with preview_tabs[1]:
        st.markdown("##### 🔍 分析与分割")
        action_cols = st.columns(2)
        with action_cols[0]:
            if st.button("🔍 执行实例识别", use_container_width=True):
                try:
                    with st.spinner("⏳ 识别中..."):
                        st.session_state.recognition = recognize_mesh(mesh)
                    st.success("✅ 识别完成！")
                except Exception as e:
                    st.error(f"❌ 识别错误: {str(e)}")

        with action_cols[1]:
            if st.button("✂️ 执行实例分割", use_container_width=True):
                try:
                    with st.spinner("⏳ 分割中..."):
                        st.session_state.scene.instances = segment_instances(mesh)
                        refresh_scene_mesh()
                    num_instances = len(st.session_state.scene.instances)
                    with st.spinner("⏳ 正在识别每个实例..."):
                        instance_recogs = recognize_instances(st.session_state.scene.instances)
                        st.session_state.instance_recognition = {}
                        for i, inst in enumerate(st.session_state.scene.instances):
                            if i < len(instance_recogs):
                                recog = instance_recogs[i]
                                top_class = max(recog.items(), key=lambda x: x[1])[0] if recog else "未知"
                                top_prob = recog.get(top_class, 0.0)
                                st.session_state.scene.instances[i].label = f"{top_class}({top_prob:.0%})"
                                st.session_state.instance_recognition[inst.instance_id] = recog
                    st.success(f"✅ 分割并识别 **{num_instances}** 个实例")
                except Exception as e:
                    st.error(f"❌ 分割错误: {str(e)}")

        if st.session_state.recognition:
            st.markdown("##### 📊 识别结果")
            sorted_recognition = sorted(st.session_state.recognition.items(), key=lambda x: -x[1])
            for cls, prob in sorted_recognition[:5]:
                confidence = "极高" if prob > 0.8 else "高" if prob > 0.5 else "中等" if prob > 0.3 else "低"
                color = "#22c55e" if prob > 0.8 else "#eab308" if prob > 0.5 else "#f97316" if prob > 0.3 else "#ef4444"
                st.markdown(f"- **{cls}**: {prob:.2%} （置信度: <span style='color:{color}'>{confidence}</span>）", unsafe_allow_html=True)

        if st.session_state.scene.instances and len(st.session_state.scene.instances) > 0:
            st.markdown("---")
            st.markdown("##### 📋 实例列表")

            instance_options = []
            for inst in st.session_state.scene.instances:
                status = "👁️" if inst.visible else "🙈"
                mat_icon = {
                    "金属": "⚙️", "木质": "🪵", "塑料": "🔷", 
                    "玻璃": "🔮", "石材": "🪨", "陶瓷": "🏺", "默认": "📦"
                }.get(inst.material_name, "📦")
                instance_options.append((f"{status} {inst.label} {mat_icon} {inst.material_name}", inst.instance_id))

            if instance_options:
                selected_label = st.selectbox("选择实例", [opt[0] for opt in instance_options])
                st.session_state.selected_instance_id = next(opt[1] for opt in instance_options if opt[0] == selected_label)

                current_instance = next((inst for inst in st.session_state.scene.instances
                                        if inst.instance_id == st.session_state.selected_instance_id), None)
                if current_instance is not None:
                    detail_cols = st.columns(5)
                    with detail_cols[0]:
                        st.markdown(f"**标签:** {current_instance.label}")
                    with detail_cols[1]:
                        st.markdown(f"**材质:** {current_instance.material_name}")
                    with detail_cols[2]:
                        st.markdown(f"**顶点数:** {len(current_instance.mesh.vertices)}")
                    with detail_cols[3]:
                        st.markdown(f"**面数:** {len(current_instance.mesh.faces)}")
                    with detail_cols[4]:
                        if st.session_state.instance_recognition and current_instance.instance_id in st.session_state.instance_recognition:
                            recog = st.session_state.instance_recognition[current_instance.instance_id]
                            top3 = sorted(recog.items(), key=lambda x: -x[1])[:3]
                            top3_text = " | ".join([f"{cls}:{prob:.0%}" for cls, prob in top3])
                            st.markdown(f"**Top3:** {top3_text}")
                        else:
                            st.markdown(f"**识别:** 未执行")

                    vis_cols = st.columns(2)
                    with vis_cols[0]:
                        visible = st.checkbox("显示实例", value=current_instance.visible,
                                            key=f"vis_checkbox_{current_instance.instance_id}")
                        if visible != current_instance.visible:
                            current_instance.visible = visible
                            refresh_scene_mesh()
                            st.rerun()
                    with vis_cols[1]:
                        if st.button("仅显示当前", key=f"show_only_{current_instance.instance_id}", use_container_width=True):
                            for inst in st.session_state.scene.instances:
                                inst.visible = inst.instance_id == current_instance.instance_id
                            refresh_scene_mesh()
                            st.rerun()

    with preview_tabs[2]:
        st.markdown("##### 📤 导出")
        export_format = st.selectbox("导出格式", ["obj", "ply", "glb"], index=2)

        export_cols = st.columns(2)
        with export_cols[0]:
            if st.button("📤 导出当前模型", use_container_width=True):
                export_path = WORK_DIR / f"exported_model.{export_format}"
                export_mesh(mesh, str(export_path))
                with open(export_path, "rb") as f:
                    st.download_button("⬇️ 下载", f, file_name=export_path.name, use_container_width=True)

        with export_cols[1]:
            if st.session_state.scene.instances:
                if st.button("📥 导出分割场景", use_container_width=True):
                    export_scene_path = WORK_DIR / f"scene_export.{export_format}"
                    export_scene_instances(st.session_state.scene.instances, str(export_scene_path))
                    with open(export_scene_path, "rb") as f:
                        st.download_button("⬇️ 下载场景", f, file_name=export_scene_path.name, use_container_width=True)

        st.markdown("---")
        st.markdown("##### 🎨 材质替换")

        material_keys = list(MATERIALS.keys())
        try:
            material_index = material_keys.index(st.session_state.material_name)
        except ValueError:
            material_index = 0

        mat_cols = st.columns([2, 1])
        with mat_cols[0]:
            if st.session_state.scene.instances and st.session_state.selected_instance_id is not None:
                material_name = st.selectbox("选择材质", material_keys, index=material_index)
            else:
                material_name = st.selectbox("选择材质", material_keys, index=material_index)
        with mat_cols[1]:
            if st.session_state.scene.instances and st.session_state.selected_instance_id is not None:
                if st.button("✨ 应用到实例", use_container_width=True, type="primary"):
                    for idx, inst in enumerate(st.session_state.scene.instances):
                        if inst.instance_id == st.session_state.selected_instance_id:
                            st.session_state.scene.instances[idx] = apply_material_to_instance(inst, material_name)
                            st.session_state.material_name = material_name
                            refresh_scene_mesh()
                            st.success(f"✅ 已为实例应用 **{material_name}** 材质")
                            st.rerun()
            else:
                if st.button("✨ 应用到整体", use_container_width=True, type="primary"):
                    st.session_state.current_mesh = apply_material(mesh, material_name)
                    st.session_state.scene.mesh = st.session_state.current_mesh
                    st.session_state.material_name = material_name
                    st.success(f"✅ 已为模型应用 **{material_name}** 材质")
    st.markdown('</div>', unsafe_allow_html=True)

# ===== 侧边栏底部：光照管理 =====
st.sidebar.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
st.sidebar.markdown("##### 💡 光照管理")

add_light_cols = st.sidebar.columns(3)
with add_light_cols[0]:
    if st.button("🌐 环境光", use_container_width=True, key="add_amb_light"):
        new_id = max([l.light_id for l in st.session_state.scene.lights], default=-1) + 1
        st.session_state.scene.lights.append(
            LightItem(light_id=new_id, light_type="环境光", intensity=0.6,
                      color="#ffffff", position=(0.0, 0.0, 0.0))
        )
with add_light_cols[1]:
    if st.button("➕ 方向光", use_container_width=True, key="add_dir_light"):
        new_id = max([l.light_id for l in st.session_state.scene.lights], default=-1) + 1
        st.session_state.scene.lights.append(
            LightItem(light_id=new_id, light_type="方向光", intensity=1.0,
                      color="#fff6e8", position=(20.0, 20.0, 20.0))
        )
with add_light_cols[2]:
    if st.button("💡 点光源", use_container_width=True, key="add_point_light"):
        new_id = max([l.light_id for l in st.session_state.scene.lights], default=-1) + 1
        st.session_state.scene.lights.append(
            LightItem(light_id=new_id, light_type="点光源", intensity=1.0,
                      color="#fff6e8", position=(15.0, 15.0, 15.0))
        )

if st.session_state.scene.lights and len(st.session_state.scene.lights) > 0:
    light_labels = [f"💡 ID{light.light_id} - {light.light_type} {'(主光源)' if i == 0 else ''}" 
                   for i, light in enumerate(st.session_state.scene.lights)]
    light_choice = st.sidebar.selectbox("选择光源", light_labels, key="light_selector")

    try:
        selected_index = light_labels.index(light_choice)
        light = st.session_state.scene.lights[selected_index]

        st.sidebar.markdown(f"**当前光源:** {light.light_type}")
        
        light.intensity = st.sidebar.slider("光源强度", 0.0, 5.0, float(light.intensity),
                                           key=f"light_intensity_{light.light_id}",
                                           help="调整光源的发光强度")
        
        light.color = st.sidebar.color_picker("光源颜色", value=light.color if light.color else "#ffffff",
                                               key=f"light_color_{light.light_id}",
                                               help="调节光源颜色")
        
        light.enabled = st.sidebar.checkbox("启用光源", value=light.enabled, 
                                           key=f"light_enabled_{light.light_id}")

        if light.light_type != "环境光":
            st.sidebar.markdown("**光源位置:**")
            pos_cols = st.sidebar.columns(3)
            with pos_cols[0]:
                px = st.sidebar.slider("X", -50.0, 50.0, float(light.position[0]), 
                                      key=f"light_x_{light.light_id}", label_visibility="collapsed")
            with pos_cols[1]:
                py = st.sidebar.slider("Y", -50.0, 50.0, float(light.position[1]), 
                                      key=f"light_y_{light.light_id}", label_visibility="collapsed")
            with pos_cols[2]:
                pz = st.sidebar.slider("Z", -50.0, 50.0, float(light.position[2]), 
                                      key=f"light_z_{light.light_id}", label_visibility="collapsed")
            light.position = (px, py, pz)

        can_delete = len(st.session_state.scene.lights) > 1 and light.light_type != "环境光"
        if st.sidebar.button("🗑️ 删除光源", disabled=not can_delete, use_container_width=True):
            st.session_state.scene.lights.pop(selected_index)
            st.rerun()

        st.sidebar.markdown("---")
        st.sidebar.markdown("**光源列表:**")
        for i, light_item in enumerate(st.session_state.scene.lights):
            status = "🟢" if light_item.enabled else "🔴"
            main_marker = " ⭐" if i == 0 else ""
            st.sidebar.write(f"{status} ID{light_item.light_id} | {light_item.light_type}{main_marker}")
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("""
        <div style="font-size:11px;color:#9ca3af;padding:4px 8px;background:rgba(0,0,0,0.3);border-radius:6px;">
        💡 <strong>提示:</strong> 渲染时优先使用列表中第一个方向光/点光源作为主光源。调整"三维预览"中的显示控制可获得更好效果。
        </div>
        """, unsafe_allow_html=True)
        
    except (ValueError, IndexError):
        st.sidebar.error("❌ 光源选择出错")
st.sidebar.markdown('</div>', unsafe_allow_html=True)

# ===== 底部使用说明 =====
st.markdown("""
<div style="height:2px;background:linear-gradient(90deg,transparent,rgba(99,102,241,0.3),rgba(139,92,246,0.3),transparent);margin:20px 0 20px;border-radius:1px;"></div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
    <div style="font-size:20px;">📖</div>
    <div style="font-size:18px;font-weight:700;color:#f0f0ff;">使用说明</div>
</div>
""", unsafe_allow_html=True)

instruction_cols = st.columns(3)
with instruction_cols[0]:
    st.markdown("""
    <div class="help-card">
        <div style="font-size:24px;margin-bottom:6px;">📥</div>
        <strong>导入数据</strong>
        <p>上传视频文件或三维模型</p>
        <p>支持多种主流格式</p>
        <p>自动提取关键信息</p>
    </div>
    """, unsafe_allow_html=True)
with instruction_cols[1]:
    st.markdown("""
    <div class="help-card">
        <div style="font-size:24px;margin-bottom:6px;">🔧</div>
        <strong>处理流程</strong>
        <p>执行实例识别获取类别</p>
        <p>执行实例分割分离物体</p>
        <p>自由调整材质和光照</p>
    </div>
    """, unsafe_allow_html=True)
with instruction_cols[2]:
    st.markdown("""
    <div class="help-card">
        <div style="font-size:24px;margin-bottom:6px;">💾</div>
        <strong>导出结果</strong>
        <p>支持 OBJ/PLY/GLB 格式</p>
        <p>可导出整体或分割场景</p>
        <p>直接下载到本地</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

footer_cols = st.columns(2)
with footer_cols[0]:
    st.markdown(f"**🎨 支持材质:** {', '.join(MATERIALS.keys())}")
with footer_cols[1]:
    st.markdown(f"**🏷️ 识别类别:** {', '.join(CLASSES)}")

st.markdown("""
<div style="text-align:center;color:#5a5a7a;font-size:12px;padding:12px 0 4px;">
    💡 使用侧边栏切换工作模式，调整光照参数；主区域进行三维预览和编辑操作
</div>
""", unsafe_allow_html=True)
