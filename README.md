# 视频驱动三维可视化与智能编辑系统

## 项目简介

本系统实现了从视频输入到三维模型生成、三维理解、场景编辑的完整端到端工作流。主要功能包括视频转3D模型、外部模型导入、实例识别与分割、材质替换、光照调节，以及完整的自主训练流程。

## 功能特性

### 核心功能

1. **视频导入与处理**
   - 支持 MP4/AVI/MOV/MKV/WebM 等主流格式
   - 自动提取视频信息（帧率、时长、分辨率、编码格式）
   - 视频帧预处理（去噪、CLAHE均衡化、锐化）
   - 智能帧抽取策略，均匀覆盖视频全时间范围
   - 质量过滤：自动移除模糊帧，保留清晰帧用于重建

2. **三维重建**
   - **端到端重建（推荐）**：COLMAP SfM 解算真实相机位姿 + Depth-Anything-V2-Large 稠密深度 + TSDF 体素融合，秒级出网格
   - **MiDaS 单帧预览**：基于 Intel DPT (MiDaS) 深度估计模型，支持单帧快速预览
   - **TSDF融合（实验性）**：无 SfM 的纯深度融合方案
   - **传统方法**：梯度深度估计 + Open3D Poisson 重建
   - **NeRF 简化版**：ORB 特征匹配 + 相机姿态估计 + 深度投影，无 GPU 也可运行
   - 可选 SAM2 实例分割：更干净的物体分离

3. **三维模型导入导出**
   - 支持 OBJ/PLY/STL/GLB/GLTF/OFF 导入
   - 支持 OBJ/PLY/GLB 导出
   - 兼容 MeshLab、Blender 等软件

4. **实例识别与分割**
   - 基于 ModelNet10（10 类）的点云分类
   - 连通区域分析 + K-Means 聚类的混合实例分割
   - 支持自定义训练模型
   - 支持 SAM2 高级实例分割（需额外安装）

5. **材质系统**
   - 6种预设材质：金属、木质、塑料、玻璃、石材、陶瓷
   - 基于物理属性的顶点着色（金属反射、木纹纹理、石材噪点等）
   - 实例级材质替换，实时预览效果
   - 完美保留材质颜色在网格变换中

6. **光照系统**
   - 支持环境光、方向光、点光源三种类型
   - 可独立调节每个光源的位置（X/Y/Z）、颜色、强度、启用状态
   - 多光源加权合并渲染，环境光叠加
   - 3D 场景中可视化光源位置标记

7. **自主训练**
   - ModelNet10 数据集支持（10类：bathtub/bed/chair/desk/dresser/monitor/night_stand/sofa/table/toilet）
   - PointNetImproved 深度学习网络（带注意力机制）
   - 完整的训练、验证、测试流程
   - 实时训练曲线可视化（Loss + Val Acc）
   - 从零开始训练，不依赖预训练权重
   - 支持数据增强、早停机制、学习率调度

### 技术亮点

- **端到端重建**：COLMAP SfM + Depth-Anything-V2 + TSDF 融合，比传统方法快 100 倍
- **多重建策略**：预训练深度 / NeRF / 传统方法多种重建路径
- **模块化设计**：清晰的代码结构，便于扩展和维护
- **高性能重建**：集成 Open3D 实现高效点云处理
- **完整训练流程**：数据增强、早停机制、学习率调度、类别权重
- **用户友好界面**：基于 Streamlit 的直观交互体验，暗色主题

## 项目结构

```
video-3d-editor/
├── app.py                         # 主程序入口（Streamlit UI）
├── config/                        # 配置模块
│   ├── __init__.py
│   ├── config.py                  # 配置管理类
│   └── default.yaml               # 默认配置
├── modules/                       # 核心算法模块
│   ├── __init__.py
│   ├── core.py                    # 3D处理核心（帧提取/重建/分割/材质/光照/IO）
│   ├── nerf_reconstructor.py      # 深度估计与NeRF重建（MiDaS/SimpleNeRF/FullNeRF）
│   ├── e2e_reconstructor.py       # 端到端重建（COLMAP + Depth-Anything-V2 + TSDF）
│   ├── training.py                # 训练与识别模块（PointNet/ModelNet10）
│   ├── workflow.py                # 端到端工作流
│   ├── sam_segmenter.py           # SAM2 实例分割
│   ├── foreground_masks.py        # 前景掩码估计
│   └── gsplat_renderer.py         # 3DGS 渲染器
├── scripts/                       # 脚本与工具
│   ├── __init__.py
│   ├── read_docx.py
│   └── utils/
│       ├── __init__.py
│       ├── logger.py              # 日志工具
│       └── helpers.py             # 辅助函数
├── tests/                         # 测试模块
│   ├── __init__.py
│   ├── test_basic.py
│   └── test_gpu.py
├── data/                          # 数据目录
│   └── modelnet10/                # ModelNet10 数据集
├── models/                        # 模型文件
│   └── trained/                   # 训练好的模型
├── outputs/                       # 输出目录
│   └── cache/                     # 缓存文件
├── assets/                        # 资源目录
├── ZoeDepth/                      # ZoeDepth 深度估计库（可选）
├── logs/                          # 日志文件
├── docs/                          # 文档目录
├── requirements.txt               # 依赖列表
├── install_windows.bat            # Windows安装脚本
├── run_windows.bat                # Windows运行脚本
└── package_windows.bat            # Windows打包脚本
```

## 安装指南

### 环境要求

- Python 3.8+
- Windows 10/11 或 Linux/MacOS
- 4GB+ RAM（推荐8GB+）
- CUDA支持（可选，用于加速训练和深度估计）
- 首次使用预训练深度模型会自动下载（MiDaS约 120MB，Depth-Anything-V2约 600MB）

### 快速开始

#### Windows 用户

1. 安装依赖：

```bash
install_windows.bat
```

2. 运行程序：

```bash
run_windows.bat
```

#### 手动安装

1. 克隆或下载项目
2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 安装 pycolmap（端到端重建必需）：

```bash
pip install pycolmap
```

4. 运行项目：

```bash
streamlit run app.py
```

5. 在浏览器中打开显示的地址（通常是 http://localhost:8501）

### 可选依赖

#### SAM2 实例分割

```bash
pip install sam2
```

#### DUSt3R 后端（可选，需从 GitHub 安装）

```bash
git clone --recursive https://github.com/naver/dust3r.git
cd dust3r && pip install -e .
```

## 使用说明

### 完整工作流

1. **导入视频或模型**
   - 点击"导入视频"上传视频文件
   - 或点击"导入三维模型"加载已有模型

2. **视频重建**（如使用视频输入）
   - 查看视频信息和首帧预览
   - 调整重建帧数（建议 36-60 帧）
   - 选择重建方法：
     - **端到端（推荐）**：COLMAP SfM + Depth-Anything-V2 + TSDF 融合
     - **TSDF融合**：实验性方案，无 SfM
     - **MiDaS 单帧预览**：快速 2.5D 预览
     - **传统方法/NeRF**：已弃用，保留用于兼容性
   - 可选启用 SAM2 实例分割获得更干净的物体分离

3. **实例识别**
   - 点击"执行实例识别"
   - 查看分类结果和置信度

4. **实例分割**
   - 点击"执行实例分割"
   - 自动对每个实例进行识别和材质分配
   - 选择单个实例进行查看和编辑

5. **材质替换**
   - 在"导出与材质"标签页选择实例和材质类型
   - 点击"应用到实例"
   - 实时预览效果

6. **光照调节**
   - 在侧边栏管理光源（环境光/方向光/点光源）
   - 调节每个光源的位置、颜色、强度
   - 实时查看渲染效果

7. **导出结果**
   - 选择导出格式（OBJ/PLY/GLB）
   - 导出当前模型或分割场景

### 拍摄视频建议

为获得最佳三维重建效果：

- **围绕物体缓慢移动**，保持相机对准物体
- **背景稳定**，避免动态背景干扰特征匹配
- **帧率越高越好**（30fps+）
- **时长 5-15 秒**，覆盖 180°-270° 视角
- **光线均匀**，避免强背光或剧烈阴影变化

### 一键工作流

点击侧边栏"一键执行工作流"按钮，自动完成：
1. 实例识别
2. 实例分割
3. 实例识别（逐个）
4. 材质分配
5. 光照设置

### 自主训练

1. 切换到"模型训练"模式
2. 点击"下载 ModelNet10 数据集"（可选，约 450MB）
3. 调整训练参数（轮数、样本数、点云采样数、学习率等）
4. 点击"开始训练"
5. 查看实时训练曲线和验证准确率
6. 训练完成后，模型自动保存用于识别

## 配置说明

主要配置文件位于 `config/default.yaml`，包括：

- 路径配置（数据、模型、输出目录）
- 视频处理参数（分辨率、预处理选项）
- 三维重建算法选择
- 材质和光照预设
- 训练超参数
- 日志和UI设置

## 核心模块说明

### modules/core.py

- 视频帧提取与预处理（去噪/CLAHE/锐化）
- 梯度深度估计与稠密点云生成
- Poisson 重建 / Alpha Shapes / 凸包 多策略网格重建
- 网格平滑、居中归一化
- 连通区域 + K-Means 混合实例分割
- 6 种物理属性材质着色（金属/木质/塑料/玻璃/石材/陶瓷）
- 多光源管理（环境光/方向光/点光源）
- 模型导入导出（OBJ/PLY/STL/GLB/GLTF/OFF）

### modules/e2e_reconstructor.py

- **端到端重建管道**：COLMAP SfM + Depth-Anything-V2-Large + TSDF 融合
- **PycolmapSfM**：准确的相机位姿估计
- **DAv2LargeEstimator**：高质量稠密深度估计
- **深度对齐**：将相对深度映射到 COLMAP 度量尺度
- **TSDF 体素融合**：秒级生成高质量网格
- **DUSt3R 后端支持**（可选）

### modules/nerf_reconstructor.py

- **MiDaSDepthEstimator**：基于 Intel DPT-SwinV2-Tiny-256 的预训练深度估计
- **SimpleNeRFReconstructor**：ORB 特征匹配 → Essential Matrix → 相机姿态 → 深度投影
- **NeRFReconstructor**：自研 NeRF MLP（Positional Encoding + 体渲染）
- 单帧 / 多视角两种重建模式
- 结果缓存机制，避免重复计算

### modules/training.py

- ModelNet10 数据集处理（10 类）
- PointNetImproved 网络定义（Conv1d 特征提取 + MLP 全局特征 + Linear 分类器 + 注意力机制）
- 训练循环与验证（AdamW/CosineAnnealingLR/标签平滑/梯度裁剪/早停）
- 完整评估报告（精确率/召回率/F1/混淆矩阵）
- 支持测试时数据增强（TTA）

### modules/workflow.py

- 端到端流程封装
- 批量处理支持

## 常见问题

### Q: 视频重建看不清物体怎么办？

A: 可以尝试：
- 确保使用"端到端（推荐）"重建方法
- 增加重建抽帧数至 36-60 帧
- 确保视频覆盖足够的视角范围（180°-270°）
- 按照拍摄建议重新拍摄视频

### Q: 材质替换后颜色没变化？

A: 确保选择了正确的实例，材质会应用到选中的实例上。

### Q: 如何使用自己的数据集训练？

A: 参考 `ModelNet10Dataset` 类的实现，创建自定义数据集类即可。

### Q: 导出的模型在其他软件中无法打开？

A: 确保导出格式正确，推荐使用 GLB 格式，它能更好地保存材质信息。

### Q: 训练过程很慢？

A: 可以：
- 减少 `max_per_class` 参数
- 使用更少的训练轮数
- 启用 CUDA（如果有 NVIDIA GPU）

### Q: 端到端重建失败？

A: 确保已安装 pycolmap：
```bash
pip install pycolmap
```

## 打包发布

Windows 用户可以使用 `package_windows.bat` 脚本打包成可独立运行的程序包。

打包步骤：

```bash
package_windows.bat
```

生成的 `release/` 目录包含完整程序，可以复制到其他电脑使用。

## 更新日志

### v2.0.0（最新）
- 新增端到端重建管道（COLMAP + Depth-Anything-V2 + TSDF）
- 新增 SAM2 实例分割支持
- 新增 DUSt3R 后端支持（可选）
- 优化深度估计精度和速度
- 改进点云处理和网格重建流程
- 优化 UI 交互体验

### v1.0.0
- 初始版本发布
- 支持视频导入和多种重建方法
- 支持 ModelNet10 训练和识别
- 支持材质和光照系统
