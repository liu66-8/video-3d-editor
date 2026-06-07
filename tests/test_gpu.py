import torch
import cv2
import numpy as np
import streamlit
import open3d as o3d

print("="*50)
print("✅ 环境检查")
print("="*50)
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"GPU 数量: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
print(f"OpenCV 版本: {cv2.__version__}")
print(f"NumPy 版本: {np.__version__}")
print(f"Open3D 版本: {o3d.__version__}")
print("="*50)
print("✅ 所有依赖安装成功！")
print("="*50)