from __future__ import annotations

import os
import zipfile
import time
import requests
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import trimesh
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


MODELNET10_URL = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
MODELNET10_MIRRORS = [
    "https://www.dropbox.com/s/2r8m8h397j1z0wz/ModelNet10.zip?dl=1",
    "https://drive.google.com/uc?export=download&id=1yJmU2F4gF7KXaH4aY4IYpA5l6J7Oe8U6",
    "https://github.com/charlesq34/pointnet/raw/master/data/modelnet10.zip"
]
DATA_ROOT = Path("data/modelnet10")
ZIP_PATH = Path("data/ModelNet10.zip")
TRAINED_MODEL_PATH = Path("models/trained/pointnet_modelnet10.pt")
BEST_MODEL_PATH = Path("models/trained/pointnet_modelnet10_best.pt")
CLASSES = ["bathtub", "bed", "chair", "desk", "dresser", "monitor", "night_stand", "sofa", "table", "toilet"]

CLASS_WEIGHTS_CONFIG = {
    "night_stand": 2.0,
    "desk": 1.8,
    "dresser": 1.7,
}


class ModelNet10Dataset(Dataset):
    """ModelNet10 off-file point-cloud dataset."""

    def __init__(self, root: str | Path = DATA_ROOT, split: str = "train", num_points: int = 2048, 
                 max_per_class: int = 200, augment: bool = False):
        self.root = Path(root)
        self.split = split
        self.num_points = num_points
        self.augment = augment
        self.items: List[Tuple[Path, int]] = []
        
        for label, cls in enumerate(CLASSES):
            split_dir = self.root / "ModelNet10" / cls / split
            if not split_dir.exists():
                continue
            files = sorted(split_dir.glob("*.off"))
            if max_per_class > 0:
                files = files[:max_per_class]
            self.items.extend((path, label) for path in files)
        
        if not self.items:
            raise FileNotFoundError(
                f"未找到 ModelNet10 数据集，请先下载并解压到 {self.root}，目录应包含 ModelNet10/chair/train/*.off。"
            )
        
        self._cache: Dict[int, np.ndarray] = {}
        print(f"正在预处理 {len(self.items)} 个样本的FPS点云...", end="", flush=True)
        start_t = time.time()
        for i in range(len(self.items)):
            path, _ = self.items[i]
            self._cache[i] = sample_off_points(path, self.num_points)
        print(f" 完成 (耗时{time.time()-start_t:.0f}s)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        if idx not in self._cache:
            self._cache[idx] = sample_off_points(path, self.num_points)
        points = self._cache[idx].copy()
        
        if self.augment and self.split == "train":
            points = self._augment_points(points)
        
        return torch.tensor(points, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
    
    def _augment_points(self, points: np.ndarray) -> np.ndarray:
        points = self._random_rotate_z(points)
        if np.random.random() > 0.5:
            points = self._random_rotate_small_xy(points)
        if np.random.random() > 0.5:
            points = self._random_flip(points)
        points = self._random_scale(points)
        points = self._random_translate(points)
        if np.random.random() > 0.3:
            points = self._add_noise(points)
        return points
    
    def _random_rotate_z(self, points: np.ndarray) -> np.ndarray:
        theta_z = np.random.uniform(-np.pi, np.pi)
        rot_z = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                          [np.sin(theta_z), np.cos(theta_z), 0],
                          [0, 0, 1]], dtype=np.float32)
        return points @ rot_z
    
    def _random_rotate_small_xy(self, points: np.ndarray) -> np.ndarray:
        theta_x = np.random.uniform(-np.pi / 12, np.pi / 12)
        rot_x = np.array([[1, 0, 0],
                          [0, np.cos(theta_x), -np.sin(theta_x)],
                          [0, np.sin(theta_x), np.cos(theta_x)]], dtype=np.float32)
        theta_y = np.random.uniform(-np.pi / 12, np.pi / 12)
        rot_y = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                          [0, 1, 0],
                          [-np.sin(theta_y), 0, np.cos(theta_y)]], dtype=np.float32)
        return points @ (rot_y @ rot_x)
    
    def _random_scale(self, points: np.ndarray) -> np.ndarray:
        scale = np.random.uniform(0.8, 1.25)
        return points * scale
    
    def _random_translate(self, points: np.ndarray) -> np.ndarray:
        translation = np.random.uniform(-0.05, 0.05, size=3)
        return points + translation
    
    def _add_noise(self, points: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, 0.005, points.shape)
        return points + noise
    
    def _random_flip(self, points: np.ndarray) -> np.ndarray:
        if np.random.random() > 0.5:
            points[:, 0] = -points[:, 0]
        if np.random.random() > 0.5:
            points[:, 1] = -points[:, 1]
        return points


def is_valid_zip(file_path: Path) -> bool:
    try:
        with zipfile.ZipFile(file_path, 'r') as zf:
            return True
    except zipfile.BadZipFile:
        return False


def download_with_progress(url: str, file_path: Path, max_retries: int = 3, timeout: int = 60) -> bool:
    for attempt in range(max_retries):
        try:
            print(f"正在下载 ({attempt + 1}/{max_retries}): {url}")
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            downloaded_size = 0
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded_size += len(chunk)
                        if total_size > 0:
                            progress = (downloaded_size / total_size) * 100
                            print(f"\r下载进度: {progress:.1f}% ({downloaded_size//1024//1024}MB / {total_size//1024//1024}MB)", end='')
            print("\n下载完成")
            if is_valid_zip(file_path):
                return True
            else:
                print("下载的文件不是有效的ZIP文件，删除并重试...")
                file_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"下载失败 (尝试 {attempt + 1}/{max_retries}): {str(e)}")
            file_path.unlink(missing_ok=True)
            if attempt < max_retries - 1:
                print(f"等待 5 秒后重试...")
                time.sleep(5)
    return False


def download_modelnet10(data_root: str | Path = DATA_ROOT) -> str:
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"正在下载 ModelNet10 数据集...")
        urls_to_try = [MODELNET10_URL] + MODELNET10_MIRRORS
        success = False
        last_error = None
        for idx, url in enumerate(urls_to_try):
            print(f"尝试服务器 {idx + 1}/{len(urls_to_try)}...")
            try:
                success = download_with_progress(url, ZIP_PATH, timeout=120)
                if success:
                    break
            except Exception as e:
                last_error = str(e)
                print(f"服务器 {idx + 1} 失败: {last_error}")
        if not success:
            raise RuntimeError(
                f"无法下载 ModelNet10 数据集，请手动下载并解压到 {data_root}。\n"
                f"推荐下载地址:\n"
                f"1. {MODELNET10_URL}\n"
                f"2. {MODELNET10_MIRRORS[0]}\n"
                f"3. {MODELNET10_MIRRORS[2]}"
            )
        print(f"数据集下载完成: {ZIP_PATH}")
    if not is_valid_zip(ZIP_PATH):
        print("ZIP文件损坏，删除后重新下载...")
        ZIP_PATH.unlink(missing_ok=True)
        return download_modelnet10(data_root)
    if not (data_root / "ModelNet10").exists():
        print(f"正在解压数据集...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(data_root)
        print(f"数据集解压完成: {data_root / 'ModelNet10'}")
    return str(data_root / "ModelNet10")


def _fps(points: np.ndarray, n_samples: int) -> np.ndarray:
    n = points.shape[0]
    if n <= n_samples:
        return points
    farthest = np.random.randint(n)
    selected = np.zeros(n_samples, dtype=np.int64)
    dist = np.full(n, np.inf, dtype=np.float32)
    for i in range(n_samples):
        selected[i] = farthest
        centroid = points[farthest:farthest + 1]
        new_dist = np.sum((points - centroid) ** 2, axis=1)
        dist = np.minimum(dist, new_dist)
        farthest = int(np.argmax(dist))
    return points[selected]


def sample_off_points(path: Path, num_points: int) -> np.ndarray:
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.dump()))
    if len(mesh.faces) > 0:
        points = mesh.sample(8192)
    else:
        vertices = np.asarray(mesh.vertices)
        idx = np.random.choice(len(vertices), size=8192, replace=len(vertices) < 8192)
        points = vertices[idx]
    points = np.asarray(points, dtype=np.float32)
    points = _fps(points, num_points)
    points = points - points.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(points, axis=1)) + 1e-6
    return points / scale


class TNet(nn.Module):
    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batchsize = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        iden = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(batchsize, 1)
        x = x + iden
        return x.view(-1, self.k, self.k)


class PointNetAttention(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv1d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, n = x.size()
        q = self.query(x).view(b, -1, n).permute(0, 2, 1)
        k = self.key(x).view(b, -1, n)
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        out = torch.bmm(self.value(x), attn.permute(0, 2, 1))
        return self.gamma * out + x


class PointNetImproved(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES), dropout_rate: float = 0.3):
        super().__init__()
        
        self.input_transform = TNet(k=3)
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.feature_transform = TNet(k=64)
        
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
        )
        
        self.attention = PointNetAttention(1024)
        
        self.global_feature = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        
        self.classifier = nn.Linear(256, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x.transpose(1, 2)
        input_transform = self.input_transform(x)
        x = torch.bmm(x.transpose(1, 2), input_transform).transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        feature_transform = self.feature_transform(x)
        x = torch.bmm(x.transpose(1, 2), feature_transform).transpose(1, 2)
        features = self.feature_extractor(x)
        features = self.attention(features)
        global_max = torch.max(features, dim=2)[0]
        global_avg = torch.mean(features, dim=2)
        global_feat = torch.cat([global_max, global_avg], dim=1)
        global_feat = self.global_feature(global_feat)
        return self.classifier(global_feat), feature_transform


@dataclass
class TrainResult:
    epochs: int
    final_loss: float
    final_acc: float
    best_acc: float
    checkpoint_path: str
    best_model_path: str
    dataset: str
    num_samples: int
    train_losses: List[float]
    val_accuracies: List[float]
    train_accuracies: List[float]
    train_times: List[float]
    test_report: Optional[str] = None
    confusion_matrix: Optional[np.ndarray] = None
    best_epoch: int = 0


@dataclass
class EvalResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    report: str
    conf_matrix: np.ndarray


def get_class_weights(dataset: Dataset, num_classes: int) -> torch.Tensor:
    labels = [item[1] for item in dataset.items]
    label_counts = Counter(labels)
    total_samples = len(labels)
    weights = torch.ones(num_classes)
    for idx, cls in enumerate(CLASSES):
        count = label_counts.get(idx, 1)
        weights[idx] = total_samples / (num_classes * count)
    for cls_name, weight_multiplier in CLASS_WEIGHTS_CONFIG.items():
        cls_idx = CLASSES.index(cls_name)
        weights[cls_idx] *= weight_multiplier
    weights = weights / weights.sum() * num_classes
    print(f"\n类别权重:")
    for idx, cls in enumerate(CLASSES):
        print(f"  {cls}: {weights[idx]:.3f}")
    return weights


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, 
                   classes: List[str], criterion=None) -> EvalResult:
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    with torch.no_grad():
        for points, labels in loader:
            points, labels = points.to(device), labels.to(device)
            try:
                out = model(points)
            except RuntimeError:
                torch.backends.cudnn.enabled = False
                out = model(points)
                torch.backends.cudnn.enabled = True
            logits = out[0] if isinstance(out, tuple) else out
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += float(loss.item())
                num_batches += 1
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4, zero_division=0)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True, zero_division=0)
    macro_avg = report_dict['macro avg']
    return EvalResult(
        accuracy=accuracy,
        precision=macro_avg['precision'],
        recall=macro_avg['recall'],
        f1=macro_avg['f1-score'],
        report=report,
        conf_matrix=conf_matrix
    )


def _get_tta_rotations(device: torch.device):
    angles = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    rotations = []
    for theta in angles:
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = torch.tensor([
            [cos_t, -sin_t, 0],
            [sin_t, cos_t, 0],
            [0, 0, 1]
        ], dtype=torch.float32, device=device)
        rotations.append(R)
    return rotations


def evaluate_model_tta(model: nn.Module, loader: DataLoader, device: torch.device,
                       classes: List[str]) -> EvalResult:
    model.eval()
    all_preds = []
    all_labels = []
    rotations = _get_tta_rotations(device)
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    with torch.no_grad():
        for points, labels in loader:
            points, labels = points.to(device), labels.to(device)
            b, n, c = points.size()
            votes = []
            for R in rotations:
                rotated = points @ R.T
                try:
                    out = model(rotated)
                except RuntimeError:
                    torch.backends.cudnn.enabled = False
                    out = model(rotated)
                    torch.backends.cudnn.enabled = True
                logits = out[0] if isinstance(out, tuple) else out
                votes.append(torch.softmax(logits, dim=1))
            avg_probs = torch.stack(votes).mean(dim=0)
            preds = avg_probs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=classes, digits=4, zero_division=0)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True, zero_division=0)
    macro_avg = report_dict['macro avg']
    return EvalResult(
        accuracy=accuracy,
        precision=macro_avg['precision'],
        recall=macro_avg['recall'],
        f1=macro_avg['f1-score'],
        report=report,
        conf_matrix=conf_matrix
    )


def train_modelnet10(
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-2,
    num_points: int = 2048,
    max_per_class: int = -1,
    auto_download: bool = False,
    early_stopping_patience: int = 20,
    weight_decay: float = 1e-4,
    dropout_rate: float = 0.2,
    gradient_clip: float = 1.0,
    progress_callback: Optional[Callable] = None,
    use_warmup: bool = True,
    warmup_epochs: int = 3,
    use_class_weights: bool = True,
) -> TrainResult:
    """
    训练ModelNet10分类模型（优化版）
    
    优化项：
    - 网络：1024维特征 + 注意力机制 + 双池化融合 + T-Net对齐
    - 数据增强：3轴旋转 + 随机翻转 + 缩放平移 + 噪声
    - 训练：SGD + Momentum + OneCycleLR + 梯度裁剪
    - 正则化：Dropout + Label Smoothing + 类别权重
    """
    if auto_download:
        download_modelnet10(DATA_ROOT)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.cuda.is_available()
    print(f"使用设备: {device}")
    print(f"CUDA可用: {use_cuda}, 设备数量: {torch.cuda.device_count()}")
    
    if use_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()
    
    train_dataset = ModelNet10Dataset(
        DATA_ROOT, split="train", num_points=num_points, 
        max_per_class=max_per_class, augment=True
    )
    
    test_dataset = ModelNet10Dataset(
        DATA_ROOT, split="test", num_points=num_points, 
        max_per_class=-1, augment=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=0, pin_memory=use_cuda
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size*2, shuffle=False, 
        num_workers=0, pin_memory=use_cuda
    )
    
    model = PointNetImproved(num_classes=len(CLASSES), dropout_rate=dropout_rate).to(device)
    
    if use_cuda and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"使用多GPU训练: {torch.cuda.device_count()} 个设备")
    
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    
    if use_class_weights:
        class_weights = get_class_weights(train_dataset, len(CLASSES)).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps,
        pct_start=warmup_epochs / epochs, div_factor=10, final_div_factor=100,
    )
    
    train_losses = []
    val_accuracies = []
    train_accuracies = []
    train_times = []
    
    best_acc = 0.0
    early_stopping_count = 0
    best_epoch = 0
    
    print(f"\n【训练配置】")
    print(f"  训练样本: {len(train_dataset)}")
    print(f"  测试样本: {len(test_dataset)}")
    print(f"  类别数: {len(CLASSES)}")
    print(f"  每轮批次: {len(train_loader)}")
    print(f"\n  【数据增强】")
    print(f"  - Z轴旋转[-180°,180°] + XY轴小旋转[-15°,15°]")
    print(f"  - 随机翻转 + 缩放[0.8,1.25] + 平移")
    print(f"  - 高斯噪声σ=0.005")
    print(f"\n  【网络架构】")
    print(f"  - T-Net对齐: 输入3x3 + 特征64x64")
    print(f"  - 特征维度: 1024")
    print(f"  - 注意力机制: True")
    print(f"  - 双池化融合: True")
    print(f"  - Dropout: {dropout_rate}")
    print(f"  - 采样策略: FPS(最远点采样)")
    print(f"\n  【训练策略】")
    print(f"  - 学习率: {lr} (OneCycleLR内置warmup)")
    print(f"  - 优化器: SGD + Nesterov动量(0.9)")
    print(f"  - 调度器: OneCycleLR(pct_start={warmup_epochs/epochs:.2f})")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - Weight decay: {weight_decay}")
    print(f"  - 类别权重: {use_class_weights}")
    print(f"  - 早停patience: {early_stopping_patience}")
    print("=" * 70)
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        model.train()
        epoch_loss = 0.0
        train_correct = 0
        train_total = 0
        num_batches = 0
        
        for points, labels in train_loader:
            points, labels = points.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, feat_transform = model(points)
            loss = criterion(logits, labels)
            mat_diff = torch.bmm(feat_transform, feat_transform.transpose(1, 2)) - \
                       torch.eye(64, device=device).unsqueeze(0)
            reg_loss = 0.001 * torch.mean(mat_diff * mat_diff)
            total_loss = loss + reg_loss
            total_loss.backward()
            if gradient_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            preds = logits.argmax(dim=1)
            train_correct += int((preds == labels).sum().item())
            train_total += int(labels.size(0))
            num_batches += 1
        
        epoch_time = time.time() - epoch_start
        
        avg_loss = epoch_loss / max(num_batches, 1)
        train_acc = train_correct / max(train_total, 1)
        
        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        train_times.append(epoch_time)
        
        test_result = evaluate_model(model, test_loader, device, CLASSES)
        test_acc = test_result.accuracy
        val_accuracies.append(test_acc)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            early_stopping_count = 0
            BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                "classes": CLASSES,
                "dataset": "ModelNet10",
                "num_points": num_points,
                "trained_from_scratch": True,
                "best_epoch": best_epoch,
                "best_accuracy": best_acc,
                "hyperparameters": {
                    "epochs": epochs, "batch_size": batch_size, "lr": lr,
                    "weight_decay": weight_decay, "dropout_rate": dropout_rate,
                    "use_warmup": use_warmup, "warmup_epochs": warmup_epochs,
                    "use_class_weights": use_class_weights, "label_smoothing": 0.05,
                }
            }, BEST_MODEL_PATH)
            print(f"  最佳模型已保存 (acc={best_acc:.4f})")
        else:
            early_stopping_count += 1
            if early_stopping_count >= early_stopping_patience:
                print(f"\n早停触发: 连续{early_stopping_patience}轮无提升，训练终止")
                break
        
        extra_info = {
            'lr': optimizer.param_groups[0]['lr'],
            'best_acc': best_acc,
            'best_epoch': best_epoch,
            'epoch_time': epoch_time,
        }
        
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_loss, test_acc, extra_info)
        
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train: {train_acc:.4f} | "
              f"Test: {test_acc:.4f} | "
              f"Best: {best_acc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"Time: {epoch_time:.1f}s")
    
    TRAINED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
        "classes": CLASSES, "dataset": "ModelNet10", "num_points": num_points,
        "trained_from_scratch": True, "train_losses": train_losses,
        "val_accuracies": val_accuracies, "train_accuracies": train_accuracies,
        "best_epoch": best_epoch, "best_accuracy": best_acc,
        "total_epochs": epoch + 1,
        "hyperparameters": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "dropout_rate": dropout_rate,
            "use_warmup": use_warmup, "warmup_epochs": warmup_epochs,
            "use_class_weights": use_class_weights, "label_smoothing": 0.05,
        }
    }, TRAINED_MODEL_PATH)
    
    print("\n" + "=" * 70)
    print("【测试集最终评估（标准）】")
    print("=" * 70)
    test_result = evaluate_model(model, test_loader, device, CLASSES)
    print(test_result.report)
    print("\n混淆矩阵:")
    print(test_result.conf_matrix)

    print("\n" + "=" * 70)
    print("【测试集TTA评估（4方向投票）】")
    print("=" * 70)
    tta_result = evaluate_model_tta(model, test_loader, device, CLASSES)
    print(tta_result.report)
    print("\n混淆矩阵:")
    print(tta_result.conf_matrix)

    return TrainResult(
        epochs=epoch + 1, final_loss=train_losses[-1] if train_losses else 0.0,
        final_acc=val_accuracies[-1] if val_accuracies else 0.0,
        best_acc=best_acc, checkpoint_path=str(TRAINED_MODEL_PATH),
        best_model_path=str(BEST_MODEL_PATH), dataset="ModelNet10",
        num_samples=len(train_dataset), train_losses=train_losses,
        val_accuracies=val_accuracies, train_accuracies=train_accuracies,
        train_times=train_times, test_report=tta_result.report,
        confusion_matrix=tta_result.conf_matrix, best_epoch=best_epoch
    )


def train_toy_model(*args, **kwargs) -> TrainResult:
    return train_modelnet10(*args, **kwargs)


def load_trained_model(path: str = str(BEST_MODEL_PATH)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(path).exists():
        path = str(TRAINED_MODEL_PATH)
    checkpoint = torch.load(path, map_location=device)
    classes = checkpoint.get("classes", CLASSES)
    model = PointNetImproved(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    return model, classes, device


def _recognize_single_mesh(mesh, model, classes, device, num_points: int = 1024) -> Dict[str, float]:
    points = np.asarray(mesh.sample(num_points)) if len(mesh.vertices) > 0 else np.zeros((num_points, 3))
    points = points - points.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(points, axis=1)) + 1e-6
    points = points / scale
    tensor = torch.tensor(points[None, :, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        out = model(tensor)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {classes[i]: float(probs[i]) for i in range(len(classes))}


def _load_recognition_model(model_path: str = str(BEST_MODEL_PATH)):
    if not Path(model_path).exists():
        fallback_path = str(TRAINED_MODEL_PATH)
        if not Path(fallback_path).exists():
            return None, None, None
        model_path = fallback_path
    return load_trained_model(model_path)


def recognize_mesh(mesh, model_path: str = str(BEST_MODEL_PATH)) -> Dict[str, float]:
    model, classes, device = _load_recognition_model(model_path)
    if model is None:
        return {"未训练": 1.0}
    return _recognize_single_mesh(mesh, model, classes, device)


def recognize_instances(instances, model_path: str = str(BEST_MODEL_PATH)) -> List[Dict[str, float]]:
    model, classes, device = _load_recognition_model(model_path)
    if model is None:
        return [{"未训练": 1.0} for _ in instances]
    results = []
    for inst in instances:
        mesh = inst.mesh if hasattr(inst, 'mesh') else inst
        results.append(_recognize_single_mesh(mesh, model, classes, device))
    return results