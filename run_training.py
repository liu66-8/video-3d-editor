import sys
sys.stdout.reconfigure(line_buffering=True)

from modules.training import train_modelnet10

if __name__ == "__main__":
    print("启动 P5 完全版 ModelNet10 训练")
    print("  - 全部训练数据(无验证集拆分)")
    print("  - SGD + Nesterov动量 + OneCycleLR")
    print("  - T-Net对齐 + FPS采样 + TTA投票")
    print("=" * 70)

    result = train_modelnet10(
        epochs=100,
        batch_size=32,
        lr=1e-2,
        num_points=1024,
        max_per_class=-1,
        auto_download=False,
        early_stopping_patience=30,
        weight_decay=1e-4,
        dropout_rate=0.2,
        use_warmup=True,
        warmup_epochs=5,
        use_class_weights=True,
    )

    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"最佳测试准确率: {result.best_acc:.4f}")
    print(f"最佳轮次: {result.best_epoch}")
    print(f"总训练轮数: {result.epochs}")
    print(f"最佳模型保存路径: {result.best_model_path}")
    print("=" * 70)