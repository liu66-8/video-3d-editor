
"""
基础测试模块
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np


def test_imports():
    """测试核心模块导入"""
    print("测试模块导入...")
    
    # 测试核心模块
    try:
        from modules import core
        from modules import training
        from modules import workflow
        print("✓ 模块导入成功")
        return True
    except Exception as e:
        print(f"✗ 模块导入失败: {e}")
        return False


def test_materials():
    """测试材质系统"""
    print("\n测试材质系统...")
    try:
        from modules.core import MATERIALS
        print(f"✓ 加载了 {len(MATERIALS)} 种材质")
        for name in MATERIALS:
            print(f"  - {name}")
        return True
    except Exception as e:
        print(f"✗ 材质系统测试失败: {e}")
        return False


def test_training_module():
    """测试训练模块"""
    print("\n测试训练模块...")
    try:
        from modules.training import CLASSES, TinyPointNet
        print(f"✓ ModelNet10 包含 {len(CLASSES)} 个类别")
        print(f"  类别: {', '.join(CLASSES)}")
        
        # 测试网络初始化
        model = TinyPointNet(num_classes=10)
        print("✓ TinyPointNet 网络初始化成功")
        
        # 测试前向传播
        import torch
        test_input = torch.randn(2, 512, 3)
        output = model(test_input)
        print(f"✓ 网络前向传播成功，输出形状: {output.shape}")
        
        return True
    except Exception as e:
        print(f"✗ 训练模块测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_workflow():
    """测试工作流模块"""
    print("\n测试工作流模块...")
    try:
        from modules.workflow import WorkflowResult, complete_workflow
        from modules.core import primitive_scene_mesh
        
        result = WorkflowResult(success=True, message="测试")
        print(f"✓ WorkflowResult 类可用")
        print(f"  - success: {result.success}")
        print(f"  - message: {result.message}")
        
        mesh = primitive_scene_mesh()
        print(f"✓ 创建原始场景成功")
        print(f"  - 顶点数: {len(mesh.vertices)}")
        print(f"  - 面数: {len(mesh.faces)}")
        
        return True
    except Exception as e:
        print(f"✗ 工作流测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("="*50)
    print("视频驱动三维可视化系统 - 基础测试")
    print("="*50)
    
    tests = [
        ("模块导入", test_imports),
        ("材质系统", test_materials),
        ("训练模块", test_training_module),
        ("工作流模块", test_workflow),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} 测试异常: {e}")
            results.append((name, False))
    
    print("\n" + "="*50)
    print("测试结果汇总:")
    print("="*50)
    
    passed = 0
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")
        if result:
            passed += 1
    
    print(f"\n总计: {passed}/{len(tests)} 测试通过")
    
    return passed == len(tests)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
