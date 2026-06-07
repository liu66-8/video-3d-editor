#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Streamlit 应用启动入口 - PyInstaller 打包专用

当打包为 exe 后，此脚本作为 PyInstaller 的入口点，
负责正确引导 Streamlit 运行时并加载 app.py。
"""

import os
import sys
import socket


def _find_free_port(start: int = 8501, max_attempts: int = 20) -> int:
    """在 start~start+max_attempts 范围内查找可用端口。"""
    for port in range(start, start + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start  # fallback


def main() -> None:
    """Streamlit 应用主入口。"""
    # --- 确定 app.py 的路径 ---
    if getattr(sys, "frozen", False):
        # PyInstaller 打包后：sys._MEIPASS 是解压临时目录
        base_dir: str = sys._MEIPASS  # type: ignore[attr-defined]
    else:
        # 开发模式：脚本所在目录即项目根目录
        base_dir: str = os.path.dirname(os.path.abspath(__file__))

    app_path: str = os.path.join(base_dir, "app.py")

    if not os.path.exists(app_path):
        print(f"[错误] 找不到 app.py，期望路径: {app_path}")
        print("请确保 app.py 与可执行文件在同一目录，或重新打包。")
        input("按 Enter 退出...")
        sys.exit(1)

    # --- 查找可用端口 ---
    port: int = _find_free_port(8501)

    # --- 设置命令行参数 ---
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        # ★ 必须关闭开发模式，否则 server.port 参数会冲突
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--browser.serverAddress=localhost",
        "--browser.gatherUsageStats=false",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
        "--server.maxUploadSize=2048",
        # 禁用文件监视器（打包后不适用）
        "--server.fileWatcherType=none",
        # 使用全局状态，避免跨 session 状态丢失
        "--runner.fastReruns=false",
    ]

    # --- 启动 Streamlit ---
    try:
        from streamlit.web import cli as stcli
    except ImportError as e:
        print(f"[错误] 无法导入 Streamlit: {e}")
        print("请确保 Streamlit 已被 PyInstaller 正确打包。")
        input("按 Enter 退出...")
        sys.exit(1)

    print(f"[信息] 正在启动 三维可视化与智能编辑系统...")
    print(f"[信息] 浏览器打开后请访问: http://localhost:{port}")
    print(f"[信息] 按 Ctrl+C 可停止服务。")
    print("-" * 55)

    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
