#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PyInstaller packaging build script - Video-driven 3D Visualization System

Usage:
    python build_exe.py               # Full build
    python build_exe.py --no-install  # Skip PyInstaller install check
    python build_exe.py --spec-only   # Only validate spec file

Output:
    dist/Video3DEditor/Video3DEditor.exe
    release/Video3DEditor_vX.X.X.zip
"""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Fix Windows GBK console encoding for this script
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ================================================================
# Path constants
# ================================================================
ROOT_DIR    = Path(__file__).resolve().parent
SPEC_FILE   = ROOT_DIR / "Video3DEditor.spec"
BUILD_DIR   = ROOT_DIR / "build"
DIST_DIR    = ROOT_DIR / "dist"
EXE_PATH    = DIST_DIR / "Video3DEditor.exe"   # single-file output
RELEASE_DIR = ROOT_DIR / "release"
# Bundle directory for extra runtime files
BUNDLE_DIR  = DIST_DIR / "Video3DEditor_bundle"

VERSION = "1.0.0"


# ================================================================
# Utility functions
# ================================================================
def run_cmd(cmd: list, cwd=None,
            desc: str = "") -> tuple:
    """Execute command, return (success, stdout, stderr)."""
    cwd = Path(cwd) if cwd else ROOT_DIR
    label = desc or " ".join(str(x) for x in cmd[:4])
    print(f"  > {label} ...", end=" ", flush=True)

    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd),
            capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=3600,
        )
    except subprocess.TimeoutExpired:
        print("[TIMEOUT]")
        return False, "", "Command timed out (>1h)"
    except Exception as e:
        print(f"[FAIL] Exception: {e}")
        return False, "", str(e)

    if proc.returncode == 0:
        print("[OK]")
    else:
        print(f"[FAIL] (exit={proc.returncode})")
    return proc.returncode == 0, proc.stdout, proc.stderr


def section(title: str) -> None:
    """Print a section separator."""
    print(f"\n{'=' * 58}")
    print(f"  {title}")
    print(f"{'=' * 58}")


# ================================================================
# Build steps
# ================================================================
def check_python() -> bool:
    """Check Python environment."""
    section("0. Environment Check")
    print(f"  Python:     {sys.version}")
    print(f"  Executable: {sys.executable}")
    print(f"  Project:    {ROOT_DIR}")

    if not SPEC_FILE.exists():
        print(f"\n  [FAIL] Spec file not found: {SPEC_FILE}")
        return False
    return True


def install_pyinstaller() -> bool:
    """Ensure PyInstaller is installed."""
    try:
        import PyInstaller
        print(f"  PyInstaller {PyInstaller.__version__} (already installed)")
        return True
    except ImportError:
        print("  PyInstaller not installed, installing...")
        ok, _, err = run_cmd(
            [sys.executable, "-m", "pip", "install", "pyinstaller>=6.0.0"],
            desc="pip install pyinstaller"
        )
        if not ok:
            print(f"  [FAIL] Installation failed:\n{err}")
            return False
        return True


def clean_previous() -> None:
    """Clean up previous build artifacts."""
    section("1. Clean Old Builds")
    for p in [BUILD_DIR, DIST_DIR, RELEASE_DIR]:
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            print(f"  Deleted: {p}")
    for cache_dir in ROOT_DIR.glob("**/__pycache__"):
        shutil.rmtree(cache_dir, ignore_errors=True)
    for pyc in ROOT_DIR.glob("**/*.pyc"):
        pyc.unlink(missing_ok=True)
    print("  Cleanup complete")


def check_dependencies() -> None:
    """Check if critical dependencies are installed."""
    section("2. Dependency Check")
    critical = [
        "streamlit", "torch", "torchvision", "numpy", "scipy",
        "cv2", "PIL", "trimesh", "open3d", "plotly",
        "transformers", "sklearn", "yaml",
    ]
    missing = []
    for pkg in critical:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    optional = ["pycolmap", "nerfacc", "sam2", "timm", "einops"]
    opt_missing = []
    for pkg in optional:
        try:
            __import__(pkg)
        except ImportError:
            opt_missing.append(pkg)

    if missing:
        print(f"  [FAIL] Missing critical dependencies: {', '.join(missing)}")
        print(f"  Please run: pip install -r requirements.txt")
        sys.exit(1)

    print(f"  [OK] All critical dependencies ready")
    if opt_missing:
        print(f"  [WARN] Optional deps missing: {', '.join(opt_missing)}")
        print(f"    (Some features may be unavailable, but build will continue)")
    else:
        print(f"  [OK] All optional dependencies ready")


def run_pyinstaller() -> bool:
    """Run PyInstaller to build the exe."""
    section("3. PyInstaller Build")
    print("  (This may take 5-20 minutes, please wait...)")
    print()

    cmd = [
        sys.executable, "-m", "PyInstaller",
        str(SPEC_FILE),
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR),
        "--clean",
        "--noconfirm",
    ]

    ok, stdout, stderr = run_cmd(cmd, desc="PyInstaller")

    # Print important lines from stderr
    if stderr:
        important = [l for l in stderr.splitlines()
                     if any(k in l for k in ("ERROR", "WARNING", "WARN", "CRITICAL"))]
        for line in important[:30]:
            print(f"    {line}")

    if not ok:
        print(f"\n  [FAIL] PyInstaller build failed")
        print(f"  Full log in build directory")
        return False

    print(f"\n  [OK] PyInstaller build succeeded")
    return True


def copy_extra_files() -> None:
    """Bundle exe + extra files into a distributable folder."""
    section("4. Bundle Files")

    if not EXE_PATH.exists():
        print(f"  [FAIL] EXE not found: {EXE_PATH}")
        return

    # Create bundle directory and copy exe into it
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXE_PATH, BUNDLE_DIR / "Video3DEditor.exe")
    print(f"  [OK] Video3DEditor.exe -> bundle/")

    # Copy extra runtime files
    to_copy: list = [
        (ROOT_DIR / "config",   "config"),
        (ROOT_DIR / "scripts",  "scripts"),
        (ROOT_DIR / "assets",   "assets"),
        (ROOT_DIR / "README.md", "README.md"),
        (ROOT_DIR / "run_windows.bat", "Launch.bat"),
    ]

    for src, dst_name in to_copy:
        dst = BUNDLE_DIR / dst_name
        if not src.exists():
            print(f"  [WARN] Skip (not found): {src}")
            continue
        try:
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy2(src, dst)
            print(f"  [OK] {src.name} -> {dst_name}")
        except Exception as e:
            print(f"  [FAIL] Copy failed {src}: {e}")

    # Create runtime directories
    for d in ["outputs", "models/trained", "data"]:
        p = BUNDLE_DIR / d
        p.mkdir(parents=True, exist_ok=True)
        print(f"  [OK] Created directory: {d}/")


def create_release_package() -> Path | None:
    """Create distribution zip package from bundle directory."""
    section("5. Create Release Package")

    RELEASE_DIR.mkdir(exist_ok=True)
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"Video3DEditor_v{VERSION}_{now}"
    zip_path = RELEASE_DIR / zip_name

    try:
        shutil.make_archive(
            str(zip_path),
            "zip",
            str(BUNDLE_DIR),
        )
        print(f"  [OK] Release package: {zip_path}.zip")
        return zip_path
    except Exception as e:
        print(f"  [FAIL] Failed to create package: {e}")
        return None


def print_summary(success: bool) -> None:
    """Print build summary."""
    section("Build Summary")
    if not success:
        print("  Status: [FAIL]")
        print(f"  Build log in: {BUILD_DIR}")
        return

    exe_size_mb = 0
    if EXE_PATH.exists():
        exe_size_mb = EXE_PATH.stat().st_size / (1024 * 1024)

    bundle_size_mb = 0
    if BUNDLE_DIR.exists():
        total = sum(f.stat().st_size for f in BUNDLE_DIR.rglob("*") if f.is_file())
        bundle_size_mb = total / (1024 * 1024)

    print(f"  Status:        [OK] Success")
    print(f"  EXE file:      {EXE_PATH} ({exe_size_mb:.0f} MB)")
    print(f"  Bundle dir:    {BUNDLE_DIR} ({bundle_size_mb:.0f} MB)")
    print(f"  Release:       {RELEASE_DIR}")
    print()
    print("  How to use:")
    print(f"    Method 1: Double-click Video3DEditor.exe in dist/")
    print(f"    Method 2: Open {BUNDLE_DIR} and:")
    print(f"              - Double-click Video3DEditor.exe")
    print(f"              - Or double-click Launch.bat")
    print(f"    Browser opens at http://localhost:8501")
    print()
    print("  [WARN] Notes:")
    print("    - First run will download pretrained models (~2-4 GB)")
    print("    - NVIDIA GPU + CUDA recommended for best performance")
    print("    - Distribute the bundle folder or the release zip")


# ================================================================
# Entry point
# ================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package Video3DEditor into Windows EXE"
    )
    parser.add_argument("--no-install", action="store_true",
                        help="Skip PyInstaller installation check")
    parser.add_argument("--spec-only", action="store_true",
                        help="Only validate spec file, no build")
    parser.add_argument("--skip-clean", action="store_true",
                        help="Skip cleanup step")
    args = parser.parse_args()

    print("=" * 60)
    print("  Video3DEditor - PyInstaller Build")
    print(f"  Version: {VERSION}")
    print(f"  Time:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # --- Environment check ---
    if not check_python():
        sys.exit(1)

    if args.spec_only:
        print("\n  SPEC file ready: Video3DEditor.spec")
        print("  Manual build: pyinstaller Video3DEditor.spec --clean")
        return

    # --- Install PyInstaller ---
    if not args.no_install:
        if not install_pyinstaller():
            sys.exit(1)

    # --- Dependency check ---
    check_dependencies()

    # --- Clean ---
    clean_previous()

    # --- Build ---
    ok = run_pyinstaller()
    if not ok:
        print_summary(False)
        sys.exit(1)

    # --- Copy files ---
    copy_extra_files()

    # --- Release package ---
    create_release_package()

    # --- Done ---
    print_summary(True)


if __name__ == "__main__":
    main()
