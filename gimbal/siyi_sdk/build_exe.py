import os
import sys
import subprocess
import shutil
import re
from pkg_resources import parse_version

def run_command(cmd, env=None):
    print(f"\n>>> Executing: {cmd}")
    if env is None:
        env = os.environ.copy()
    # 使用 shell=True 以便在 Windows 下正确解析命令
    result = subprocess.run(cmd, shell=True, env=env)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed with return code {result.returncode}")
        sys.exit(1)

def main():
    print("="*50)
    print("SIYI Gimbal Pro - Windows EXE Build Tool")
    print("="*50)

    # 1. 强制清除可能导致 ProxyError 的代理环境变量
    print("\n[1/5] Clearing proxy environment variables...")
    for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
        if var in os.environ:
            del os.environ[var]
            print(f"Removed {var}")
    print("Proxy variables cleared successfully.")

    # 2. 创建或复用虚拟环境
    print("\n[2/5] Creating or reusing virtual environment...")
    venv_exists = os.path.exists("venv")
    if venv_exists:
        print("Virtual environment 'venv' already exists. Will reuse it and skip creation.")
    else:
        run_command(f'"{sys.executable}" -m venv venv')

    # 确定虚拟环境中的 python 和 pip 路径 (兼容 Windows)
    if os.name == 'nt': # Windows
        venv_python = os.path.join("venv", "Scripts", "python.exe")
        venv_pip = os.path.join("venv", "Scripts", "pip.exe")
        venv_pyinstaller = os.path.join("venv", "Scripts", "pyinstaller.exe")
    else:
        venv_python = os.path.join("venv", "bin", "python")
        venv_pip = os.path.join("venv", "bin", "pip")
        venv_pyinstaller = os.path.join("venv", "bin", "pyinstaller")

    # 3. 升级 pip 并按需安装依赖 (绕过 SSL 和代理问题)
    print("\n[3/5] Upgrading pip and installing dependencies if needed...")
    env = os.environ.copy()
    for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'PIP_PROXY', 'pip_proxy', 'PIP_INDEX_URL', 'pip_index_url', 'PIP_CONFIG_FILE', 'pip_config_file']:
        env.pop(var, None)
    env['PIP_NO_PROXY'] = '*'

    # 使用官方 PyPI 源升级 pip
    pip_cmd = f'"{venv_python}" -m pip install --upgrade pip --trusted-host pypi.org --trusted-host files.pythonhosted.org --proxy=""'
    run_command(pip_cmd, env=env)

    # 读取 requirements.txt
    reqs = []
    req_file = "requirements.txt"
    if os.path.exists(req_file):
        with open(req_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                reqs.append(line)
    else:
        reqs = ["PyQt5==5.15.11", "opencv-contrib-python==4.10.0.84", "numpy<2", "imutils==0.5.4"]

    # helper: parse requirement like 'name==1.2.3' or 'name<2'
    def parse_req(r):
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*([<>=!~]+)\s*(.+)$", r)
        if m:
            return m.group(1), m.group(2), m.group(3)
        # no operator, return full name
        return r, None, None

    to_install = []
    for r in reqs:
        name, op, ver = parse_req(r)
        # pip show returns non-zero if not installed
        result = subprocess.run(f'"{venv_python}" -m pip show {name}', shell=True, capture_output=True, env=env)
        if result.returncode != 0:
            to_install.append(r)
            continue
        if op and ver:
            # find installed version
            out = result.stdout.decode('utf-8', errors='ignore')
            installed_ver = None
            for line in out.splitlines():
                if line.startswith('Version:'):
                    installed_ver = line.split(':', 1)[1].strip()
                    break
            if installed_ver is None:
                to_install.append(r)
                continue
            try:
                iv = parse_version(installed_ver)
                vv = parse_version(ver)
                ok = True
                if op == '==':
                    ok = iv == vv
                elif op == '>=':
                    ok = iv >= vv
                elif op == '<=':
                    ok = iv <= vv
                elif op == '>':
                    ok = iv > vv
                elif op == '<':
                    ok = iv < vv
                else:
                    ok = True
                if not ok:
                    to_install.append(r)
            except Exception:
                to_install.append(r)

    # 确保 pyinstaller 已安装
    result = subprocess.run(f'"{venv_python}" -m pip show pyinstaller', shell=True, capture_output=True, env=env)
    if result.returncode != 0:
        to_install.append('pyinstaller')

    if to_install:
        install_cmd = f'"{venv_python}" -m pip install ' + ' '.join(to_install) + ' -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn --proxy=""'
        run_command(install_cmd, env=env)
    else:
        print('All requirements satisfied in virtual environment; skipping installation.')

    # 4. 执行 PyInstaller 打包
    print("\n[4/5] Building EXE with PyInstaller...")
    # 如果 dist 目录存在，先尝试删除，避免 PyInstaller 清理时因文件被占用导致失败
    dst_dir = os.path.join("dist", "SIYI_Gimbal_Pro")
    if os.path.exists(dst_dir):
        try:
            shutil.rmtree(dst_dir)
        except Exception as e:
            print(f"Could not remove existing dist folder: {e}")
            print("Make sure the running EXE is closed, then remove the folder manually.")
            sys.exit(1)
    pyinstaller_cmd = f'"{venv_pyinstaller}" --noconfirm --windowed --name "SIYI_Gimbal_Pro" --hidden-import=cv2 --hidden-import=numpy --hidden-import=PyQt5.QtCore --hidden-import=PyQt5.QtGui --hidden-import=PyQt5.QtWidgets siyi_gui_app.py'
    run_command(pyinstaller_cmd)

    # 5. 复制 FFmpeg DLL (解决 RTSP 黑屏问题)
    print("\n[5/5] Copying OpenCV FFmpeg DLL...")
    dll_copied = False
    cv2_path = os.path.join("venv", "Lib", "site-packages", "cv2")
        
    if os.path.exists(cv2_path):
        for file in os.listdir(cv2_path):
            if file.startswith("opencv_videoio_ffmpeg") and file.endswith(".dll"):
                src = os.path.join(cv2_path, file)
                dst_dir = os.path.join("dist", "SIYI_Gimbal_Pro")
                if os.path.exists(dst_dir):
                    dst = os.path.join(dst_dir, file)
                    shutil.copy(src, dst)
                    print(f"Copied {file} to dist folder.")
                    dll_copied = True
    if not dll_copied:
        print("Warning: FFmpeg DLL not found. If RTSP stream is black, copy it manually.")

    print("\n" + "="*50)
    print("BUILD SUCCESSFUL!")
    print(f"EXE Location: .\\dist\\SIYI_Gimbal_Pro\\SIYI_Gimbal_Pro.exe")
    print("="*50)

if __name__ == "__main__":
    main()
