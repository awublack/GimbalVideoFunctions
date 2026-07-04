#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SIYI Gimbal Pro - Windows 打包工程生成器
适用于 Ubuntu 24.04 (无需 pip，仅使用 Python 标准库)
"""
import os
import zipfile
import sys

# 核心源码文件列表
CORE_FILES = [
    'siyi_gui_app.py',
    'siyi_sdk.py',
    'siyi_message.py',
    'crc16_python.py',
    'utils.py',
    'cameras.py',
    'stream.py'
]

def list_project_files(startpath):
    """遍历并打印当前项目结构"""
    print("\n" + "="*50)
    print("📂 当前项目文件结构 (Project Structure)")
    print("="*50)
    for root, dirs, files in os.walk(startpath):
        # 过滤掉隐藏目录和常见的构建/缓存目录
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['venv', 'env', 'build', 'dist', '__pycache__', 'recordings', 'screenshots']]
        level = root.replace(startpath, '').count(os.sep)
        indent = '│   ' * level
        print(f'{indent}├── {os.path.basename(root)}/')
        subindent = '│   ' * (level + 1)
        for f in files:
            if not f.startswith('.') and not f.endswith('.pyc'):
                print(f'{subindent}├── {f}')
    print("="*50 + "\n")

def create_requirements_txt():
    content = """PyQt5==5.15.11
opencv-python==4.10.0.84
numpy==1.26.4
imutils==0.5.4
"""
    with open('requirements.txt', 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已生成: requirements.txt")

def create_build_bat():
    # 使用 raw string 避免转义字符问题
    content = r"""@echo off
chcp 65001 >nul
title SIYI Gimbal Pro - Windows Build Tool
color 0A

echo ========================================
echo   SIYI Gimbal Pro Windows Build Script
echo ========================================
echo.

REM 检查 Python 是否安装
python --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo [错误] 未检测到 Python！
    echo 请先安装 Python 3.8+ (https://www.python.org/downloads/)
    echo 安装时务必勾选 "Add Python to PATH"！
    pause
    exit /b 1
)

echo [1/4] 检查并创建虚拟环境...
if not exist "venv" (
    python -m venv venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败！
        pause
        exit /b 1
    )
) else (
    echo 虚拟环境已存在，跳过创建。
)

echo [2/4] 激活虚拟环境并安装依赖...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pyinstaller

echo [3/4] 开始打包为 EXE (这可能需要几分钟)...
pyinstaller --noconfirm --windowed --name "SIYI_Gimbal_Pro" ^
    --hidden-import "cv2" ^
    --hidden-import "numpy" ^
    --hidden-import "PyQt5.QtCore" ^
    --hidden-import "PyQt5.QtGui" ^
    --hidden-import "PyQt5.QtWidgets" ^
    siyi_gui_app.py

if errorlevel 1 (
    color 0C
    echo [错误] 打包失败！请检查上方错误信息。
    pause
    exit /b 1
)

echo [4/4] 尝试修复 OpenCV RTSP 依赖 (FFmpeg DLL)...
set DLL_COPIED=0
for %%f in (venv\Lib\site-packages\cv2\opencv_videoio_ffmpeg*.dll) do (
    copy "%%f" "dist\SIYI_Gimbal_Pro\" >nul
    set DLL_COPIED=1
)
if "%DLL_COPIED%"=="1" (
    echo 已自动复制 OpenCV FFmpeg DLL 到发布目录。
) else (
    echo 未找到 OpenCV FFmpeg DLL，如果 RTSP 黑屏请手动从 cv2 目录复制。
)

color 0B
echo.
echo ========================================
echo   打包成功！ (Build Successful)
echo ========================================
echo   EXE 路径: dist\SIYI_Gimbal_Pro\SIYI_Gimbal_Pro.exe
echo.
echo   【分发说明】
echo   请将整个 dist\SIYI_Gimbal_Pro 文件夹打包成 ZIP 发送给用户。
echo   用户解压后双击 EXE 即可运行，无需安装 Python。
echo ========================================
pause
"""
    with open('build_windows.bat', 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已生成: build_windows.bat")

def create_readme():
    content = """SIYI Gimbal Pro - Windows 打包与运行指南
======================================

【环境要求】
1. Windows 10/11 64位系统。
2. 已安装 Python 3.8 或以上版本（https://www.python.org/downloads/）。
   ⚠️ 安装 Python 时，务必勾选底部的 "Add Python to PATH"！

【一键打包步骤】
1. 将本压缩包解压到 Windows 电脑的任意目录（路径不要有中文）。
2. 双击运行 `build_windows.bat`。
3. 脚本会自动创建虚拟环境、下载依赖（PyQt5, OpenCV等）并打包。
4. 等待命令行提示“打包成功”。

【如何分发给最终用户】
由于 PyInstaller 的机制，必须将 `dist\SIYI_Gimbal_Pro` 整个文件夹打包成 ZIP 发送给最终用户。
用户解压后，双击 `SIYI_Gimbal_Pro.exe` 即可直接运行，他们的电脑上不需要安装 Python。

【常见问题排查】
1. 杀毒软件拦截：首次运行 EXE 可能会被 Windows Defender 拦截，请选择“仍要运行”或将其加入白名单。
2. 视频流黑屏/404：如果连接成功但无画面，可能是 OpenCV 缺少 FFmpeg DLL。
   解决方法：找到 Python 安装目录下的 `Lib\site-packages\cv2\` 文件夹，
   将里面的 `opencv_videoio_ffmpeg4xx_64.dll` 复制到 `dist\SIYI_Gimbal_Pro\` 目录下。
3. 网络问题：确保运行 EXE 的电脑与 SIYI 云台相机在同一局域网（如 192.168.144.x 网段），且能互相 Ping 通。
"""
    with open('README_Windows.txt', 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已生成: README_Windows.txt")

def package_for_windows():
    zip_name = "SIYI_Gimbal_Pro_Windows_Build.zip"
    print(f"\n📦 正在生成 Windows 打包工程压缩包: {zip_name} ...")
    
    # 检查核心文件是否存在
    missing = [f for f in CORE_FILES if not os.path.exists(f)]
    if missing:
        print(f"⚠️ 警告: 以下核心文件缺失: {missing}")
        print("将仅打包当前存在的文件。")

    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # 1. 添加核心 Python 源码
        for f in CORE_FILES:
            if os.path.exists(f):
                zipf.write(f)
        
        # 2. 添加生成的辅助文件
        for f in ['requirements.txt', 'build_windows.bat', 'README_Windows.txt']:
            if os.path.exists(f):
                zipf.write(f)
                
    print(f"✅ 打包完成！")
    print(f"👉 请将 {zip_name} 拷贝到 Windows 机器上，解压后双击 build_windows.bat 即可。")

if __name__ == "__main__":
    print("🚀 SIYI Gimbal Pro - Windows 打包工程生成器")
    print("⚙️  仅使用 Python 标准库，无需 pip 安装任何依赖。")
    
    # 1. 打印文件树
    list_project_files('.')
    
    # 2. 生成依赖文件
    create_requirements_txt()
    
    # 3. 生成 Windows 构建脚本
    create_build_bat()
    
    # 4. 生成说明文档
    create_readme()
    
    # 5. 打包成 ZIP
    package_for_windows()
