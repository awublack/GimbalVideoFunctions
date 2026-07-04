@echo off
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
