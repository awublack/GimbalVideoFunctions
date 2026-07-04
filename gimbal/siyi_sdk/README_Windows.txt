SIYI Gimbal Pro - Windows 打包与运行指南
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
