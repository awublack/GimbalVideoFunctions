import cv2
import time
import sys
import os

# 【改进1】：净化终端日志，屏蔽 FFmpeg 和 Qt 的底层烦人警告
os.environ["OPENCV_FFMPEG_DEBUG"] = "0"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

# 确保当前目录在sys.path中
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

def find_working_rtsp_url(base_ip="192.168.144.25"):
    """
    【改进2】：智能探测 RTSP URL
    由于不同固件版本的 SIYI 相机 RTSP 路径可能不同，依次尝试常见路径，避免 404 错误。
    """
    # SIYI 相机常见的 RTSP 路径列表
    paths_to_try = [
        f"rtsp://{base_ip}:8554/main.264",
        f"rtsp://{base_ip}:8554/live.264",
        f"rtsp://{base_ip}:8554/video1",
        f"rtsp://{base_ip}:8554/stream.264"
    ]
    
    print("Probing RTSP URLs to find the correct stream path...")
    for url in paths_to_try:
        print(f"  -> Testing: {url} ...", end=" ")
        # 使用 OpenCV 快速探测，不启动底层接收线程
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            # 尝试读取一帧，确保流是真的有效
            ret, frame = cap.read()
            if ret:
                print("✅ Success!")
                cap.release()
                return url
        cap.release()
        print("❌ Failed")
        
    return None

def main():
    # 1. 初始化SDK并连接云台相机
    print("\n" + "="*60)
    print("Initializing SIYI SDK...")
    cam = SIYISDK(server_ip="192.168.144.25", port=37260, debug=False)
    
    if not cam.connect(maxWaitTime=5.0, maxRetries=3):
        print("❌ Failed to connect to camera. Exiting.")
        sys.exit(1)
    
    print("✅ Connected successfully!")
    cam_str = cam.getCameraTypeString()
    print(f"📷 Camera Type: {cam_str}")
    print(f"🔧 Firmware Version: {cam.getFirmwareVersion()}")

    # 2. 智能探测并初始化RTSP视频流
    rtsp_url = find_working_rtsp_url("192.168.144.25")
    if not rtsp_url:
        print("❌ Could not find any working RTSP URL. Please check camera network/stream settings.")
        cam.disconnect()
        sys.exit(1)

    print(f"\n📡 Connecting to RTSP stream: {rtsp_url}")
    # 注意：依然不要使用 setShowWindow(True)，以免 waitKey 冲突
    rtsp = SIYIRTSP(rtsp_url=rtsp_url, cam_name=cam_str, debug=False, use_udp=True)
    time.sleep(1.5) # 等待视频流缓冲

    # 3. 自动测试阶段
    print("\n--- Starting Auto Test ---")
    cam.requestCurrentZoomLevel()
    time.sleep(0.5)
    print(f"Current Zoom level: {cam.getCurrentZoomLevel()}")
    
    desired_zoom_level = 3.0
    print(f"Setting zoom level to {desired_zoom_level}...")
    cam.requestAbsoluteZoom(desired_zoom_level)
    time.sleep(2) 
    
    print("Moving gimbal to Yaw: 10, Pitch: -50...")
    cam.requestSetAngles(10.0, -50.0)
    time.sleep(1.5)
    
    print("Setting Follow Mode...")
    cam.requestFollowMode()
    time.sleep(0.5)
    
    print("Centering Gimbal...")
    cam.requestCenterGimbal()
    time.sleep(1.5)
    print("--- Auto Test Completed ---\n")

    # 4. 交互式键盘控制循环
    print("="*60)
    print("Entering interactive control mode.")
    print("⚠️  重要：请用鼠标点击一下弹出的视频窗口，使其获得焦点！")
    print("Controls:")
    print("  [W/S]      : Pitch Up/Down (按住动，松开停)")
    print("  [A/D]      : Yaw Left/Right (按住动，松开停)")
    print("  [+ / -]    : Zoom In/Out    (按住动，松开停)")
    print("  [Space]    : EMERGENCY STOP (云台与变焦立即停止)")
    print("  [1/2/3]    : Follow / Lock / FPV Mode")
    print("  [C]        : Center Gimbal")
    print("  [Q]        : Quit")
    print("="*60)

    # 核心控制变量
    active_key = -1
    last_key_time = time.time()

    while True:
        frame = rtsp.getFrame()
        
        # 【改进3】：处理视频流未就绪的情况
        if frame is not None:
            # 获取当前状态用于OSD显示
            yaw, pitch, roll = cam.getAttitude()
            zoom = cam.getCurrentZoomLevel()
            mode = cam.getMotionMode()
            mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(mode, "UNKNOWN")

            # 在图像上绘制状态信息
            cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "W/S:Pitch A/D:Yaw +/-:Zoom Space:Stop 1:Follow 2:Lock 3:FPV C:Center Q:Quit", 
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("SIYI Camera Test (Click here to control)", frame)
        else:
            # 如果还没拿到画面，创建一个黑屏提示
            black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(black_frame, "Waiting for video stream...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("SIYI Camera Test (Click here to control)", black_frame)

        # 非阻塞读取键盘 (1ms)
        key = cv2.waitKey(1) & 0xFF
        
        # ================= 核心控制逻辑 =================
        
        # 1. 捕获按键并更新时间戳
        if key != 255:
            active_key = key
            last_key_time = time.time()
            # 只在按下新键时打印，避免刷屏
            if key != active_key: 
                pass 
            
        # 2. 空格键急停 (立即清除 active_key)
        if active_key == ord(' '):
            cam.requestGimbalSpeed(0, 0)
            cam.requestZoomHold()
            active_key = -1
            continue

        # 3. 根据 active_key 持续发送运动/变焦指令
        if active_key == ord('w') or active_key == ord('W'):
            cam.requestGimbalSpeed(0, 30)   # Pitch Up
        elif active_key == ord('s') or active_key == ord('S'):
            cam.requestGimbalSpeed(0, -30)  # Pitch Down
        elif active_key == ord('a') or active_key == ord('A'):
            cam.requestGimbalSpeed(30, 0)   # Yaw Left
        elif active_key == ord('d') or active_key == ord('D'):
            cam.requestGimbalSpeed(-30, 0)  # Yaw Right
        elif active_key == ord('+') or active_key == ord('='):
            cam.requestZoomIn()
        elif active_key == ord('-') or active_key == ord('_'):
            cam.requestZoomOut()
            
        # 4. 单次触发的指令 (执行一次后立刻清除状态)
        elif active_key == ord('1'):
            cam.requestFollowMode()
            active_key = -1 
        elif active_key == ord('2'):
            cam.requestLockMode()
            active_key = -1
        elif active_key == ord('3'):
            cam.requestFPVMode()
            active_key = -1
        elif active_key == ord('c') or active_key == ord('C'):
            cam.requestCenterGimbal()
            active_key = -1
        elif active_key == ord('q') or active_key == ord('Q'):
            break
            
        # 5. 超时停止机制：超过 0.15秒 没按键，认为松开，发送停止指令
        if time.time() - last_key_time > 0.15 and active_key != -1:
            cam.requestGimbalSpeed(0, 0)
            cam.requestZoomHold()
            active_key = -1

    # 5. 清理资源并退出
    print("\nExiting...")
    cam.requestGimbalSpeed(0, 0)
    cam.requestZoomHold()
    rtsp.close()
    cam.disconnect()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import numpy as np # 用于生成黑屏提示帧
    main()
