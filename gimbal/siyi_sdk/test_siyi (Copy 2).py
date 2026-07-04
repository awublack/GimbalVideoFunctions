import cv2
import time
import sys
import os

# 确保当前目录在sys.path中
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

def main():
    # 1. 初始化SDK并连接云台相机
    print("Initializing SIYI SDK...")
    cam = SIYISDK(server_ip="192.168.144.25", port=37260, debug=False)
    
    if not cam.connect(maxWaitTime=5.0, maxRetries=3):
        print("Failed to connect to camera. Exiting.")
        sys.exit(1)
    
    print("Connected successfully!")
    cam_str = cam.getCameraTypeString()
    print(f"Camera Type: {cam_str}")
    print(f"Firmware Version: {cam.getFirmwareVersion()}")

    # 2. 初始化RTSP视频流
    rtsp_url = "rtsp://192.168.144.25:8554/main.264"
    print(f"Connecting to RTSP stream: {rtsp_url}")
    rtsp = SIYIRTSP(rtsp_url=rtsp_url, cam_name=cam_str, debug=False, use_udp=True)
    time.sleep(2) # 等待视频流缓冲

    # 3. 自动测试阶段
    print("\n--- Starting Auto Test ---")
    cam.requestCurrentZoomLevel()
    time.sleep(1)
    print(f"Current Zoom level: {cam.getCurrentZoomLevel()}")
    
    desired_zoom_level = 3.0
    print(f"Setting zoom level to {desired_zoom_level}...")
    cam.requestAbsoluteZoom(desired_zoom_level)
    time.sleep(3) 
    
    print("Moving gimbal to Yaw: 10, Pitch: -50...")
    cam.requestSetAngles(10.0, -50.0)
    time.sleep(2)
    
    print("Setting Follow Mode...")
    cam.requestFollowMode()
    time.sleep(1)
    
    print("Centering Gimbal...")
    cam.requestCenterGimbal()
    time.sleep(2)
    print("--- Auto Test Completed ---\n")

    # 4. 交互式键盘控制循环
    print("="*60)
    print("Entering interactive control mode.")
    print("⚠️ 重要：请用鼠标点击一下弹出的视频窗口，使其获得焦点！")
    print("Controls:")
    print("  [W/S]      : Pitch Up/Down (按住动，松开停)")
    print("  [A/D]      : Yaw Left/Right (按住动，松开停)")
    print("  [+ / -]    : Zoom In/Out    (按住动，松开停)")
    print("  [Space]    : EMERGENCY STOP (云台与变焦立即停止)")
    print("  [1/2/3]    : Follow / Lock / FPV Mode")
    print("  [C]        : Center Gimbal")
    print("  [Q]        : Quit")
    print("="*60)

    # 【核心修复】：引入按键状态保持与超时机制
    active_key = -1
    last_key_time = time.time()

    while True:
        frame = rtsp.getFrame()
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

        # 非阻塞读取键盘 (1ms)
        key = cv2.waitKey(1) & 0xFF
        
        # ================= 核心控制逻辑 =================
        
        # 1. 捕获按键并更新时间戳
        if key != 255:
            active_key = key
            last_key_time = time.time()
            char_repr = chr(key) if 32 <= key < 127 else 'Special'
            print(f"[Key Detected] ASCII: {key} | Char: {char_repr}")
            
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
            
        # 4. 单次触发的指令 (执行一次后立刻清除状态，防止重复发送)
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
            
        # 5. 【核心修复】超时停止机制：
        # 如果超过 0.15秒 没有收到任何按键事件，认为用户真正松开了按键
        if time.time() - last_key_time > 0.15 and active_key != -1:
            cam.requestGimbalSpeed(0, 0)
            cam.requestZoomHold()
            active_key = -1  # 清除状态，避免下一帧继续发送停止指令

    # 5. 清理资源并退出
    print("\nExiting...")
    cam.requestGimbalSpeed(0, 0)
    cam.requestZoomHold()
    rtsp.close()
    cam.disconnect()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
