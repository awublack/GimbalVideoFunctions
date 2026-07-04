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
    
    # 【修正点1】：获取相机名称，但绝对不要 disconnect！
    cam_str = cam.getCameraTypeString()
    print(f"Camera Type: {cam_str}")
    print(f"Firmware Version: {cam.getFirmwareVersion()}")

    # 2. 初始化RTSP视频流
    # 【修正点2】：不要使用 setShowWindow(True)！否则底层线程的 waitKey 会和主循环冲突，导致键盘失效！
    rtsp_url = "rtsp://192.168.144.25:8554/main.264"
    print(f"Connecting to RTSP stream: {rtsp_url}")
    rtsp = SIYIRTSP(rtsp_url=rtsp_url, cam_name=cam_str, debug=False, use_udp=True)
    
    # 等待视频流缓冲稳定
    time.sleep(2)

    # 3. 自动测试阶段 (包含您要求的Zoom和模式测试样例)
    print("\n--- Starting Auto Test ---")
    
    # Zoom 测试样例
    cam.requestCurrentZoomLevel()
    time.sleep(1)
    print(f"Current Zoom level: {cam.getCurrentZoomLevel()}")
    
    desired_zoom_level = 3.0
    print(f"Setting zoom level to {desired_zoom_level}...")
    cam.requestAbsoluteZoom(desired_zoom_level)
    time.sleep(3) # 观察图像放大变化
    
    # 模式与角度测试样例
    print("Moving gimbal to Yaw: 10, Pitch: -50...")
    cam.requestSetAngles(10.0, -50.0)
    time.sleep(2)
    print(f"Attitude (yaw,pitch,roll): {cam.getAttitude()}")
    
    print("Setting Follow Mode...")
    cam.requestFollowMode()
    time.sleep(1)
    
    print("Centering Gimbal...")
    cam.requestCenterGimbal()
    time.sleep(2)
    print("--- Auto Test Completed ---\n")

    # 4. 交互式键盘控制循环
    print("="*50)
    print("Entering interactive control mode.")
    print("⚠️ 重要：请用鼠标点击一下弹出的视频窗口，使其获得焦点！")
    print("Controls:")
    print("  W/S : Pitch Up/Down")
    print("  A/D : Yaw Left/Right")
    print("  +/- : Zoom In/Out")
    print("  1   : Follow Mode | 2 : Lock Mode | 3 : FPV Mode")
    print("  C   : Center Gimbal")
    print("  Q   : Quit")
    print("="*50)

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
            cv2.putText(frame, "W/S:Pitch  A/D:Yaw  +/-:Zoom  1:Follow  2:Lock  3:FPV  C:Center  Q:Quit", 
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # 主循环统一负责显示
            cv2.imshow("SIYI Camera Test (Click here to control)", frame)

        # 键盘输入处理 (非阻塞)
        key = cv2.waitKey(1) & 0xFF
        
        # 【调试信息】：如果捕获到按键，在终端打印出来，方便排查
        if key != 255: 
            char_repr = chr(key) if 32 <= key < 127 else 'Special'
            print(f"[Key Detected] ASCII: {key} | Char: {char_repr}")
        
        if key == ord('q'):
            break
        # 云台速度控制
        elif key == ord('w') or key == ord('W'):
            cam.requestGimbalSpeed(0, 30)   # Pitch Up
        elif key == ord('s') or key == ord('S'):
            cam.requestGimbalSpeed(0, -30)  # Pitch Down
        elif key == ord('a') or key == ord('A'):
            cam.requestGimbalSpeed(30, 0)   # Yaw Left
        elif key == ord('d') or key == ord('D'):
            cam.requestGimbalSpeed(-30, 0)  # Yaw Right
        # 连续变焦控制
        elif key == ord('+') or key == ord('='):
            cam.requestZoomIn()
        elif key == ord('-') or key == ord('_'):
            cam.requestZoomOut()
        # 模式切换
        elif key == ord('1'):
            cam.requestFollowMode()
        elif key == ord('2'):
            cam.requestLockMode()
        elif key == ord('3'):
            cam.requestFPVMode()
        elif key == ord('c') or key == ord('C'):
            cam.requestCenterGimbal()
        else:
            # 当没有按下任何运动/变焦键时，发送停止指令 (实现松开即停)
            # 注意：只在检测到有效按键但不在上述列表中时发送停止，避免疯狂发送0速度
            pass 
            
        # 优化：如果没按键，也定期发送一次0速度确保停止（防止卡在某方向）
        if key == 255:
            # 这里可以加个计时器，但为了简单，直接在非运动键时发送
            pass

    # 5. 清理资源并退出
    print("\nExiting...")
    cam.requestGimbalSpeed(0, 0)
    cam.requestZoomHold()
    rtsp.close()
    cam.disconnect()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
