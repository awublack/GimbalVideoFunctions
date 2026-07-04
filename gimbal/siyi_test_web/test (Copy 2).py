#!/usr/bin/env python3
"""
SIYI A8 Mini 人脸跟踪程序 - 慢速开环版
- 检测到人脸就朝人脸方向转动
- 上下和左右可分别调节速度
"""

import cv2
import numpy as np
import socket
import struct
import subprocess
import threading
import time
import os

# ==================== CRC16 表 ====================
CRC16_TABLE = [
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7,
    0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6,
    0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485,
    0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4,
    0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12,
    0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41,
    0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70,
    0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F,
    0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E,
    0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D,
    0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C,
    0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB,
    0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A,
    0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9,
    0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8,
    0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0
]

# ==================== 配置参数 ====================
CAMERA_IP = "192.168.144.25"
RTSP_URL = "rtsp://192.168.144.25:8554/main.264"
UDP_PORT = 37260
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480

# 开环控制参数
YAW_SPEED = 30           # 水平转动速度
PITCH_SPEED = 10         # 垂直转动速度
DEADZONE_X = 40          # 水平死区
DEADZONE_Y = 30          # 垂直死区

# ==================== 辅助函数 ====================
def find_haarcascade():
    possible_paths = [
        '/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
        '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
        '/usr/share/OpenCV/haarcascades/haarcascade_frontalface_default.xml',
        os.path.expanduser('~/.local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"[INFO] 找到 Haar Cascade: {path}")
            return path
    
    try:
        result = subprocess.run(
            ['find', '/', '-name', 'haarcascade_frontalface_default.xml', '-type', 'f'],
            capture_output=True, text=True, timeout=5
        )
        paths = result.stdout.strip().split('\n')
        if paths and paths[0]:
            print(f"[INFO] 找到 Haar Cascade: {paths[0]}")
            return paths[0]
    except:
        pass
    
    return None

def calculate_crc16(data):
    crc = 0
    for byte in data:
        tmp = ((crc >> 8) ^ byte) & 0xFF
        crc = ((crc << 8) ^ CRC16_TABLE[tmp]) & 0xFFFF
    return crc

def send_gimbal_command(yaw_speed, pitch_speed):
    yaw_speed = max(-100, min(100, yaw_speed))
    pitch_speed = max(-100, min(100, pitch_speed))
    
    stx = 0x6655
    ctrl = 0x00
    data_len = 0x0002
    seq = 0x0001
    cmd_id = 0x07
    
    data = struct.pack('<b b', yaw_speed, pitch_speed)
    header = struct.pack('<H B H H B', stx, ctrl, data_len, seq, cmd_id)
    packet = header + data
    crc = calculate_crc16(packet)
    packet += struct.pack('<H', crc)
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(packet, (CAMERA_IP, UDP_PORT))
        sock.close()
    except Exception as e:
        print(f"[SIYI] 发送错误: {e}")

# ==================== FFmpeg 视频读取器 ====================
class FFmpegReader:
    def __init__(self, rtsp_url, width=VIDEO_WIDTH, height=VIDEO_HEIGHT):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.thread = None
        
    def start(self):
        self.thread = threading.Thread(target=self._read_frames, daemon=True)
        self.thread.start()
        print(f"[FFmpeg] 开始读取视频流 {self.rtsp_url} ({self.width}x{self.height})")
        return self
    
    def _read_frames(self):
        cmd = [
            'ffmpeg',
            '-rtsp_transport', 'tcp',
            '-i', self.rtsp_url,
            '-f', 'image2pipe',
            '-pix_fmt', 'bgr24',
            '-vcodec', 'rawvideo',
            '-an',
            '-s', f'{self.width}x{self.height}',
            '-'
        ]
        
        while self.running:
            try:
                pipe = subprocess.Popen(
                    cmd, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.DEVNULL, 
                    bufsize=10**8
                )
                
                frame_size = self.width * self.height * 3
                
                while self.running:
                    raw_frame = pipe.stdout.read(frame_size)
                    if not raw_frame:
                        print("[FFmpeg] 流中断，重新连接...")
                        break
                    
                    frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                        (self.height, self.width, 3)
                    )
                    
                    with self.lock:
                        self.frame = frame
                        
            except Exception as e:
                print(f"[FFmpeg] 错误: {e}")
                time.sleep(1)
            finally:
                if 'pipe' in locals():
                    pipe.kill()
    
    def get_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

# ==================== 主程序 ====================
def main():
    yaw_speed = YAW_SPEED
    pitch_speed = PITCH_SPEED
    
    print("\n" + "="*60)
    print("SIYI A8 Mini 人脸跟踪程序 - 慢速开环版")
    print("="*60)
    print(f"相机: {CAMERA_IP}")
    print(f"RTSP: {RTSP_URL}")
    print(f"控制端口: {UDP_PORT}")
    print(f"水平速度: {yaw_speed}")
    print(f"垂直速度: {pitch_speed}")
    print(f"死区: {DEADZONE_X}x{DEADZONE_Y} 像素")
    print("-"*60)
    print("按键控制:")
    print("  Q - 退出")
    print("  +/- - 整体加减速")
    print("  [/] - 单独调节水平速度")
    print("  ;/' - 单独调节垂直速度")
    print("="*60 + "\n")
    
    cascade_path = find_haarcascade()
    if cascade_path is None:
        print("[ERROR] 找不到 Haar Cascade 文件!")
        exit(1)
    
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"[ERROR] 无法加载人脸检测器: {cascade_path}")
        exit(1)
    
    reader = FFmpegReader(RTSP_URL).start()
    time.sleep(2)
    
    last_sent = (None, None)
    frame_count = 0
    face_lost_count = 0
    
    cv2.namedWindow("Face Tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Face Tracking", VIDEO_WIDTH, VIDEO_HEIGHT)
    
    try:
        while True:
            frame = reader.get_frame()
            if frame is None:
                time.sleep(0.02)
                continue
            
            frame_count += 1
            height, width = frame.shape[:2]
            center_x = width // 2
            center_y = height // 2
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            # 绘制十字准心
            cv2.line(frame, (center_x - 30, center_y), (center_x + 30, center_y), (255, 255, 255), 1)
            cv2.line(frame, (center_x, center_y - 30), (center_x, center_y + 30), (255, 255, 255), 1)
            
            yaw_cmd = 0
            pitch_cmd = 0
            
            if len(faces) > 0:
                face_lost_count = 0
                largest = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = largest
                
                face_cx = x + w // 2
                face_cy = y + h // 2
                
                dx = face_cx - center_x
                dy = face_cy - center_y
                
                # 绘制人脸框
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(frame, (face_cx, face_cy), 5, (0, 0, 255), -1)
                cv2.line(frame, (center_x, center_y), (face_cx, face_cy), (255, 0, 0), 2)
                
                # 开环控制
                if abs(dx) > DEADZONE_X:
                    if dx < 0:
                        yaw_cmd = -yaw_speed
                    else:
                        yaw_cmd = yaw_speed
                
                if abs(dy) > DEADZONE_Y:
                    if dy < 0:
                        pitch_cmd = pitch_speed
                    else:
                        pitch_cmd = -pitch_speed
                
                # 显示信息
                status = "TRACKING" if (yaw_cmd != 0 or pitch_cmd != 0) else "CENTERED"
                cv2.putText(frame, f"Status: {status}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Offset: dx={dx:+3d} dy={dy:+3d}", (10, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"Cmd: yaw={yaw_cmd:+3d} pitch={pitch_cmd:+3d}", (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                if frame_count % 10 == 0:
                    print(f"[TRACK] dx={dx:+3d} dy={dy:+3d} | yaw={yaw_cmd:+3d} pitch={pitch_cmd:+3d} | {status}")
                
            else:
                face_lost_count += 1
                if face_lost_count > 5:
                    yaw_cmd = 0
                    pitch_cmd = 0
                
                cv2.putText(frame, "No face detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # 发送指令
            if (yaw_cmd, pitch_cmd) != last_sent:
                send_gimbal_command(yaw_cmd, pitch_cmd)
                last_sent = (yaw_cmd, pitch_cmd)
            
            # 显示速度信息
            cv2.putText(frame, f"Yaw:{yaw_speed} Pitch:{pitch_speed}", (10, height - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("Face Tracking", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('+') or key == ord('='):
                yaw_speed = min(100, yaw_speed + 2)
                pitch_speed = min(100, pitch_speed + 2)
                print(f"[INFO] Speed: Yaw={yaw_speed} Pitch={pitch_speed}")
            elif key == ord('-'):
                yaw_speed = max(2, yaw_speed - 2)
                pitch_speed = max(2, pitch_speed - 2)
                print(f"[INFO] Speed: Yaw={yaw_speed} Pitch={pitch_speed}")
            elif key == ord('['):
                yaw_speed = max(2, yaw_speed - 2)
                print(f"[INFO] Yaw speed: {yaw_speed}")
            elif key == ord(']'):
                yaw_speed = min(100, yaw_speed + 2)
                print(f"[INFO] Yaw speed: {yaw_speed}")
            elif key == ord(';'):
                pitch_speed = max(2, pitch_speed - 2)
                print(f"[INFO] Pitch speed: {pitch_speed}")
            elif key == ord("'"):
                pitch_speed = min(100, pitch_speed + 2)
                print(f"[INFO] Pitch speed: {pitch_speed}")
    
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        send_gimbal_command(0, 0)
        reader.stop()
        cv2.destroyAllWindows()
        print("[INFO] 程序已退出")

if __name__ == "__main__":
    main()
