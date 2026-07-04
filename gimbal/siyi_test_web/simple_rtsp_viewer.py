#!/usr/bin/env python3
"""
简易 RTSP 视频流查看器
用法：python3 simple_rtsp_viewer.py
可通过环境变量 RTSP_URL 指定流地址，默认为 rtsp://192.168.144.25:8554/main.264
按 q 键退出
"""

import cv2
import os
import sys

RTSP_URL = os.environ.get('RTSP_URL', 'rtsp://192.168.144.25:8554/main.264')

def main():
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"❌ 无法打开 RTSP 流: {RTSP_URL}")
        sys.exit(1)

    print(f"✅ 已连接到 {RTSP_URL}")
    print("按 q 键退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 读取帧失败，重试中...")
            continue

        # 可选：调整大小以适应屏幕
        frame = cv2.resize(frame, (960, 540))
        cv2.imshow('RTSP Viewer', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("程序已退出")

if __name__ == '__main__':
    main()
