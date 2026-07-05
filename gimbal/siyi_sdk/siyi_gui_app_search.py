# -*- coding: utf-8 -*-
"""
SIYI Gimbal Pro - 智能跟踪控制程序 (v1.3 - 丢失即重新初始化)
=============================================================
功能特性：
1. RTSP 帧队列丢弃旧帧，消除延迟累积
2. 实时 PID 调参面板（KP/KD/KI/死区/最大速度）
3. 右侧面板可滚动（垂直+水平），适应小屏幕
4. 断线自动重连（RTSP + SDK），增强鲁棒性
5. 实时 FPS 显示，便于性能监控
6. 动态死区（1.5%~4.5%），过渡平滑
7. 一键恢复默认 PID 参数，保存/加载用户参数
8. 日志带时间戳，方便排查问题
9. 快捷键：F1 帮助，R 重置跟踪器，P 暂停视频
10. 紧急停止时自动停止录制并清空指令
11. 积分项 (KI) 消除稳态误差，积分限幅防饱和
12. 动态速度上限，越靠近目标速度越小，防止过冲
13. 移除遮挡检测，状态仅 TRACKING / SEARCHING
14. 搜索时显示灰色虚线框 "LAST KNOWN"（保留但不再使用）
15. 【核心修改】跟踪丢失后立即用当前框重新初始化，不再搜索
"""

import sys
import os
import cv2
import numpy as np
import time
import threading
import json
from datetime import datetime
from collections import deque

# 【环境净化】
os.environ["OPENCV_FFMPEG_DEBUG"] = "0"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

def get_app_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))

APP_DIR = get_app_dir()

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QTextEdit, QGroupBox, QGridLayout,
                             QDoubleSpinBox, QComboBox, QLineEdit, QSpinBox, QAction, QMessageBox,
                             QSizePolicy, QCheckBox, QScrollArea)
from PyQt5.QtCore import QObject, pyqtSignal, Qt, QTimer, QRect, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

# ==========================================
# 0. 核心：目标指纹验证器（保留但不再用于搜索）
# ==========================================
class TargetVerifier:
    def __init__(self):
        self.hist = None
        self.bins = 30
        self.range = [0, 180]

    def extract_signature(self, frame, bbox):
        x, y, w, h = [int(v) for v in bbox]
        x, y = max(0, x), max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        if w <= 0 or h <= 0: return
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_roi], [0], None, [self.bins], self.range)
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        self.hist = hist

    def verify(self, frame, bbox):
        if self.hist is None: return 1.0
        x, y, w, h = [int(v) for v in bbox]
        x, y = max(0, x), max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        if w <= 0 or h <= 0: return 0.0
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_roi], [0], None, [self.bins], self.range)
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        distance = cv2.compareHist(self.hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        return 1.0 - distance

    # 搜索方法保留但不再调用
    def search_target_local(self, frame, prev_bbox, scale_factor=3.0):
        if self.hist is None: return None, 0.0
        x, y, w, h = [int(v) for v in prev_bbox]
        search_w = int(w * scale_factor)
        search_h = int(h * scale_factor)
        search_x = max(0, x - (search_w - w) // 2)
        search_y = max(0, y - (search_h - h) // 2)
        search_x = min(search_x, frame.shape[1] - search_w)
        search_y = min(search_y, frame.shape[0] - search_h)
        if search_w <= 0 or search_h <= 0: return None, 0.0
        roi = frame[search_y:search_y+search_h, search_x:search_x+search_w]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0], self.hist, self.range, 1)
        local_x = x - search_x
        local_y = y - search_y
        track_window = (local_x, local_y, w, h)
        ret, track_window = cv2.CamShift(backproj, track_window, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1))
        new_x, new_y, new_w, new_h = track_window
        new_bbox = (new_x + search_x, new_y + search_y, new_w, new_h)
        sim = self.verify(frame, new_bbox)
        if sim > 0.40:
            return new_bbox, sim
        return None, sim

# ==========================================
# 1. 自定义可交互的 QLabel
# ==========================================
class TrackingLabel(QLabel):
    clicked = pyqtSignal(int, int)
    roi_selected = pyqtSignal(int, int, int, int)
    drag_started = pyqtSignal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._start_pos = self._end_pos = None
        self._is_dragging = False
        self._drag_threshold = 5

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._start_pos = self._end_pos = event.pos()
            self._is_dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._start_pos and event.buttons() & Qt.LeftButton:
            self._end_pos = event.pos()
            dx, dy = self._end_pos.x() - self._start_pos.x(), self._end_pos.y() - self._start_pos.y()
            if not self._is_dragging and (abs(dx) > self._drag_threshold or abs(dy) > self._drag_threshold):
                self._is_dragging = True
                self.drag_started.emit()
            if self._is_dragging: self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._start_pos:
            self._end_pos = event.pos()
            if self._is_dragging:
                x1, y1 = min(self._start_pos.x(), self._end_pos.x()), min(self._start_pos.y(), self._end_pos.y())
                x2, y2 = max(self._start_pos.x(), self._end_pos.x()), max(self._start_pos.y(), self._end_pos.y())
                self.roi_selected.emit(x1, y1, x2 - x1, y2 - y1)
            else:
                self.clicked.emit(self._start_pos.x(), self._start_pos.y())
            self._start_pos = self._end_pos = None
            self._is_dragging = False
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._is_dragging and self._start_pos and self._end_pos:
            painter = QPainter(self)
            painter.setPen(QPen(Qt.green, 2, Qt.DashLine))
            painter.drawRect(QRect(self._start_pos, self._end_pos).normalized())

# ==========================================
# 2. 后端核心逻辑
# ==========================================
class CameraWorker(QObject):
    frame_signal = pyqtSignal(np.ndarray)
    status_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)
    tracking_lost_signal = pyqtSignal()
    connection_success_signal = pyqtSignal()
    connection_failed_signal = pyqtSignal()
    connection_disconnected_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.cam = None
        self.rtsp = None
        self._tracker = None
        self._tracking_mode = False
        self._tracker_bbox = None
        self._tracker_init_pending = False
        self._tracker_name = "Unknown"
        self._tracker_type = "CSRT"

        self._verifier = TargetVerifier()
        self._track_state = 'NORMAL'          # 仅用于显示，实际不进入SEARCHING
        self._last_good_bbox = None
        self._lost_frames = 0
        self._max_lost_frames = 150           # 保留但不再使用
        self._frame_count = 0
        self._is_first_control_frame = True

        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._smooth_yaw_speed = 0.0
        self._smooth_pitch_speed = 0.0

        # 积分项
        self._integral_x = 0.0
        self._integral_y = 0.0
        self.INTEGRAL_LIMIT = 0.5

        self._smooth_sim = 1.0

        self.is_image_flipped = False
        self._is_recording = False
        self._video_writer = None
        self._record_filename = ""

        # FPS 统计
        self._fps_counter = 0
        self._fps_timer = time.monotonic()
        self.current_fps = 0.0

        # 断线重连
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 3
        self._reconnect_timer = QTimer()
        self._reconnect_timer.setSingleShot(True)
        self._reconnect_timer.timeout.connect(self._attempt_reconnect)

        self._frame_timer = QTimer()
        self._frame_timer.timeout.connect(self.process_stream)
        self._status_timer = QTimer()
        self._status_timer.timeout.connect(self.update_status)

        # ---------- 性能优化 ----------
        self._use_resize_tracking = True
        self._tracking_resize_width = 640
        self._resize_scale = 1.0
        self._tracker_bbox_resized = None

        # 平台自适应
        if sys.platform == 'win32':
            self._tracker_type = "KCF"
            self._log_signal_emit("Windows 平台自动选用 KCF 跟踪器（轻量）")
        else:
            self._tracker_type = "CSRT"
            self._log_signal_emit("Linux 平台自动选用 CSRT 跟踪器（高精度）")

        # ---- PID 参数 ----
        # 平台默认值
        self.KP_YAW = 1.8
        self.KD_YAW = 0.6
        self.KI_YAW = 0.05
        self.KP_PITCH = 1.5
        self.KD_PITCH = 0.2
        self.KI_PITCH = 0.05
        if sys.platform == 'win32':
            self.KP_YAW = 1.5
            self.KD_YAW = 0.8
            self.KP_PITCH = 1.2
            self.KD_PITCH = 0.4
            self.KI_YAW = 0.03
            self.KI_PITCH = 0.03

        self.MAX_SPEED_YAW = 60
        self.MAX_SPEED_PITCH = 40
        self.DEADZONE_MIN = 0.015
        self.DEADZONE_MAX = 0.045
        self.AREA_RATIO_MIN = 0.02
        self.AREA_RATIO_MAX = 0.10
        self.SMOOTH_ALPHA = 0.5

        # 保存默认参数（用于恢复）
        self._default_params = {
            'KP_YAW': self.KP_YAW, 'KD_YAW': self.KD_YAW, 'KI_YAW': self.KI_YAW,
            'KP_PITCH': self.KP_PITCH, 'KD_PITCH': self.KD_PITCH, 'KI_PITCH': self.KI_PITCH,
            'MAX_SPEED_YAW': self.MAX_SPEED_YAW, 'MAX_SPEED_PITCH': self.MAX_SPEED_PITCH,
            'DEADZONE_MIN': self.DEADZONE_MIN, 'DEADZONE_MAX': self.DEADZONE_MAX
        }

        # 加载保存的用户参数
        self._load_params()

    # ---------- 参数保存 / 加载 ----------
    def save_params(self):
        params = {
            'KP_YAW': self.KP_YAW,
            'KD_YAW': self.KD_YAW,
            'KI_YAW': self.KI_YAW,
            'KP_PITCH': self.KP_PITCH,
            'KD_PITCH': self.KD_PITCH,
            'KI_PITCH': self.KI_PITCH,
            'MAX_SPEED_YAW': self.MAX_SPEED_YAW,
            'MAX_SPEED_PITCH': self.MAX_SPEED_PITCH,
            'DEADZONE_MIN': self.DEADZONE_MIN,
            'DEADZONE_MAX': self.DEADZONE_MAX
        }
        file_path = os.path.join(APP_DIR, 'pid_params.json')
        try:
            with open(file_path, 'w') as f:
                json.dump(params, f, indent=2)
            self.log_signal.emit(f"✅ PID parameters saved to {file_path}")
        except Exception as e:
            self.log_signal.emit(f"❌ Failed to save params: {e}")

    def _load_params(self):
        file_path = os.path.join(APP_DIR, 'pid_params.json')
        if not os.path.exists(file_path):
            return
        try:
            with open(file_path, 'r') as f:
                params = json.load(f)
            for key, val in params.items():
                if hasattr(self, key):
                    setattr(self, key, val)
            self.log_signal_emit(f"✅ Loaded PID params from {file_path}")
        except Exception as e:
            self.log_signal_emit(f"⚠️ Failed to load PID params: {e}")

    def _log_signal_emit(self, msg):
        if hasattr(self, 'log_signal'):
            self.log_signal.emit(msg)

    def start_timers(self):
        self._frame_timer.start(30)
        self._status_timer.start(200)

    def stop_timers(self):
        self._frame_timer.stop()
        self._status_timer.stop()

    def toggle_image_flip(self):
        self.is_image_flipped = not self.is_image_flipped
        state = "ON (180° Rotation & Axis Inversion)" if self.is_image_flipped else "OFF"
        self.log_signal.emit(f"🔄 Image Flip: {state}")

    def connect_and_start(self, ip, port, rtsp_url):
        self._ip = ip
        self._port = port
        self._rtsp_url = rtsp_url
        self._do_connect()

    def _do_connect(self):
        try:
            self.log_signal.emit("Cleaning up old connections...")
            if self._is_recording: self.stop_recording()
            if self._tracking_mode: self.stop_tracking()

            if self.rtsp:
                self.rtsp._stopped = True
                self.rtsp = None
            if self.cam:
                self.cam._stop = True
                try: self.cam._socket.close()
                except: pass
                self.cam = None

            self.log_signal.emit(f"Initializing SIYI SDK ({self._ip}:{self._port})...")
            self.cam = SIYISDK(server_ip=self._ip, port=self._port, debug=False)
            if not self.cam.connect(maxWaitTime=5.0, maxRetries=3):
                self.log_signal.emit("❌ Failed to connect to camera.")
                self.connection_failed_signal.emit()
                self._schedule_reconnect()
                return

            self.log_signal.emit("✅ Connected!")
            cam_str = self.cam.getCameraTypeString()
            self.log_signal.emit(f"📷 {cam_str} | FW: {self.cam.getFirmwareVersion()}")

            base = self._rtsp_url.split(':')[2].split('/')[0]
            paths = [
                self._rtsp_url,
                f"rtsp://{self._ip}:{base}/main.264",
                f"rtsp://{self._ip}:{base}/live.264",
                f"rtsp://{self._ip}:{base}/video1",
                f"rtsp://{self._ip}:{base}/stream.264"
            ]
            paths = list(dict.fromkeys(paths))

            self.rtsp = None
            for url in paths:
                self.log_signal.emit(f"Probing: {url} ...")
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    ret, _ = cap.read()
                    cap.release()
                    if ret:
                        self.log_signal.emit(f"✅ RTSP Found: {url}")
                        use_udp = False if sys.platform == 'win32' else True
                        self.rtsp = SIYIRTSP(rtsp_url=url, cam_name=cam_str, debug=False, use_udp=use_udp)
                        break

            if not self.rtsp:
                self.log_signal.emit("❌ No RTSP stream found.")
                self.connection_failed_signal.emit()
                self._schedule_reconnect()
                return

            self._reconnect_attempts = 0
            self._reconnect_timer.stop()
            time.sleep(1.0)
            self.log_signal.emit("✅ Ready. Drag to track.")
            self.connection_success_signal.emit()

        except Exception as e:
            self.log_signal.emit(f"❌ Fatal Error: {e}")
            self.connection_failed_signal.emit()
            self._schedule_reconnect()

    def _schedule_reconnect(self):
        if self._reconnect_attempts < self._max_reconnect_attempts:
            self._reconnect_attempts += 1
            delay = 3 * self._reconnect_attempts
            self.log_signal.emit(f"🔄 Reconnect attempt {self._reconnect_attempts} in {delay}s...")
            self._reconnect_timer.start(delay * 1000)
        else:
            self.log_signal.emit("❌ Max reconnect attempts reached. Please reconnect manually.")
            self.connection_disconnected_signal.emit()

    def _attempt_reconnect(self):
        if self.cam is None or not self.cam._connected:
            self.log_signal.emit("🔄 Attempting reconnect...")
            self._do_connect()
        else:
            self._reconnect_attempts = 0

    def disconnect_camera(self):
        self._reconnect_timer.stop()
        try:
            self.log_signal.emit("Disconnecting...")
            if self.rtsp:
                self.rtsp._stopped = True
                self.rtsp = None
            if self.cam:
                self.cam._stop = True
                try: self.cam._socket.close()
                except: pass
                self.cam = None
            self.log_signal.emit("✅ Disconnected.")
        except Exception as e:
            self.log_signal.emit(f"❌ Disconnect error: {e}")
        finally:
            self.connection_disconnected_signal.emit()

    def cleanup(self):
        self.stop_timers()
        self._reconnect_timer.stop()
        if self._is_recording: self.stop_recording()
        if self._tracking_mode: self.stop_tracking()
        if self.rtsp:
            self.rtsp._stopped = True
            self.rtsp = None
        if self.cam:
            self.cam._stop = True
            try: self.cam._socket.close()
            except: pass
            self.cam = None

    def set_tracker_type(self, tracker_type: str):
        clean_type = tracker_type.split(" ")[0].upper()
        if clean_type in ["CSRT", "KCF", "MOSSE"]:
            self._tracker_type = clean_type
            self.log_signal.emit(f"🔄 Tracker: {clean_type}")
            if self._tracking_mode and self._tracker_bbox:
                self._tracker_init_pending = True
                self._tracker = None

    def _create_tracker(self):
        t_type = self._tracker_type
        tracker, name = None, "Unknown"
        if t_type == "CSRT":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'): tracker, name = cv2.legacy.TrackerCSRT_create(), "CSRT"
            elif hasattr(cv2, 'TrackerCSRT_create'): tracker, name = cv2.TrackerCSRT_create(), "CSRT"
        elif t_type == "KCF":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'): tracker, name = cv2.legacy.TrackerKCF_create(), "KCF"
            elif hasattr(cv2, 'TrackerKCF_create'): tracker, name = cv2.TrackerKCF_create(), "KCF"
        elif t_type == "MOSSE":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerMOSSE_create'): tracker, name = cv2.legacy.TrackerMOSSE_create(), "MOSSE"
            elif hasattr(cv2, 'TrackerMOSSE_create'): tracker, name = cv2.TrackerMOSSE_create(), "MOSSE"
        if tracker is None:
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'): tracker, name = cv2.legacy.TrackerKCF_create(), "KCF(FB)"
            elif hasattr(cv2, 'TrackerKCF_create'): tracker, name = cv2.TrackerKCF_create(), "KCF(FB)"
        return tracker, name

    def init_tracker(self, x, y, w, h):
        self.log_signal.emit(f"🎯 Init Tracker: {x},{y},{w},{h}")
        self._tracker = None
        self._tracker_bbox = (x, y, w, h)
        self._last_good_bbox = self._tracker_bbox
        self._tracker_init_pending = True
        self._tracking_mode = True
        self._track_state = 'NORMAL'
        self._lost_frames = 0
        self._frame_count = 0
        self._is_first_control_frame = True
        self._current_search_loc = None

        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._smooth_yaw_speed = 0.0
        self._smooth_pitch_speed = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0

        self._smooth_sim = 1.0

        self.set_gimbal_speed(0, 0)

    def stop_tracking(self):
        self._tracking_mode = False
        self._tracker = None
        self._track_state = 'NORMAL'
        self._current_search_loc = None
        self._tracker_bbox = None
        self._last_good_bbox = None
        self._tracker_bbox_resized = None
        self.set_gimbal_speed(0, 0)
        self._integral_x = 0.0
        self._integral_y = 0.0
        self.log_signal.emit("⏹️ Tracking Stopped.")

    def reset_tracker(self):
        if self._tracking_mode and self._tracker_bbox is not None:
            self.log_signal.emit("🔄 Resetting tracker...")
            self._tracker_init_pending = True
            self._tracker = None
            self._lost_frames = 0
            self._track_state = 'NORMAL'
            self._integral_x = 0.0
            self._integral_y = 0.0
            self.log_signal.emit("✅ Tracker reset, re-initializing...")
        else:
            self.log_signal.emit("⚠️ No active tracker to reset.")

    def take_screenshot(self):
        if not self.rtsp: return
        frame = self._get_latest_frame()
        if frame is not None:
            if self.is_image_flipped:
                frame = cv2.flip(frame, -1)
            screenshot_dir = os.path.join(APP_DIR, "screenshots")
            os.makedirs(screenshot_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(screenshot_dir, f"screenshot_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            self.log_signal.emit(f"📸 Saved: {filename}")

    def start_recording(self):
        if not self.rtsp: return
        frame = self._get_latest_frame()
        if frame is not None:
            if self.is_image_flipped:
                frame = cv2.flip(frame, -1)
            recording_dir = os.path.join(APP_DIR, "recordings")
            os.makedirs(recording_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._record_filename = os.path.join(recording_dir, f"video_{timestamp}.mp4")
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._video_writer = cv2.VideoWriter(self._record_filename, fourcc, 20.0, (w, h))
            if not self._video_writer.isOpened():
                self._record_filename = self._record_filename.replace('.mp4', '.avi')
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                self._video_writer = cv2.VideoWriter(self._record_filename, fourcc, 20.0, (w, h))
            if self._video_writer.isOpened():
                self._is_recording = True
                self.log_signal.emit(f"🔴 Recording: {self._record_filename}")
            else:
                self.log_signal.emit("❌ Failed to start video writer.")
                self._video_writer = None

    def stop_recording(self):
        if self._video_writer:
            self._video_writer.release()
            self._video_writer = None
        self._is_recording = False
        self.log_signal.emit(f"⏹️ Stopped: {self._record_filename}")

    def _get_latest_frame(self):
        if not self.rtsp:
            return None
        last_frame = None
        for _ in range(10):
            frame = self.rtsp.getFrame()
            if frame is None:
                break
            last_frame = frame
        return last_frame

    # ================= 核心处理循环 =================
    def process_stream(self):
        if not self.cam or not self.rtsp:
            return
        if not self.cam._connected:
            self.log_signal.emit("⚠️ Camera disconnected, attempting reconnect...")
            self._schedule_reconnect()
            return

        frame = self._get_latest_frame()
        if frame is None:
            return

        # FPS 统计
        self._fps_counter += 1
        now = time.monotonic()
        if now - self._fps_timer >= 1.0:
            self.current_fps = self._fps_counter / (now - self._fps_timer)
            self._fps_counter = 0
            self._fps_timer = now

        if self.is_image_flipped:
            frame = cv2.flip(frame, -1)

        if self._is_recording and self._video_writer:
            self._video_writer.write(frame)

        just_initialized = False
        if self._tracking_mode:
            self._frame_count += 1

            if self._use_resize_tracking:
                h_orig, w_orig = frame.shape[:2]
                new_w = self._tracking_resize_width
                new_h = int(h_orig * new_w / w_orig)
                self._resize_scale = w_orig / new_w
                frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                frame_resized = frame
                self._resize_scale = 1.0

            if self._tracker_init_pending:
                self._tracker, self._tracker_name = self._create_tracker()
                if self._tracker:
                    if self._use_resize_tracking:
                        x0, y0, w0, h0 = self._tracker_bbox
                        scale = 1.0 / self._resize_scale
                        x_r = int(x0 * scale)
                        y_r = int(y0 * scale)
                        w_r = int(w0 * scale)
                        h_r = int(h0 * scale)
                        self._tracker_bbox_resized = (x_r, y_r, w_r, h_r)
                    else:
                        self._tracker_bbox_resized = self._tracker_bbox
                    self._tracker.init(frame_resized, self._tracker_bbox_resized)
                    self._verifier.extract_signature(frame, self._tracker_bbox)
                    self._tracker_init_pending = False
                    just_initialized = True
                    self.log_signal.emit(f"✅ {self._tracker_name} Init.")
                else:
                    self._tracking_mode = False
                    self.tracking_lost_signal.emit()

            if self._tracker and not just_initialized:
                success, bbox_resized = self._tracker.update(frame_resized)

                if success:
                    x_r, y_r, w_r, h_r = [int(v) for v in bbox_resized]
                    scale = self._resize_scale
                    x = int(x_r * scale)
                    y = int(y_r * scale)
                    w = int(w_r * scale)
                    h = int(h_r * scale)
                    bbox_orig = (x, y, w, h)
                else:
                    bbox_orig = self._tracker_bbox

                if self._frame_count % 2 == 0:
                    raw_sim = self._verifier.verify(frame, bbox_orig)
                    self._smooth_sim = 0.6 * self._smooth_sim + 0.4 * raw_sim
                is_similar = self._smooth_sim > 0.45

                # ---------- 核心逻辑：丢失后直接重新初始化 ----------
                if success and is_similar:
                    # 正常跟踪
                    if self._track_state != 'NORMAL':
                        self.log_signal.emit("✅ Target Re-acquired!")
                        self._track_state = 'NORMAL'
                        self._lost_frames = 0
                        self._is_first_control_frame = True
                        self._integral_x = 0.0
                        self._integral_y = 0.0
                        self._current_search_loc = None

                    self._tracker_bbox = bbox_orig
                    self._last_good_bbox = bbox_orig
                    self._tracker_bbox_resized = bbox_resized
                    self._control_gimbal(frame, bbox_orig)
                else:
                    # 丢失 -> 立即用当前框重新初始化（不再搜索）
                    if self._track_state != 'SEARCHING':
                        self.log_signal.emit("❌ Tracking Lost! Re-initializing with current bbox...")
                        self._track_state = 'SEARCHING'   # 短暂显示，实际立即恢复
                        self.set_gimbal_speed(0, 0)
                        self._integral_x = 0.0
                        self._integral_y = 0.0

                    # 强制重新初始化跟踪器（使用当前 _tracker_bbox）
                    bbox_to_use = self._tracker_bbox
                    if bbox_to_use is not None:
                        if self._use_resize_tracking:
                            scale = 1.0 / self._resize_scale
                            x_r = int(bbox_to_use[0] * scale)
                            y_r = int(bbox_to_use[1] * scale)
                            w_r = int(bbox_to_use[2] * scale)
                            h_r = int(bbox_to_use[3] * scale)
                            bbox_resized_new = (x_r, y_r, w_r, h_r)
                        else:
                            bbox_resized_new = bbox_to_use
                        # 重新创建跟踪器并初始化
                        new_tracker, new_name = self._create_tracker()
                        if new_tracker:
                            new_tracker.init(frame_resized, bbox_resized_new)
                            self._tracker = new_tracker
                            self._tracker_name = new_name
                            self._tracker_bbox_resized = bbox_resized_new
                            # 更新当前框
                            self._tracker_bbox = bbox_to_use
                            # 不更新 _last_good_bbox，保留原始最后正确位置
                            self._track_state = 'NORMAL'
                            self._lost_frames = 0
                            self._is_first_control_frame = True
                            self._current_search_loc = None
                            self._prev_error_x = 0.0
                            self._prev_error_y = 0.0
                            self._integral_x = 0.0
                            self._integral_y = 0.0
                            # 提取签名（可选，用于后续验证）
                            self._verifier.extract_signature(frame, self._tracker_bbox)
                            self.log_signal.emit("🔄 Tracker re-initialized with current bbox.")
                        else:
                            # 若创建失败，停止跟踪
                            self.log_signal.emit("❌ Failed to re-create tracker, stopping.")
                            self.stop_tracking()
                            self.tracking_lost_signal.emit()

        # ---- OSD 绘制 ----
        yaw, pitch, roll = self.cam.getAttitude()
        zoom = self.cam.getCurrentZoomLevel()
        mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(self.cam.getMotionMode(), "UNK")

        if self._track_state == 'NORMAL':
            status_text, color = "TRACKING", (0, 255, 0)
        elif self._track_state == 'SEARCHING':
            status_text, color = "RE-INITIALIZING...", (0, 0, 255)   # 实际上不会停留
        else:
            status_text, color = "IDLE", (128, 128, 128)

        tracker_info = f"{self._tracker_name}" if self._tracking_mode else "N/A"
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}  Tracker: {tracker_info}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f} | {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 绘制跟踪框（绿色表示跟踪中，红色仅短暂显示）
        if self._tracker_bbox and self._track_state != 'IDLE' and not just_initialized:
            x, y, w, h = [int(v) for v in self._tracker_bbox]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # 不再显示灰色虚线框（因为不再搜索）

        if self._is_recording:
            cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (frame.shape[1] - 80, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        self.frame_signal.emit(frame)

    # ================= 核心控制 (PID + 动态死区 + 积分 + 动态速度) =================
    def _control_gimbal(self, frame, bbox):
        frame_h, frame_w = frame.shape[:2]
        center_x, center_y = frame_w / 2, frame_h / 2
        x, y, w, h = bbox
        target_cx, target_cy = x + w / 2, y + h / 2

        error_x = target_cx - center_x
        error_y = target_cy - center_y

        nx = error_x / center_x
        ny = error_y / center_y

        if self._is_first_control_frame:
            dnx = 0.0
            dny = 0.0
            self._is_first_control_frame = False
        else:
            dnx = nx - self._prev_error_x
            dny = ny - self._prev_error_y
            dnx = max(-0.1, min(0.1, dnx))
            dny = max(-0.1, min(0.1, dny))

        self._prev_error_x = nx
        self._prev_error_y = ny

        # 动态死区
        area_ratio = (w * h) / (frame_w * frame_h)
        if area_ratio < self.AREA_RATIO_MIN:
            deadzone = self.DEADZONE_MIN
        elif area_ratio > self.AREA_RATIO_MAX:
            deadzone = self.DEADZONE_MAX
        else:
            t = (area_ratio - self.AREA_RATIO_MIN) / (self.AREA_RATIO_MAX - self.AREA_RATIO_MIN)
            deadzone = self.DEADZONE_MIN + t * (self.DEADZONE_MAX - self.DEADZONE_MIN)

        # 积分项
        if abs(nx) < deadzone:
            self._integral_x = 0.0
        else:
            self._integral_x += nx
            self._integral_x = max(-self.INTEGRAL_LIMIT, min(self.INTEGRAL_LIMIT, self._integral_x))

        if abs(ny) < deadzone:
            self._integral_y = 0.0
        else:
            self._integral_y += ny
            self._integral_y = max(-self.INTEGRAL_LIMIT, min(self.INTEGRAL_LIMIT, self._integral_y))

        # 动态速度上限
        def dynamic_scale(err_abs):
            return 0.2 + 0.8 * min(1.0, err_abs / 0.5)

        dyn_max_yaw = self.MAX_SPEED_YAW * dynamic_scale(abs(nx))
        dyn_max_pitch = self.MAX_SPEED_PITCH * dynamic_scale(abs(ny))

        # 计算 PID 输出
        if abs(nx) < deadzone:
            yaw_speed = 0.0
        else:
            p_yaw = self.KP_YAW * nx
            d_yaw = self.KD_YAW * dnx
            i_yaw = self.KI_YAW * self._integral_x
            yaw_speed = (p_yaw + d_yaw + i_yaw) * dyn_max_yaw

        if abs(ny) < deadzone:
            pitch_speed = 0.0
        else:
            p_pitch = -self.KP_PITCH * ny
            d_pitch = -self.KD_PITCH * dny
            i_pitch = -self.KI_PITCH * self._integral_y
            pitch_speed = (p_pitch + d_pitch + i_pitch) * dyn_max_pitch

        if self.is_image_flipped:
            yaw_speed = -yaw_speed
            pitch_speed = -pitch_speed

        yaw_speed = max(-dyn_max_yaw, min(dyn_max_yaw, yaw_speed))
        pitch_speed = max(-dyn_max_pitch, min(dyn_max_pitch, pitch_speed))

        self._smooth_yaw_speed = self.SMOOTH_ALPHA * yaw_speed + (1 - self.SMOOTH_ALPHA) * self._smooth_yaw_speed
        self._smooth_pitch_speed = self.SMOOTH_ALPHA * pitch_speed + (1 - self.SMOOTH_ALPHA) * self._smooth_pitch_speed

        final_yaw = int(self._smooth_yaw_speed)
        final_pitch = int(self._smooth_pitch_speed)

        if abs(final_yaw) < 2: final_yaw = 0
        if abs(final_pitch) < 2: final_pitch = 0

        self.set_gimbal_speed(final_yaw, final_pitch)

    def update_status(self):
        if not self.cam: return
        self.cam.requestCurrentZoomLevel()
        zoom = self.cam.getCurrentZoomLevel()
        if zoom <= 0: zoom = self.cam.getZoomLevel()

        self.status_signal.emit({
            "yaw": self.cam.getAttitude()[0],
            "pitch": self.cam.getAttitude()[1],
            "zoom": zoom,
            "mode": self.cam.getMotionMode(),
            "record": self.cam.getRecordingState(),
            "mount": self.cam.getMountingDirection()
        })

    def set_gimbal_speed(self, yaw, pitch):
        if self.cam: self.cam.requestGimbalSpeed(yaw, pitch)
    def set_zoom(self, d):
        if self.cam:
            if d == 1: self.cam.requestZoomIn()
            elif d == -1: self.cam.requestZoomOut()
            else: self.cam.requestZoomHold()
    def set_mode(self, m):
        if self.cam:
            if m == 0: self.cam.requestLockMode()
            elif m == 1: self.cam.requestFollowMode()
            elif m == 2: self.cam.requestFPVMode()
    def center_gimbal(self):
        if self.cam: self.cam.requestCenterGimbal()
    def set_angles(self, yaw, pitch):
        if self.cam:
            self.log_signal.emit(f"🎯 Angles: Yaw:{yaw}, Pitch:{pitch}")
            self.cam.requestSetAngles(yaw, pitch)
    def emergency_stop(self):
        if self.cam:
            self.cam.requestGimbalSpeed(0, 0)
            self.cam.requestZoomHold()
            self.stop_tracking()
            if self._is_recording:
                self.stop_recording()
            self.log_signal.emit("⚠️ EMERGENCY STOP (All actions halted)")

    def restore_default_params(self):
        """恢复 PID 参数到平台默认值"""
        for key, val in self._default_params.items():
            setattr(self, key, val)
        self.log_signal.emit("🔄 PID parameters restored to platform defaults.")

# ==========================================
# 3. 前端 UI（完全保持原样）
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Pro (v1.3 - 丢失即重新初始化)")
        self.resize(1200, 800)

        self._app_state = 'IDLE'
        self._freeze_video = False
        self._was_tracking_before_drag = False
        self._pixmap_w = self._pixmap_h = self._frame_w = self._frame_h = 0
        self._pause_video = False

        self.worker = CameraWorker()
        self.worker.frame_signal.connect(self.update_video_frame)
        self.worker.status_signal.connect(self.update_status_panel)
        self.worker.log_signal.connect(self.append_log)
        self.worker.tracking_lost_signal.connect(self.stop_tracking_all)
        self.worker.connection_success_signal.connect(self.on_connection_success)
        self.worker.connection_failed_signal.connect(self.on_connection_failed)
        self.worker.connection_disconnected_signal.connect(self.on_connection_disconnected)

        self.init_ui()
        self.video_label.setText("Configure settings and click Connect.")

    def init_ui(self):
        self.create_menus()

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ---- 左侧视频 ----
        self.video_label = TrackingLabel("Initializing...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; color: white; border: 2px solid #444;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.clicked.connect(self.on_label_clicked)
        self.video_label.roi_selected.connect(self.on_roi_selected)
        self.video_label.drag_started.connect(self.on_drag_started)
        main_layout.addWidget(self.video_label, stretch=3)

        # ---- 右侧面板 ----
        right_panel = QVBoxLayout()
        right_panel.setSpacing(5)

        # 连接设置
        conn_group = QGroupBox("Connection Settings")
        conn_layout = QVBoxLayout()
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("IP Address:"))
        self.ip_input = QLineEdit("192.168.144.25")
        self.ip_input.setMaximumWidth(130)
        row1.addWidget(self.ip_input)
        row1.addStretch()
        conn_layout.addLayout(row1)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Ctrl Port:"))
        self.port_input = QSpinBox(); self.port_input.setRange(1, 65535); self.port_input.setValue(37260)
        row2.addWidget(self.port_input)
        row2.addWidget(QLabel("RTSP Port:"))
        self.rtsp_port_input = QSpinBox(); self.rtsp_port_input.setRange(1, 65535); self.rtsp_port_input.setValue(8554)
        row2.addWidget(self.rtsp_port_input)
        row2.addStretch()
        conn_layout.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("RTSP Path:"))
        self.rtsp_path_combo = QComboBox()
        self.rtsp_path_combo.addItems(["main.264 (Default)", "live.264", "video1", "stream.264"])
        row3.addWidget(self.rtsp_path_combo, stretch=1)
        conn_layout.addLayout(row3)
        row4 = QHBoxLayout()
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
        row4.addWidget(self.btn_connect)
        conn_layout.addLayout(row4)
        conn_group.setLayout(conn_layout)
        right_panel.addWidget(conn_group)

        # 媒体与显示
        media_group = QGroupBox("Media & Display")
        media_layout = QHBoxLayout()
        self.btn_screenshot = QPushButton("📷 Screenshot")
        self.btn_record = QPushButton("🔴 Start Record")
        self.btn_record.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        self.btn_flip = QPushButton("🔄 Flip Image (180°)")
        self.btn_flip.setStyleSheet("background-color: #6c757d; color: white; font-weight: bold;")
        media_layout.addWidget(self.btn_screenshot)
        media_layout.addWidget(self.btn_record)
        media_layout.addWidget(self.btn_flip)
        media_group.setLayout(media_layout)
        right_panel.addWidget(media_group)

        # 性能选项
        opt_group = QGroupBox("Performance Options")
        opt_layout = QHBoxLayout()
        self.chk_resize = QCheckBox("Enable resize tracking (640p)")
        self.chk_resize.setChecked(self.worker._use_resize_tracking)
        self.chk_resize.toggled.connect(self.on_resize_toggle)
        opt_layout.addWidget(self.chk_resize)
        opt_group.setLayout(opt_layout)
        right_panel.addWidget(opt_group)

        # ===== PID 调参面板 =====
        pid_group = QGroupBox("PID Tuning (Real-time)")
        pid_group.setCheckable(True)
        pid_group.setChecked(True)
        pid_layout = QGridLayout()

        # 行0：Yaw KP
        pid_layout.addWidget(QLabel("Yaw KP:"), 0, 0)
        self.spin_kp_yaw = QDoubleSpinBox()
        self.spin_kp_yaw.setRange(0.0, 5.0)
        self.spin_kp_yaw.setSingleStep(0.1)
        self.spin_kp_yaw.setValue(self.worker.KP_YAW)
        self.spin_kp_yaw.valueChanged.connect(lambda v: setattr(self.worker, 'KP_YAW', v))
        pid_layout.addWidget(self.spin_kp_yaw, 0, 1)

        # 行1：Yaw KD
        pid_layout.addWidget(QLabel("Yaw KD:"), 1, 0)
        self.spin_kd_yaw = QDoubleSpinBox()
        self.spin_kd_yaw.setRange(0.0, 3.0)
        self.spin_kd_yaw.setSingleStep(0.1)
        self.spin_kd_yaw.setValue(self.worker.KD_YAW)
        self.spin_kd_yaw.valueChanged.connect(lambda v: setattr(self.worker, 'KD_YAW', v))
        pid_layout.addWidget(self.spin_kd_yaw, 1, 1)

        # 行2：Yaw KI
        pid_layout.addWidget(QLabel("Yaw KI:"), 2, 0)
        self.spin_ki_yaw = QDoubleSpinBox()
        self.spin_ki_yaw.setRange(0.0, 0.5)
        self.spin_ki_yaw.setSingleStep(0.01)
        self.spin_ki_yaw.setDecimals(3)
        self.spin_ki_yaw.setValue(self.worker.KI_YAW)
        self.spin_ki_yaw.valueChanged.connect(lambda v: setattr(self.worker, 'KI_YAW', v))
        pid_layout.addWidget(self.spin_ki_yaw, 2, 1)

        # 行3：Pitch KP
        pid_layout.addWidget(QLabel("Pitch KP:"), 3, 0)
        self.spin_kp_pitch = QDoubleSpinBox()
        self.spin_kp_pitch.setRange(0.0, 5.0)
        self.spin_kp_pitch.setSingleStep(0.1)
        self.spin_kp_pitch.setValue(self.worker.KP_PITCH)
        self.spin_kp_pitch.valueChanged.connect(lambda v: setattr(self.worker, 'KP_PITCH', v))
        pid_layout.addWidget(self.spin_kp_pitch, 3, 1)

        # 行4：Pitch KD
        pid_layout.addWidget(QLabel("Pitch KD:"), 4, 0)
        self.spin_kd_pitch = QDoubleSpinBox()
        self.spin_kd_pitch.setRange(0.0, 3.0)
        self.spin_kd_pitch.setSingleStep(0.1)
        self.spin_kd_pitch.setValue(self.worker.KD_PITCH)
        self.spin_kd_pitch.valueChanged.connect(lambda v: setattr(self.worker, 'KD_PITCH', v))
        pid_layout.addWidget(self.spin_kd_pitch, 4, 1)

        # 行5：Pitch KI
        pid_layout.addWidget(QLabel("Pitch KI:"), 5, 0)
        self.spin_ki_pitch = QDoubleSpinBox()
        self.spin_ki_pitch.setRange(0.0, 0.5)
        self.spin_ki_pitch.setSingleStep(0.01)
        self.spin_ki_pitch.setDecimals(3)
        self.spin_ki_pitch.setValue(self.worker.KI_PITCH)
        self.spin_ki_pitch.valueChanged.connect(lambda v: setattr(self.worker, 'KI_PITCH', v))
        pid_layout.addWidget(self.spin_ki_pitch, 5, 1)

        # 行6：Deadzone Min
        pid_layout.addWidget(QLabel("Deadzone Min:"), 6, 0)
        self.spin_dz_min = QDoubleSpinBox()
        self.spin_dz_min.setRange(0.0, 0.1)
        self.spin_dz_min.setSingleStep(0.005)
        self.spin_dz_min.setDecimals(3)
        self.spin_dz_min.setValue(self.worker.DEADZONE_MIN)
        self.spin_dz_min.valueChanged.connect(lambda v: setattr(self.worker, 'DEADZONE_MIN', v))
        pid_layout.addWidget(self.spin_dz_min, 6, 1)

        # 行7：Deadzone Max
        pid_layout.addWidget(QLabel("Deadzone Max:"), 7, 0)
        self.spin_dz_max = QDoubleSpinBox()
        self.spin_dz_max.setRange(0.0, 0.15)
        self.spin_dz_max.setSingleStep(0.005)
        self.spin_dz_max.setDecimals(3)
        self.spin_dz_max.setValue(self.worker.DEADZONE_MAX)
        self.spin_dz_max.valueChanged.connect(lambda v: setattr(self.worker, 'DEADZONE_MAX', v))
        pid_layout.addWidget(self.spin_dz_max, 7, 1)

        # 行8：Max Speed Yaw
        pid_layout.addWidget(QLabel("Max Yaw (°/s):"), 8, 0)
        self.spin_max_yaw = QSpinBox()
        self.spin_max_yaw.setRange(10, 120)
        self.spin_max_yaw.setSingleStep(5)
        self.spin_max_yaw.setValue(self.worker.MAX_SPEED_YAW)
        self.spin_max_yaw.valueChanged.connect(lambda v: setattr(self.worker, 'MAX_SPEED_YAW', v))
        pid_layout.addWidget(self.spin_max_yaw, 8, 1)

        # 行9：Max Speed Pitch
        pid_layout.addWidget(QLabel("Max Pitch (°/s):"), 9, 0)
        self.spin_max_pitch = QSpinBox()
        self.spin_max_pitch.setRange(10, 80)
        self.spin_max_pitch.setSingleStep(5)
        self.spin_max_pitch.setValue(self.worker.MAX_SPEED_PITCH)
        self.spin_max_pitch.valueChanged.connect(lambda v: setattr(self.worker, 'MAX_SPEED_PITCH', v))
        pid_layout.addWidget(self.spin_max_pitch, 9, 1)

        # 行10：恢复默认 + 保存参数
        btn_layout = QHBoxLayout()
        btn_restore = QPushButton("↺ Restore Defaults")
        btn_restore.clicked.connect(self.worker.restore_default_params)
        btn_restore.clicked.connect(self._sync_spinners_from_worker)
        btn_layout.addWidget(btn_restore)

        btn_save = QPushButton("💾 Save Parameters")
        btn_save.clicked.connect(self.worker.save_params)
        btn_layout.addWidget(btn_save)

        pid_layout.addLayout(btn_layout, 10, 0, 1, 2)

        pid_group.setLayout(pid_layout)
        right_panel.addWidget(pid_group)

        # 状态显示
        status_group = QGroupBox("Status & Gimbal Info")
        status_layout = QGridLayout()
        self.lbl_yaw, self.lbl_pitch, self.lbl_zoom, self.lbl_mode = QLabel("0.0"), QLabel("0.0"), QLabel("1.0x"), QLabel("UNK")
        self.lbl_record, self.lbl_mount = QLabel("OFF"), QLabel("Normal")
        self.lbl_fps = QLabel("0.0 FPS")

        status_layout.addWidget(QLabel("Yaw:"), 0, 0); status_layout.addWidget(self.lbl_yaw, 0, 1)
        status_layout.addWidget(QLabel("Pitch:"), 1, 0); status_layout.addWidget(self.lbl_pitch, 1, 1)
        status_layout.addWidget(QLabel("Zoom:"), 2, 0); status_layout.addWidget(self.lbl_zoom, 2, 1)
        status_layout.addWidget(QLabel("Mode:"), 3, 0); status_layout.addWidget(self.lbl_mode, 3, 1)
        status_layout.addWidget(QLabel("Record:"), 4, 0); status_layout.addWidget(self.lbl_record, 4, 1)
        status_layout.addWidget(QLabel("Mount:"), 5, 0); status_layout.addWidget(self.lbl_mount, 5, 1)
        status_layout.addWidget(QLabel("FPS:"), 6, 0); status_layout.addWidget(self.lbl_fps, 6, 1)
        status_group.setLayout(status_layout)
        right_panel.addWidget(status_group)

        # 模式切换
        mode_group = QGroupBox("Gimbal Mode")
        mode_layout = QHBoxLayout()
        self.btn_lock = QPushButton("Lock (1)")
        self.btn_follow = QPushButton("Follow (2)")
        self.btn_fpv = QPushButton("FPV (3)")
        self.btn_center = QPushButton("Center (C)")

        self.btn_lock.clicked.connect(lambda: self.worker.set_mode(0))
        self.btn_follow.clicked.connect(lambda: self.worker.set_mode(1))
        self.btn_fpv.clicked.connect(lambda: self.worker.set_mode(2))
        self.btn_center.clicked.connect(self.worker.center_gimbal)

        mode_layout.addWidget(self.btn_lock)
        mode_layout.addWidget(self.btn_follow)
        mode_layout.addWidget(self.btn_fpv)
        mode_layout.addWidget(self.btn_center)
        mode_group.setLayout(mode_layout)
        right_panel.addWidget(mode_group)

        # 跟踪控制
        ctrl_group = QGroupBox("Tracking")
        ctrl_layout = QHBoxLayout()
        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["CSRT (Recommended)", "KCF (Balanced)", "MOSSE (Fast)"])
        if sys.platform == 'win32':
            self.combo_tracker.setCurrentText("KCF (Balanced)")
        else:
            self.combo_tracker.setCurrentText("CSRT (Recommended)")
        self.combo_tracker.currentTextChanged.connect(self.worker.set_tracker_type)
        self.btn_track = QPushButton("Start Tracking (Drag)")
        self.btn_track.setMinimumHeight(40)
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
        ctrl_layout.addWidget(self.combo_tracker, 1)
        ctrl_layout.addWidget(self.btn_track, 1)
        ctrl_group.setLayout(ctrl_layout)
        right_panel.addWidget(ctrl_group)

        # 变焦与急停
        zoom_group = QGroupBox("Zoom & Safety")
        zoom_layout = QHBoxLayout()
        self.btn_zoom_in, self.btn_zoom_out = QPushButton("Zoom In (+)"), QPushButton("Zoom Out (-)")
        self.btn_estop = QPushButton("EMERGENCY STOP (Space)")
        self.btn_estop.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
        zoom_layout.addWidget(self.btn_zoom_in)
        zoom_layout.addWidget(self.btn_zoom_out)
        zoom_layout.addWidget(self.btn_estop)
        zoom_group.setLayout(zoom_layout)
        right_panel.addWidget(zoom_group)

        # 日志
        log_group = QGroupBox("Logs")
        log_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFixedHeight(120)
        self.txt_log.setStyleSheet("background-color: #2b2b2b; color: #00ff00; font-family: Consolas;")
        log_layout.addWidget(self.txt_log)
        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        # ---- 右侧滚动区域 ----
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(False)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        right_container = QWidget()
        right_container.setLayout(right_panel)
        right_container.setMinimumWidth(350)
        scroll_area.setWidget(right_container)
        main_layout.addWidget(scroll_area, stretch=1)

        # ---- 信号连接 ----
        self.btn_connect.clicked.connect(self.on_connect_btn_clicked)
        self.btn_screenshot.clicked.connect(self.on_screenshot_clicked)
        self.btn_record.clicked.connect(self.on_record_clicked)
        self.btn_track.clicked.connect(self.toggle_tracking_mode)
        self.btn_flip.clicked.connect(self.worker.toggle_image_flip)

        self.btn_zoom_in.pressed.connect(lambda: self.worker.set_zoom(1))
        self.btn_zoom_in.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_zoom_out.pressed.connect(lambda: self.worker.set_zoom(-1))
        self.btn_zoom_out.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_estop.clicked.connect(self.worker.emergency_stop)

        self._update_ui_for_state()

        # 加载参数后同步 UI 显示
        self._sync_spinners_from_worker()

        # 定期同步 FPS 显示
        self._fps_update_timer = QTimer()
        self._fps_update_timer.timeout.connect(self._update_fps_display)
        self._fps_update_timer.start(500)

    # ----- UI 辅助函数 -----
    def _sync_spinners_from_worker(self):
        self.spin_kp_yaw.setValue(self.worker.KP_YAW)
        self.spin_kd_yaw.setValue(self.worker.KD_YAW)
        self.spin_ki_yaw.setValue(self.worker.KI_YAW)
        self.spin_kp_pitch.setValue(self.worker.KP_PITCH)
        self.spin_kd_pitch.setValue(self.worker.KD_PITCH)
        self.spin_ki_pitch.setValue(self.worker.KI_PITCH)
        self.spin_dz_min.setValue(self.worker.DEADZONE_MIN)
        self.spin_dz_max.setValue(self.worker.DEADZONE_MAX)
        self.spin_max_yaw.setValue(self.worker.MAX_SPEED_YAW)
        self.spin_max_pitch.setValue(self.worker.MAX_SPEED_PITCH)

    def _update_fps_display(self):
        self.lbl_fps.setText(f"{self.worker.current_fps:.1f} FPS")

    def on_resize_toggle(self, checked):
        self.worker._use_resize_tracking = checked
        self.append_log(f"🔧 Resize tracking {'enabled' if checked else 'disabled'}")

    def append_log(self, msg):
        timestamp = datetime.now().strftime("[%H:%M:%S]")
        self.txt_log.append(f"{timestamp} {msg}")

    # ----- 键盘事件 -----
    def keyPressEvent(self, event):
        k = event.key()
        if k == Qt.Key_F11:
            self.showFullScreen() if not self.isFullScreen() else self.showNormal()
            return
        if k == Qt.Key_F1:
            self.show_usage_guide()
            return
        if k == Qt.Key_T:
            self.toggle_tracking_mode()
            return
        if k == Qt.Key_R:
            self.worker.reset_tracker()
            return
        if k == Qt.Key_P:
            self._pause_video = not self._pause_video
            self.append_log(f"⏸️ Video {'paused' if self._pause_video else 'resumed'}")
            return
        if k == Qt.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
            elif self._app_state != 'IDLE':
                self.stop_tracking_all()
            return
        if self._app_state != 'IDLE':
            return
        if k == Qt.Key_W:
            self.worker.set_gimbal_speed(0, 30)
        elif k == Qt.Key_S:
            self.worker.set_gimbal_speed(0, -30)
        elif k == Qt.Key_A:
            self.worker.set_gimbal_speed(30, 0)
        elif k == Qt.Key_D:
            self.worker.set_gimbal_speed(-30, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal]:
            self.worker.set_zoom(1)
        elif k in [Qt.Key_Minus, Qt.Key_Underscore]:
            self.worker.set_zoom(-1)
        elif k == Qt.Key_1:
            self.worker.set_mode(0)
        elif k == Qt.Key_2:
            self.worker.set_mode(1)
        elif k == Qt.Key_3:
            self.worker.set_mode(2)
        elif k == Qt.Key_C:
            self.worker.center_gimbal()
        elif k == Qt.Key_Space:
            self.worker.emergency_stop()

    def keyReleaseEvent(self, event):
        if self._app_state != 'IDLE':
            return
        k = event.key()
        if k in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]:
            self.worker.set_gimbal_speed(0, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]:
            self.worker.set_zoom(0)

    # ----- 视频显示 -----
    def update_video_frame(self, frame):
        if self._freeze_video or self._pause_video:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)
        self._pixmap_w, self._pixmap_h, self._frame_w, self._frame_h = pix.width(), pix.height(), w, h

    # ----- 菜单 -----
    def create_menus(self):
        menubar = self.menuBar()
        help_menu = menubar.addMenu('Help (帮助)')
        usage_action = QAction('Usage Guide (使用帮助)', self)
        usage_action.triggered.connect(self.show_usage_guide)
        help_menu.addAction(usage_action)
        protocol_action = QAction('Protocol Specs (协议说明)', self)
        protocol_action.triggered.connect(self.show_protocol_specs)
        help_menu.addAction(protocol_action)
        help_menu.addSeparator()
        contact_action = QAction('About / Contact (关于/联系)', self)
        contact_action.triggered.connect(self.show_contact_info)
        help_menu.addAction(contact_action)

    def show_usage_guide(self):
        msg = """<b>SIYI Gimbal Pro - 使用帮助 (丢失即重新初始化)</b><br><br>
        <b>鼠标操作：</b><br>
        - 左键拖拽：框选目标开始跟踪<br>
        - 左键单击：云台转向点击点<br><br>
        <b>键盘快捷键：</b><br>
        - W/A/S/D：手动控制云台<br>
        - +/-：变焦<br>
        - 1/2/3：切换 Lock/Follow/FPV 模式<br>
        - C：云台回中<br>
        - Space：急停（同时停止录像）<br>
        - ESC：停止跟踪 / 退出全屏<br>
        - R：重置跟踪器（若漂移）<br>
        - P：暂停/恢复视频显示<br>
        - F1：显示本帮助<br>
        - F11：全屏切换<br><br>
        <b>跟踪行为：</b><br>
        - 跟踪丢失后，立即用当前红色框重新初始化，继续跟踪（不再搜索）<br>
        - 因此跟踪框始终为绿色（或短暂红色），不会静止不动
        """
        QMessageBox.information(self, "使用帮助", msg)

    def show_protocol_specs(self):
        msg = """<b>SIYI 云台相机 SDK 协议说明</b><br><br>
        - 默认 IP：192.168.144.25<br>
        - 控制端口：37260<br>
        - RTSP 端口：8554<br><br>
        支持指令：速度控制、角度设置、变焦、模式切换等。
        """
        QMessageBox.information(self, "协议说明", msg)

    def show_contact_info(self):
        msg = """<b>SIYI Gimbal Pro</b>  v1.3 (丢失即重新初始化)<br>
        开发者：awublack@126.com<br>
        欢迎反馈问题或建议！
        """
        QMessageBox.information(self, "关于", msg)

    # ----- 连接相关 -----
    def on_connect_btn_clicked(self):
        if self.btn_connect.text() == "Connect":
            self.start_connection()
        else:
            self.start_disconnect()

    def start_connection(self):
        ip = self.ip_input.text()
        port = self.port_input.value()
        rtsp_port = self.rtsp_port_input.value()
        rtsp_path = self.rtsp_path_combo.currentText().split(" (")[0]
        rtsp_url = f"rtsp://{ip}:{rtsp_port}/{rtsp_path}"

        self.append_log(f"🔄 Connecting to {ip} (Ctrl:{port}, RTSP:{rtsp_url})...")
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("Connecting...")
        conn_thread = threading.Thread(target=self.worker.connect_and_start, args=(ip, port, rtsp_url), daemon=True)
        conn_thread.start()

    def start_disconnect(self):
        self.append_log("🔄 Disconnecting...")
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("Disconnecting...")
        disc_thread = threading.Thread(target=self.worker.disconnect_camera, daemon=True)
        disc_thread.start()

    def on_connection_success(self):
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("Disconnect")
        self.btn_connect.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")
        self.ip_input.setEnabled(False)
        self.port_input.setEnabled(False)
        self.rtsp_port_input.setEnabled(False)
        self.rtsp_path_combo.setEnabled(False)
        self.video_label.setText("")
        self.worker.start_timers()

    def on_connection_failed(self):
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("Connect")
        self.btn_connect.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
        self.video_label.setText("Connection Failed. Check settings or wait for auto-reconnect.")

    def on_connection_disconnected(self):
        self.worker.stop_timers()
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("Connect")
        self.btn_connect.setStyleSheet("background-color: #28a745; color: white; font-weight: bold;")
        self.ip_input.setEnabled(True)
        self.port_input.setEnabled(True)
        self.rtsp_port_input.setEnabled(True)
        self.rtsp_path_combo.setEnabled(True)
        self.video_label.setText("Disconnected. Modify settings and click Connect.")
        self.video_label.clear()

    def on_screenshot_clicked(self):
        if self.worker.rtsp:
            self.worker.take_screenshot()
        else:
            self.append_log("⚠️ Not connected.")

    def on_record_clicked(self):
        if self.worker.rtsp:
            if not self.worker._is_recording:
                self.worker.start_recording()
                if self.worker._is_recording:
                    self.btn_record.setText("⏹️ Stop Record")
                    self.btn_record.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")
            else:
                self.worker.stop_recording()
                self.btn_record.setText("🔴 Start Record")
                self.btn_record.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        else:
            self.append_log("⚠️ Not connected.")

    def update_status_panel(self, s):
        self.lbl_yaw.setText(f"{s['yaw']:.1f}°")
        self.lbl_pitch.setText(f"{s['pitch']:.1f}°")
        self.lbl_zoom.setText(f"{s['zoom']:.1f}x")
        self.lbl_mode.setText({0:"LOCK", 1:"FOLLOW", 2:"FPV"}.get(s['mode'], "UNK"))
        rec_state = s.get('record', 0)
        self.lbl_record.setText({0: "OFF", 1: "ON", 2: "No TF", 3: "Loss"}.get(rec_state, "UNK"))
        mount_dir = s.get('mount', 1)
        self.lbl_mount.setText({1: "Normal", 2: "Inverted"}.get(mount_dir, "UNK"))

    # ----- 跟踪状态切换 -----
    def _update_ui_for_state(self):
        if self._app_state == 'TRACKING':
            self.btn_track.setText("Stop Tracking (ESC)")
            self.btn_track.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
            self.video_label.setCursor(Qt.CrossCursor)
        else:
            self.btn_track.setText("Start Tracking (Drag on Video)")
            self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
            self.video_label.setCursor(Qt.ArrowCursor)

    def toggle_tracking_mode(self):
        if self._app_state != 'IDLE':
            self.stop_tracking_all()
        else:
            self.append_log("🖱️ Drag to select...")
        self.video_label.setCursor(Qt.CrossCursor)

    def stop_tracking_all(self):
        self._app_state = 'IDLE'
        self._freeze_video = False
        self.worker.stop_tracking()
        self._update_ui_for_state()

    # ----- 鼠标操作 -----
    def on_drag_started(self):
        self._was_tracking_before_drag = (self._app_state == 'TRACKING')
        self._freeze_video = True
        self._app_state = 'SELECTING'

    def on_roi_selected(self, x1, y1, w, h):
        self._freeze_video = False
        if self._was_tracking_before_drag:
            self.worker.stop_tracking()
            self.append_log("🔄 Interrupting old...")
        else:
            self.append_log("📸 ROI selected.")
        if self._pixmap_w == 0:
            return
        lw, lh = self.video_label.width(), self.video_label.height()
        ox, oy = (lw - self._pixmap_w)/2, (lh - self._pixmap_h)/2
        px1, py1 = max(0, x1-ox), max(0, y1-oy)
        px2, py2 = min(self._pixmap_w, px1+w), min(self._pixmap_h, py1+h)
        fx1, fy1 = int(px1*(self._frame_w/self._pixmap_w)), int(py1*(self._frame_h/self._pixmap_h))
        fx2, fy2 = int(px2*(self._frame_w/self._pixmap_w)), int(py2*(self._frame_h/self._pixmap_h))
        fw, fh = fx2-fx1, fy2-fy1
        if fw > 10 and fh > 10:
            self._app_state = 'TRACKING'
            self._update_ui_for_state()
            self.worker.init_tracker(fx1, fy1, fw, fh)
        else:
            self.append_log("⚠️ Too small.")
            self._app_state = 'IDLE'
            self._update_ui_for_state()

    def on_label_clicked(self, x, y):
        if self._app_state != 'IDLE' or self._pixmap_w == 0:
            return
        lw, lh = self.video_label.width(), self.video_label.height()
        ox, oy = (lw - self._pixmap_w)/2, (lh - self._pixmap_h)/2
        px, py = x-ox, y-oy
        if 0 <= px <= self._pixmap_w and 0 <= py <= self._pixmap_h:
            fx, fy = px*(self._frame_w/self._pixmap_w), py*(self._frame_h/self._pixmap_h)
            self.start_click_move(fx, fy)

    def start_click_move(self, cx, cy):
        W, H = self._frame_w, self._frame_h
        nx, ny = (cx - W/2)/(W/2), (cy - H/2)/(H/2)
        ys, ps = int(-nx*20), int(-ny*20)
        self.append_log(f"🖱️ Click: Yaw:{ys}, Pitch:{ps}")
        self._move_timer = QTimer()
        self._move_timer.timeout.connect(lambda: self._on_move_timer(ys, ps))
        self._move_steps = 30
        self._move_timer.start(50)

    def _on_move_timer(self, y, p):
        if self._move_steps > 0:
            self.worker.set_gimbal_speed(y, p)
            self._move_steps -= 1
        else:
            self.worker.set_gimbal_speed(0, 0)
            self._move_timer.stop()

    def closeEvent(self, event):
        self.worker.cleanup()
        event.accept()
        os._exit(0)

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    MainWindow().show()
    sys.exit(app.exec_())
