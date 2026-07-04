import sys
import os
import cv2
import numpy as np
import time
from collections import deque

# 【环境净化】
os.environ["OPENCV_FFMPEG_DEBUG"] = "0"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QTextEdit, QGroupBox, QGridLayout,
                             QDoubleSpinBox)
from PyQt5.QtCore import QObject, pyqtSignal, QThread, Qt, QTimer, QRect
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

# ==========================================
# 自定义可交互的 QLabel
# ==========================================
class TrackingLabel(QLabel):
    clicked = pyqtSignal(int, int)
    roi_selected = pyqtSignal(int, int, int, int)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._start_pos = None
        self._end_pos = None
        self._is_selecting = False
        
    def set_selecting_mode(self, enabled):
        self._is_selecting = enabled
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        if not enabled:
            self._start_pos = None
            self._end_pos = None
            self.update()
        
    def mousePressEvent(self, event):
        if self._is_selecting and event.button() == Qt.LeftButton:
            self._start_pos = event.pos()
            self._end_pos = event.pos()
            self.update()
        elif not self._is_selecting and event.button() == Qt.LeftButton:
            self.clicked.emit(event.x(), event.y())
        super().mousePressEvent(event)
        
    def mouseMoveEvent(self, event):
        if self._is_selecting and self._start_pos is not None:
            self._end_pos = event.pos()
            self.update()
        super().mouseMoveEvent(event)
        
    def mouseReleaseEvent(self, event):
        if self._is_selecting and event.button() == Qt.LeftButton and self._start_pos is not None:
            self._end_pos = event.pos()
            self._is_selecting = False
            self.setCursor(Qt.ArrowCursor)
            
            x1 = min(self._start_pos.x(), self._end_pos.x())
            y1 = min(self._start_pos.y(), self._end_pos.y())
            x2 = max(self._start_pos.x(), self._end_pos.x())
            y2 = max(self._start_pos.y(), self._end_pos.y())
            
            self.roi_selected.emit(x1, y1, x2 - x1, y2 - y1)
            self._start_pos = None
            self._end_pos = None
            self.update()
        super().mouseReleaseEvent(event)
        
    def paintEvent(self, event):
        super().paintEvent(event)
        if self._is_selecting and self._start_pos and self._end_pos:
            painter = QPainter(self)
            painter.setPen(QPen(Qt.green, 2, Qt.DashLine))
            rect = QRect(self._start_pos, self._end_pos).normalized()
            painter.drawRect(rect)

# ==========================================
# 后端：相机控制与动态目标跟踪 (优化版)
# ==========================================
class CameraWorker(QObject):
    frame_signal = pyqtSignal(np.ndarray)
    status_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)
    init_finished_signal = pyqtSignal(bool)
    tracking_lost_signal = pyqtSignal()

    def __init__(self, ip="192.168.144.25", port=37260):
        super().__init__()
        self.ip = ip
        self.port = port
        self.cam = None
        self.rtsp = None
        self.is_running = False
        
        self._tracker = None
        self._tracking_mode = False
        self._tracker_bbox = None
        self._tracker_init_pending = False
        
        # 动态跟踪控制变量
        self._target_history = deque(maxlen=3) # 记录最近3帧的目标中心，用于速度预测
        self._frame_times = deque(maxlen=3)
        self._last_cmd_time = 0

    def init_camera(self):
        self.log_signal.emit("Initializing SIYI SDK...")
        self.cam = SIYISDK(server_ip=self.ip, port=self.port, debug=False)
        
        if not self.cam.connect(maxWaitTime=5.0, maxRetries=3):
            self.log_signal.emit("❌ Failed to connect to camera.")
            self.init_finished_signal.emit(False)
            return

        self.log_signal.emit("✅ Connected successfully!")
        cam_str = self.cam.getCameraTypeString()
        self.log_signal.emit(f"📷 Camera: {cam_str} | FW: {self.cam.getFirmwareVersion()}")

        paths_to_try = [
            f"rtsp://{self.ip}:8554/main.264",
            f"rtsp://{self.ip}:8554/live.264",
            f"rtsp://{self.ip}:8554/video1",
            f"rtsp://{self.ip}:8554/stream.264"
        ]
        
        for url in paths_to_try:
            self.log_signal.emit(f"Probing RTSP: {url} ...")
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    self.log_signal.emit(f"✅ RTSP Found: {url}")
                    self.rtsp = SIYIRTSP(rtsp_url=url, cam_name=cam_str, debug=False, use_udp=True)
                    break
        
        if not self.rtsp:
            self.log_signal.emit("❌ Could not find working RTSP URL.")
            self.init_finished_signal.emit(False)
            return

        time.sleep(1.0)
        self.is_running = True
        self.init_finished_signal.emit(True)

    def _create_tracker(self):
        """优先使用 CSRT (抗尺度/旋转能力强)，回退到 KCF/MOSSE"""
        try:
            if hasattr(cv2, 'TrackerCSRT_create'): return cv2.TrackerCSRT_create()
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'): return cv2.legacy.TrackerCSRT_create()
        except: pass
        try:
            if hasattr(cv2, 'TrackerKCF_create'): return cv2.TrackerKCF_create()
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'): return cv2.legacy.TrackerKCF_create()
        except: pass
        try:
            if hasattr(cv2, 'TrackerMOSSE_create'): return cv2.TrackerMOSSE_create()
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerMOSSE_create'): return cv2.legacy.TrackerMOSSE_create()
        except: pass
        return None

    def init_tracker(self, x, y, w, h):
        self.log_signal.emit(f"🎯 Initializing Tracker at ({x}, {y}, {w}, {h})")
        self._tracker_bbox = (x, y, w, h)
        self._tracker_init_pending = True
        self._tracking_mode = True
        self._target_history.clear()
        self._frame_times.clear()

    def stop_tracking(self):
        self._tracking_mode = False
        self._tracker = None
        self.set_gimbal_speed(0, 0)
        self.log_signal.emit("⏹️ Tracking Stopped.")

    def process_stream(self):
        if not self.is_running or not self.rtsp:
            return
            
        frame = self.rtsp.getFrame()
        if frame is not None:
            frame = cv2.flip(frame, 0)
            frame_h, frame_w = frame.shape[:2]
            center_x, center_y = frame_w / 2, frame_h / 2
            now = time.time()
            
            if self._tracking_mode:
                if self._tracker_init_pending:
                    self._tracker = self._create_tracker()
                    if self._tracker:
                        self._tracker.init(frame, self._tracker_bbox)
                        self._tracker_init_pending = False
                        self.log_signal.emit("✅ Tracker Initialized. Dynamic Follow ON.")
                    else:
                        self.log_signal.emit("❌ Tracker init failed.")
                        self._tracking_mode = False
                        self.tracking_lost_signal.emit()
                        
                if self._tracking_mode and self._tracker:
                    success, bbox = self._tracker.update(frame)
                    if success:
                        self._tracker_bbox = bbox
                        x, y, w, h = [int(v) for v in bbox]
                        target_cx = x + w / 2
                        target_cy = y + h / 2
                        
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, "CSRT/KCF Tracking", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # ================= 动态响应控制算法 =================
                        # 1. 记录历史用于速度预测
                        self._target_history.append((target_cx, target_cy))
                        self._frame_times.append(now)
                        
                        # 2. 计算归一化位置偏差 [-1, 1]
                        nx = (target_cx - center_x) / center_x
                        ny = (target_cy - center_y) / center_y
                        
                        # 3. 计算目标运动速度 (像素/秒) -> 归一化速度
                        vx, vy = 0.0, 0.0
                        if len(self._target_history) >= 2 and len(self._frame_times) >= 2:
                            dt = self._frame_times[-1] - self._frame_times[-2]
                            if dt > 0.001:
                                vx = (self._target_history[-1][0] - self._target_history[-2][0]) / dt
                                vy = (self._target_history[-1][1] - self._target_history[-2][1]) / dt
                                # 归一化到帧尺寸
                                vx /= frame_w
                                vy /= frame_h
                        
                        # 4. 非线性增益 + 速度前馈
                        DEADZONE = 0.04
                        BASE_SPEED = 40
                        MAX_SPEED = 80
                        FF_GAIN = 0.6 # 前馈系数
                        
                        # 位置控制项 (P-Control)
                        err_yaw = 0.0 if abs(nx) < DEADZONE else nx * BASE_SPEED * (1 + 1.5 * abs(nx))
                        err_pitch = 0.0 if abs(ny) < DEADZONE else ny * BASE_SPEED * (1 + 1.5 * abs(ny))
                        
                        # 速度前馈项 (FF-Control)：目标往哪跑，云台提前加速
                        ff_yaw = -vx * FF_GAIN * MAX_SPEED # SDK Yaw方向与图像X相反
                        ff_pitch = -vy * FF_GAIN * MAX_SPEED
                        
                        # 叠加并限制
                        cmd_yaw = max(-MAX_SPEED, min(MAX_SPEED, int(err_yaw + ff_yaw)))
                        cmd_pitch = max(-MAX_SPEED, min(MAX_SPEED, int(err_pitch + ff_pitch)))
                        
                        # 5. 限制发送频率 (避免UDP塞满，保持 20Hz 控制)
                        if now - self._last_cmd_time >= 0.05:
                            self.set_gimbal_speed(cmd_yaw, cmd_pitch)
                            self._last_cmd_time = now
                            
                    else:
                        self.log_signal.emit("❌ Tracking Lost! Re-select target.")
                        self.stop_tracking()
                        self.tracking_lost_signal.emit()

            # 绘制 OSD
            yaw, pitch, roll = self.cam.getAttitude()
            zoom = self.cam.getCurrentZoomLevel()
            mode = self.cam.getMotionMode()
            mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(mode, "UNKNOWN")
            
            track_status = "TRACKING" if self._tracking_mode else "IDLE"
            color = (0, 0, 255) if self._tracking_mode else (0, 255, 0)
            cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f} | {track_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            self.frame_signal.emit(frame)

    def update_status(self):
        if not self.cam: return
        self.cam.requestCurrentZoomLevel()
        zoom = self.cam.getCurrentZoomLevel()
        if zoom <= 0: zoom = self.cam.getZoomLevel()

        status = {
            "yaw": self.cam.getAttitude()[0],
            "pitch": self.cam.getAttitude()[1],
            "zoom": zoom,
            "mode": self.cam.getMotionMode(),
        }
        self.status_signal.emit(status)

    def set_gimbal_speed(self, yaw, pitch):
        if self.cam: self.cam.requestGimbalSpeed(yaw, pitch)

    def set_zoom(self, direction):
        if self.cam:
            if direction == 1: self.cam.requestZoomIn()
            elif direction == -1: self.cam.requestZoomOut()
            else: self.cam.requestZoomHold()

    def set_mode(self, mode):
        if self.cam:
            if mode == 1: self.cam.requestFollowMode()
            elif mode == 2: self.cam.requestLockMode()
            elif mode == 3: self.cam.requestFPVMode()

    def center_gimbal(self):
        if self.cam: self.cam.requestCenterGimbal()

    def set_angles(self, yaw, pitch):
        if self.cam:
            self.log_signal.emit(f"🎯 Setting Angles -> Yaw: {yaw}°, Pitch: {pitch}°")
            self.cam.requestSetAngles(yaw, pitch)

    def emergency_stop(self):
        if self.cam:
            self.cam.requestGimbalSpeed(0, 0)
            self.cam.requestZoomHold()
            self.stop_tracking()
            self.log_signal.emit("⚠️ EMERGENCY STOP TRIGGERED")

    def cleanup(self):
        self.is_running = False
        self.stop_tracking()
        if self.rtsp: self.rtsp.close()
        if self.cam: self.cam.disconnect()


# ==========================================
# 前端：图形用户界面 (保持不变，仅绑定信号)
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Camera Pro Test Suite (Dynamic Track)")
        self.resize(1100, 700)

        self._app_state = 'IDLE' 
        self._pixmap_w = 0
        self._pixmap_h = 0
        self._label_w = 0
        self._label_h = 0
        self._frame_w = 0
        self._frame_h = 0

        self.worker = CameraWorker()
        self.worker_thread = QThread()
        self.worker.moveToThread(self.worker_thread)
        
        self.worker_thread.started.connect(self.worker.init_camera)
        self.worker.init_finished_signal.connect(self.on_init_finished)
        self.worker.frame_signal.connect(self.update_video_frame)
        self.worker.status_signal.connect(self.update_status_panel)
        self.worker.log_signal.connect(self.append_log)
        self.worker.tracking_lost_signal.connect(self.reset_tracking_ui)

        self.frame_timer = QTimer()
        self.frame_timer.timeout.connect(self.worker.process_stream)
        
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.worker.update_status)

        self.init_ui()
        self.worker_thread.start()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        self.video_label = TrackingLabel("Initializing Camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; color: white; border: 2px solid #444;")
        self.video_label.clicked.connect(self.on_label_clicked)
        self.video_label.roi_selected.connect(self.on_roi_selected)
        main_layout.addWidget(self.video_label, stretch=3)

        right_panel = QVBoxLayout()
        
        status_group = QGroupBox("Real-time Status")
        status_layout = QGridLayout()
        self.lbl_yaw = QLabel("0.0")
        self.lbl_pitch = QLabel("0.0")
        self.lbl_zoom = QLabel("1.0x")
        self.lbl_mode = QLabel("UNKNOWN")
        status_layout.addWidget(QLabel("Yaw:"), 0, 0); status_layout.addWidget(self.lbl_yaw, 0, 1)
        status_layout.addWidget(QLabel("Pitch:"), 1, 0); status_layout.addWidget(self.lbl_pitch, 1, 1)
        status_layout.addWidget(QLabel("Zoom:"), 2, 0); status_layout.addWidget(self.lbl_zoom, 2, 1)
        status_layout.addWidget(QLabel("Mode:"), 3, 0); status_layout.addWidget(self.lbl_mode, 3, 1)
        status_group.setLayout(status_layout)
        right_panel.addWidget(status_group)

        angle_group = QGroupBox("Set Absolute Angles")
        angle_layout = QHBoxLayout()
        self.spin_yaw = QDoubleSpinBox(); self.spin_yaw.setRange(-270, 270); self.spin_yaw.setSingleStep(1.0); self.spin_yaw.setDecimals(1)
        self.spin_pitch = QDoubleSpinBox(); self.spin_pitch.setRange(-90, 90); self.spin_pitch.setSingleStep(1.0); self.spin_pitch.setDecimals(1)
        self.btn_set_angles = QPushButton("Go"); self.btn_set_angles.setMinimumHeight(35); self.btn_set_angles.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        angle_layout.addWidget(self.spin_yaw); angle_layout.addWidget(self.spin_pitch); angle_layout.addWidget(self.btn_set_angles)
        angle_group.setLayout(angle_layout)
        right_panel.addWidget(angle_group)

        ctrl_group = QGroupBox("Tracking & Modes")
        ctrl_layout = QHBoxLayout()
        self.btn_track = QPushButton("Track Target (T)")
        self.btn_track.setMinimumHeight(40)
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
        self.btn_center = QPushButton("Center (C)")
        ctrl_layout.addWidget(self.btn_track); ctrl_layout.addWidget(self.btn_center)
        ctrl_group.setLayout(ctrl_layout)
        right_panel.addWidget(ctrl_group)

        zoom_group = QGroupBox("Zoom & Safety")
        zoom_layout = QHBoxLayout()
        self.btn_zoom_in = QPushButton("Zoom In (+)")
        self.btn_zoom_out = QPushButton("Zoom Out (-)")
        self.btn_estop = QPushButton("EMERGENCY STOP (Space)")
        self.btn_estop.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
        zoom_layout.addWidget(self.btn_zoom_in); zoom_layout.addWidget(self.btn_zoom_out); zoom_layout.addWidget(self.btn_estop)
        zoom_group.setLayout(zoom_layout)
        right_panel.addWidget(zoom_group)

        log_group = QGroupBox("System Logs")
        log_layout = QVBoxLayout()
        self.txt_log = QTextEdit(); self.txt_log.setReadOnly(True); self.txt_log.setMaximumHeight(120)
        self.txt_log.setStyleSheet("background-color: #2b2b2b; color: #00ff00; font-family: Consolas;")
        log_layout.addWidget(self.txt_log); log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        hint_label = QLabel("🖱️ [T] Track | [ESC] Stop | [WASD] Move | [+/-] Zoom | [Space] Stop")
        hint_label.setWordWrap(True); hint_label.setStyleSheet("color: #888; font-size: 12px;")
        right_panel.addWidget(hint_label)

        main_layout.addLayout(right_panel, stretch=1)

        self.btn_track.clicked.connect(self.toggle_tracking_mode)
        self.btn_center.clicked.connect(self.worker.center_gimbal)
        self.btn_estop.clicked.connect(self.worker.emergency_stop)
        self.btn_set_angles.clicked.connect(self.on_set_angles_clicked)
        self.btn_zoom_in.pressed.connect(lambda: self.worker.set_zoom(1))
        self.btn_zoom_in.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_zoom_out.pressed.connect(lambda: self.worker.set_zoom(-1))
        self.btn_zoom_out.released.connect(lambda: self.worker.set_zoom(0))

    def on_init_finished(self, success):
        if success:
            self.append_log("✅ System Ready. Press [T] to start dynamic tracking.")
            self.frame_timer.start(30)
            self.status_timer.start(200)
            self.video_label.setText("")
        else:
            self.video_label.setText("Connection Failed.\nCheck Network & IP.")

    def update_video_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)
        self._pixmap_w = pixmap.width(); self._pixmap_h = pixmap.height()
        self._label_w = self.video_label.width(); self._label_h = self.video_label.height()
        self._frame_w = w; self._frame_h = h

    def update_status_panel(self, status):
        self.lbl_yaw.setText(f"{status['yaw']:.1f}°"); self.lbl_pitch.setText(f"{status['pitch']:.1f}°")
        self.lbl_zoom.setText(f"{status['zoom']:.1f}x")
        self.lbl_mode.setText({0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(status['mode'], "UNK"))

    def append_log(self, msg): self.txt_log.append(msg)

    def on_set_angles_clicked(self):
        if self._app_state != 'IDLE': self.stop_tracking_all()
        self.worker.set_angles(self.spin_yaw.value(), self.spin_pitch.value())

    def toggle_tracking_mode(self):
        if self._app_state != 'IDLE':
            self.stop_tracking_all()
        else:
            self._app_state = 'SELECTING'
            self.video_label.set_selecting_mode(True)
            self.append_log("🖱️ Drag mouse on video to select target ROI...")
            self.btn_track.setText("Stop Tracking (ESC)")
            self.btn_track.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")

    def stop_tracking_all(self):
        self._app_state = 'IDLE'
        self.video_label.set_selecting_mode(False)
        self.worker.stop_tracking()
        self.reset_tracking_ui()

    def reset_tracking_ui(self):
        self._app_state = 'IDLE'
        self.video_label.set_selecting_mode(False)
        self.btn_track.setText("Track Target (T)")
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")

    def on_roi_selected(self, x1, y1, w, h):
        offset_x = (self._label_w - self._pixmap_w) / 2
        offset_y = (self._label_h - self._pixmap_h) / 2
        px1 = max(0, min(x1 - offset_x, self._pixmap_w))
        py1 = max(0, min(y1 - offset_y, self._pixmap_h))
        px2 = max(0, min(px1 + w, self._pixmap_w))
        py2 = max(0, min(py1 + h, self._pixmap_h))
        fx1, fy1 = int(px1 * (self._frame_w / self._pixmap_w)), int(py1 * (self._frame_h / self._pixmap_h))
        fx2, fy2 = int(px2 * (self._frame_w / self._pixmap_w)), int(py2 * (self._frame_h / self._pixmap_h))
        fw, fh = fx2 - fx1, fy2 - fy1
        if fw > 10 and fh > 10:
            self._app_state = 'TRACKING'
            self.worker.init_tracker(fx1, fy1, fw, fh)
        else:
            self.append_log("⚠️ ROI too small, cancelled.")
            self.reset_tracking_ui()

    def on_label_clicked(self, x, y):
        if self._app_state != 'IDLE': return
        offset_x = (self._label_w - self._pixmap_w) / 2
        offset_y = (self._label_h - self._pixmap_h) / 2
        px, py = x - offset_x, y - offset_y
        if 0 <= px <= self._pixmap_w and 0 <= py <= self._pixmap_h:
            fx = px * (self._frame_w / self._pixmap_w)
            fy = py * (self._frame_h / self._pixmap_h)
            self.start_click_move(fx, fy)

    def start_click_move(self, click_x, click_y):
        W, H = self._frame_w, self._frame_h
        nx = (click_x - W/2) / (W/2)
        ny = (click_y - H/2) / (H/2)
        yaw_speed = int(-nx * 60)
        pitch_speed = int(-ny * 60)
        self.append_log(f"🖱️ Click Track: Yaw:{yaw_speed}, Pitch:{pitch_speed}")
        self._move_timer = QTimer()
        self._move_timer.timeout.connect(lambda: self._on_move_timer(yaw_speed, pitch_speed))
        self._move_steps = 20; self._move_timer.start(50)

    def _on_move_timer(self, yaw, pitch):
        if self._move_steps > 0:
            self.worker.set_gimbal_speed(yaw, pitch)
            self._move_steps -= 1
        else:
            self.worker.set_gimbal_speed(0, 0); self._move_timer.stop()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_T: self.toggle_tracking_mode(); return
        if key == Qt.Key_Escape:
            if self._app_state != 'IDLE': self.stop_tracking_all()
            return
        if self._app_state != 'IDLE': return
        if key == Qt.Key_W: self.worker.set_gimbal_speed(0, 30)
        elif key == Qt.Key_S: self.worker.set_gimbal_speed(0, -30)
        elif key == Qt.Key_A: self.worker.set_gimbal_speed(30, 0)
        elif key == Qt.Key_D: self.worker.set_gimbal_speed(-30, 0)
        elif key in [Qt.Key_Plus, Qt.Key_Equal]: self.worker.set_zoom(1)
        elif key in [Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(-1)
        elif key == Qt.Key_1: self.worker.set_mode(1)
        elif key == Qt.Key_2: self.worker.set_mode(2)
        elif key == Qt.Key_3: self.worker.set_mode(3)
        elif key == Qt.Key_C: self.worker.center_gimbal()
        elif key == Qt.Key_Space: self.worker.emergency_stop()

    def keyReleaseEvent(self, event):
        if self._app_state != 'IDLE': return
        key = event.key()
        if key in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]: self.worker.set_gimbal_speed(0, 0)
        elif key in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(0)

    def closeEvent(self, event):
        self.frame_timer.stop(); self.status_timer.stop()
        self.worker.cleanup(); self.worker_thread.quit(); self.worker_thread.wait()
        event.accept()

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
