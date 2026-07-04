import sys
import os
import cv2
import numpy as np
import time

# 【环境净化】
os.environ["OPENCV_FFMPEG_DEBUG"] = "0"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QTextEdit, QGroupBox, QGridLayout,
                             QDoubleSpinBox, QComboBox) # 新增 QComboBox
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
# 后端：相机控制与分轴防抖 PD 跟踪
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
        self._tracker_name = "Unknown"
        
        # 【新增】当前选择的跟踪算法
        self._tracker_type = "CSRT" 
        
        # PD 控制历史变量
        self._prev_nx = 0.0
        self._prev_ny = 0.0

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

    def set_tracker_type(self, tracker_type: str):
        """前端调用：切换跟踪算法"""
        # 提取纯名称 (例如从 "CSRT (Recommended)" 提取 "CSRT")
        clean_type = tracker_type.split(" ")[0].upper()
        if clean_type in ["CSRT", "KCF", "MOSSE"]:
            self._tracker_type = clean_type
            self.log_signal.emit(f"🔄 Tracker algorithm changed to: {clean_type}")
            # 如果正在跟踪，重启跟踪器以应用新算法
            if self._tracking_mode and self._tracker_bbox:
                self.log_signal.emit("⚠️ Restarting tracker with new algorithm...")
                self._tracker_init_pending = True
                self._tracker = None

    def _create_tracker(self):
        """根据用户选择的算法创建跟踪器"""
        t_type = self._tracker_type
        tracker = None
        name = "Unknown"
        
        # 尝试创建用户选择的跟踪器
        if t_type == "CSRT":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'):
                tracker = cv2.legacy.TrackerCSRT_create(); name = "CSRT"
            elif hasattr(cv2, 'TrackerCSRT_create'):
                tracker = cv2.TrackerCSRT_create(); name = "CSRT"
        elif t_type == "KCF":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'):
                tracker = cv2.legacy.TrackerKCF_create(); name = "KCF"
            elif hasattr(cv2, 'TrackerKCF_create'):
                tracker = cv2.TrackerKCF_create(); name = "KCF"
        elif t_type == "MOSSE":
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerMOSSE_create'):
                tracker = cv2.legacy.TrackerMOSSE_create(); name = "MOSSE"
            elif hasattr(cv2, 'TrackerMOSSE_create'):
                tracker = cv2.TrackerMOSSE_create(); name = "MOSSE"
                
        # 如果选择的算法在当前 OpenCV 版本不可用，自动降级
        if tracker is None:
            self.log_signal.emit(f"⚠️ {t_type} not supported, falling back to KCF/MOSSE...")
            if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'):
                tracker = cv2.legacy.TrackerKCF_create(); name = "KCF(Fallback)"
            elif hasattr(cv2, 'TrackerKCF_create'):
                tracker = cv2.TrackerKCF_create(); name = "KCF(Fallback)"
            elif hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerMOSSE_create'):
                tracker = cv2.legacy.TrackerMOSSE_create(); name = "MOSSE(Fallback)"
                
        return tracker, name

    def init_tracker(self, x, y, w, h):
        self.log_signal.emit(f"🎯 Initializing Tracker at ({x}, {y}, {w}, {h})")
        self._tracker_bbox = (x, y, w, h)
        self._tracker_init_pending = True
        self._tracking_mode = True
        self._prev_nx = 0.0
        self._prev_ny = 0.0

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
            
            if self._tracking_mode:
                if self._tracker_init_pending:
                    self._tracker, self._tracker_name = self._create_tracker()
                    if self._tracker:
                        self._tracker.init(frame, self._tracker_bbox)
                        self._tracker_init_pending = False
                        self.log_signal.emit(f"✅ {self._tracker_name} Tracker Initialized. Following...")
                    else:
                        self.log_signal.emit("❌ No supported tracker found.")
                        self._tracking_mode = False
                        self.tracking_lost_signal.emit()
                        
                if self._tracking_mode and self._tracker:
                    success, bbox = self._tracker.update(frame)
                    if success:
                        self._tracker_bbox = bbox
                        x, y, w, h = [int(v) for v in bbox]
                        
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, f"{self._tracker_name} Tracking", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # ================= 【核心改进】分轴防抖 PD 控制 =================
                        frame_h, frame_w = frame.shape[:2]
                        center_x = frame_w / 2
                        center_y = frame_h / 2
                        target_cx = x + w / 2
                        target_cy = y + h / 2
                        
                        dx = target_cx - center_x
                        dy = target_cy - center_y
                        
                        nx = dx / center_x
                        ny = dy / center_y
                        
                        # 计算微分项 (变化率)
                        dnx = nx - self._prev_nx
                        dny = ny - self._prev_ny
                        
                        # 【防抖关键1】：对 Pitch 的微分项进行限幅，防止边缘像素跳动导致 D 项爆炸
                        dny = max(-0.05, min(0.05, dny)) 
                        
                        self._prev_nx = nx
                        self._prev_ny = ny
                        
                        # --- Yaw (水平) 参数：追求响应速度 ---
                        KP_YAW = 1.5
                        KD_YAW = 0.8
                        DEADZONE_YAW = 0.05
                        MAX_SPEED_YAW = 60
                        
                        # --- Pitch (垂直) 参数：追求平滑，抑制抖动 ---
                        KP_PITCH = 1.2
                        KD_PITCH = 0.1   # 【防抖关键2】：极小的 D 项，避免超前调节引起的过冲
                        DEADZONE_PITCH = 0.10 # 【防抖关键3】：10% 的大死区，靠近中心时提前刹车
                        MAX_SPEED_PITCH = 40 # 限制垂直最大速度，保护电机并减少机械震荡

                        # 1. 计算 Yaw 速度
                        if abs(nx) < DEADZONE_YAW:
                            raw_yaw_speed = 0.0
                        else:
                            raw_yaw_speed = - (KP_YAW * nx + KD_YAW * dnx)
                            
                        # 2. 计算 Pitch 速度
                        if abs(ny) < DEADZONE_PITCH:
                            raw_pitch_speed = 0.0
                        else:
                            raw_pitch_speed = - (KP_PITCH * ny + KD_PITCH * dny)
                            
                        # 3. 映射到物理速度并限幅
                        yaw_speed = int(raw_yaw_speed * MAX_SPEED_YAW)
                        pitch_speed = int(raw_pitch_speed * MAX_SPEED_PITCH)
                        
                        yaw_speed = max(-100, min(100, yaw_speed))
                        pitch_speed = max(-100, min(100, pitch_speed))
                        
                        # 4. 动态最小速度截断 (克服静摩擦，但过滤极小噪声)
                        if abs(nx) < 0.02 and abs(dnx) < 0.01: yaw_speed = 0
                        if abs(ny) < 0.03 and abs(dny) < 0.01: pitch_speed = 0 # Pitch 阈值稍高
                            
                        self.set_gimbal_speed(yaw_speed, pitch_speed)
                    else:
                        self.log_signal.emit("❌ Tracking Lost! Stopping.")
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
# 前端：图形用户界面
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Pro (Anti-Jitter & Multi-Tracker)")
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
        
        # 1. 状态面板
        status_group = QGroupBox("Real-time Status")
        status_layout = QGridLayout()
        self.lbl_yaw = QLabel("0.0")
        self.lbl_pitch = QLabel("0.0")
        self.lbl_zoom = QLabel("1.0x")
        self.lbl_mode = QLabel("UNKNOWN")
        
        status_layout.addWidget(QLabel("Yaw:"), 0, 0)
        status_layout.addWidget(self.lbl_yaw, 0, 1)
        status_layout.addWidget(QLabel("Pitch:"), 1, 0)
        status_layout.addWidget(self.lbl_pitch, 1, 1)
        status_layout.addWidget(QLabel("Zoom:"), 2, 0)
        status_layout.addWidget(self.lbl_zoom, 2, 1)
        status_layout.addWidget(QLabel("Mode:"), 3, 0)
        status_layout.addWidget(self.lbl_mode, 3, 1)
        status_group.setLayout(status_layout)
        right_panel.addWidget(status_group)

        # 2. 绝对角度设置
        angle_group = QGroupBox("Set Absolute Angles")
        angle_layout = QHBoxLayout()
        self.spin_yaw = QDoubleSpinBox()
        self.spin_yaw.setRange(-270.0, 270.0)
        self.spin_yaw.setSingleStep(1.0)
        self.spin_yaw.setDecimals(1)
        self.spin_yaw.setPrefix("Yaw: ")
        self.spin_yaw.setSuffix("°")
        
        self.spin_pitch = QDoubleSpinBox()
        self.spin_pitch.setRange(-90.0, 90.0)
        self.spin_pitch.setSingleStep(1.0)
        self.spin_pitch.setDecimals(1)
        self.spin_pitch.setPrefix("Pitch: ")
        self.spin_pitch.setSuffix("°")
        
        self.btn_set_angles = QPushButton("Go")
        self.btn_set_angles.setMinimumHeight(35)
        self.btn_set_angles.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        
        angle_layout.addWidget(self.spin_yaw)
        angle_layout.addWidget(self.spin_pitch)
        angle_layout.addWidget(self.btn_set_angles)
        angle_group.setLayout(angle_layout)
        right_panel.addWidget(angle_group)

        # 3. 跟踪设置与模式控制 (新增算法选择)
        ctrl_group = QGroupBox("Tracking & Modes")
        ctrl_layout = QVBoxLayout()
        
        # 顶部：算法选择与跟踪按钮
        top_ctrl_layout = QHBoxLayout()
        
        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["CSRT (Recommended)", "KCF (Balanced)", "MOSSE (Fast)"])
        self.combo_tracker.setStyleSheet("font-weight: bold; padding: 5px;")
        self.combo_tracker.currentTextChanged.connect(self.worker.set_tracker_type)
        
        self.btn_track = QPushButton("Track Target (T)")
        self.btn_track.setMinimumHeight(40)
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
        
        top_ctrl_layout.addWidget(self.combo_tracker, stretch=1)
        top_ctrl_layout.addWidget(self.btn_track, stretch=1)
        ctrl_layout.addLayout(top_ctrl_layout)
        
        # 底部：回中按钮
        self.btn_center = QPushButton("Center Gimbal (C)")
        ctrl_layout.addWidget(self.btn_center)
        
        ctrl_group.setLayout(ctrl_layout)
        right_panel.addWidget(ctrl_group)

        # 4. 变焦与急停
        zoom_group = QGroupBox("Zoom & Safety")
        zoom_layout = QHBoxLayout()
        self.btn_zoom_in = QPushButton("Zoom In (+)")
        self.btn_zoom_out = QPushButton("Zoom Out (-)")
        self.btn_estop = QPushButton("EMERGENCY STOP (Space)")
        self.btn_estop.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
        
        zoom_layout.addWidget(self.btn_zoom_in)
        zoom_layout.addWidget(self.btn_zoom_out)
        zoom_layout.addWidget(self.btn_estop)
        zoom_group.setLayout(zoom_layout)
        right_panel.addWidget(zoom_group)

        # 5. 日志区
        log_group = QGroupBox("System Logs")
        log_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(120)
        self.txt_log.setStyleSheet("background-color: #2b2b2b; color: #00ff00; font-family: Consolas;")
        log_layout.addWidget(self.txt_log)
        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        hint_label = QLabel("🖱️ [T] Track | [ESC] Stop | [WASD] Move | [+/-] Zoom | [Space] Stop")
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #888; font-size: 12px;")
        right_panel.addWidget(hint_label)

        main_layout.addLayout(right_panel, stretch=1)

        # 绑定事件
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
            self.append_log("✅ System Ready. Press [T] to start tracking.")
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
        
        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)
        
        self._pixmap_w = pixmap.width()
        self._pixmap_h = pixmap.height()
        self._label_w = self.video_label.width()
        self._label_h = self.video_label.height()
        self._frame_w = w
        self._frame_h = h

    def update_status_panel(self, status):
        self.lbl_yaw.setText(f"{status['yaw']:.1f}°")
        self.lbl_pitch.setText(f"{status['pitch']:.1f}°")
        self.lbl_zoom.setText(f"{status['zoom']:.1f}x")
        mode_map = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}
        self.lbl_mode.setText(mode_map.get(status['mode'], "UNK"))

    def append_log(self, msg):
        self.txt_log.append(msg)

    def on_set_angles_clicked(self):
        if self._app_state != 'IDLE':
            self.stop_tracking_all()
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
        
        px1 = x1 - offset_x
        py1 = y1 - offset_y
        px2 = px1 + w
        py2 = py1 + h
        
        px1 = max(0, min(px1, self._pixmap_w))
        py1 = max(0, min(py1, self._pixmap_h))
        px2 = max(0, min(px2, self._pixmap_w))
        py2 = max(0, min(py2, self._pixmap_h))
        
        fx1 = int(px1 * (self._frame_w / self._pixmap_w))
        fy1 = int(py1 * (self._frame_h / self._pixmap_h))
        fx2 = int(px2 * (self._frame_w / self._pixmap_w))
        fy2 = int(py2 * (self._frame_h / self._pixmap_h))
        
        fw = fx2 - fx1
        fh = fy2 - fy1
        
        if fw > 10 and fh > 10:
            self._app_state = 'TRACKING'
            self.worker.init_tracker(fx1, fy1, fw, fh)
        else:
            self.append_log("⚠️ ROI too small, cancelled.")
            self.reset_tracking_ui()

    def on_label_clicked(self, x, y):
        if self._app_state != 'IDLE':
            return
            
        offset_x = (self._label_w - self._pixmap_w) / 2
        offset_y = (self._label_h - self._pixmap_h) / 2
        px = x - offset_x
        py = y - offset_y
        
        if 0 <= px <= self._pixmap_w and 0 <= py <= self._pixmap_h:
            fx = px * (self._frame_w / self._pixmap_w)
            fy = py * (self._frame_h / self._pixmap_h)
            self.start_click_move(fx, fy)

    def start_click_move(self, click_x, click_y):
        W = self._frame_w
        H = self._frame_h
        center_x = W / 2
        center_y = H / 2
        
        dx = click_x - center_x
        dy = click_y - center_y
        
        nx = dx / center_x
        ny = dy / center_y
        
        MAX_SPEED = 20 
        yaw_speed = int(-nx * MAX_SPEED)
        pitch_speed = int(-ny * MAX_SPEED)
        
        yaw_speed = max(-100, min(100, yaw_speed))
        pitch_speed = max(-100, min(100, pitch_speed))
        
        self.append_log(f"🖱️ Click Track: Target({int(click_x)},{int(click_y)}) -> Yaw:{yaw_speed}, Pitch:{pitch_speed}")
        
        self._move_timer = QTimer()
        self._move_timer.timeout.connect(lambda: self._on_move_timer(yaw_speed, pitch_speed))
        self._move_steps = 30 
        self._move_timer.start(50)

    def _on_move_timer(self, yaw, pitch):
        if self._move_steps > 0:
            self.worker.set_gimbal_speed(yaw, pitch)
            self._move_steps -= 1
        else:
            self.worker.set_gimbal_speed(0, 0)
            self._move_timer.stop()

    def keyPressEvent(self, event):
        key = event.key()
        
        if key == Qt.Key_T:
            self.toggle_tracking_mode()
            return
        if key == Qt.Key_Escape:
            if self._app_state != 'IDLE':
                self.stop_tracking_all()
            return
            
        if self._app_state != 'IDLE':
            return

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
        if key in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]:
            self.worker.set_gimbal_speed(0, 0)
        elif key in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]:
            self.worker.set_zoom(0)

    def closeEvent(self, event):
        self.frame_timer.stop()
        self.status_timer.stop()
        self.worker.cleanup()
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
