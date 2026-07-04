import sys
import os
import cv2
import numpy as np
import time

# 【环境净化】屏蔽 FFmpeg 和 Qt 的底层烦人警告
os.environ["OPENCV_FFMPEG_DEBUG"] = "0"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QTextEdit, QGroupBox, QGridLayout,
                             QDoubleSpinBox)
from PyQt5.QtCore import QObject, pyqtSignal, QThread, Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

# ==========================================
# 自定义可点击的 QLabel (用于捕获鼠标点击)
# ==========================================
class ClickableLabel(QLabel):
    clicked = pyqtSignal(int, int) # 发射 x, y 坐标 (相对于 QLabel)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(event.x(), event.y())
        super().mousePressEvent(event)

# ==========================================
# 后端：相机控制与视频流处理 (Backend Worker)
# ==========================================
class CameraWorker(QObject):
    frame_signal = pyqtSignal(np.ndarray)
    status_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)
    init_finished_signal = pyqtSignal(bool)

    def __init__(self, ip="192.168.144.25", port=37260):
        super().__init__()
        self.ip = ip
        self.port = port
        self.cam = None
        self.rtsp = None
        self.is_running = False
        self._rtsp_url = None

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
                    self._rtsp_url = url
                    self.log_signal.emit(f"✅ RTSP Found: {url}")
                    break
        
        if not self._rtsp_url:
            self.log_signal.emit("❌ Could not find working RTSP URL.")
            self.init_finished_signal.emit(False)
            return

        self.log_signal.emit("Starting RTSP stream...")
        self.rtsp = SIYIRTSP(rtsp_url=self._rtsp_url, cam_name=cam_str, debug=False, use_udp=True)
        time.sleep(1.0)
        
        self.is_running = True
        self.init_finished_signal.emit(True)

    def process_stream(self):
        if not self.is_running or not self.rtsp:
            return
            
        frame = self.rtsp.getFrame()
        if frame is not None:
            # 【修复1】：先翻转图像，纠正上下颠倒
            frame = cv2.flip(frame, 0)
            
            yaw, pitch, roll = self.cam.getAttitude()
            zoom = self.cam.getCurrentZoomLevel()
            mode = self.cam.getMotionMode()
            mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(mode, "UNKNOWN")

            # 【修复1】：翻转后再绘制 OSD，文字就不会反了
            cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            self.frame_signal.emit(frame)

    def update_status(self):
        if not self.cam: return
        
        # 【修复2】：主动请求当前变焦值，强制刷新 SDK 缓存，确保 UI 同步
        self.cam.requestCurrentZoomLevel()
        zoom = self.cam.getCurrentZoomLevel()
        if zoom <= 0: # 如果请求还没返回，使用手动变焦的缓存值
            zoom = self.cam.getZoomLevel()

        status = {
            "yaw": self.cam.getAttitude()[0],
            "pitch": self.cam.getAttitude()[1],
            "zoom": zoom,
            "mode": self.cam.getMotionMode(),
            "record": self.cam.getRecordingState()
        }
        self.status_signal.emit(status)

    # --- 控制指令接口 ---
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
            self.log_signal.emit("⚠️ EMERGENCY STOP TRIGGERED")

    def cleanup(self):
        self.is_running = False
        if self.rtsp: self.rtsp.close()
        if self.cam: self.cam.disconnect()


# ==========================================
# 前端：图形用户界面 (Frontend UI)
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Camera Pro Test Suite")
        self.resize(1100, 700)

        # 鼠标点击跟踪相关变量
        self._move_timer = QTimer()
        self._move_timer.timeout.connect(self._on_move_timer)
        self._move_steps = 0
        self._current_yaw_speed = 0
        self._current_pitch_speed = 0
        
        # 用于坐标转换的缓存变量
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

        # --- 左侧：视频显示区 (使用自定义的 ClickableLabel) ---
        self.video_label = ClickableLabel("Initializing Camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; color: white; border: 2px solid #444;")
        self.video_label.setCursor(Qt.CrossCursor) # 鼠标变成十字，提示可点击
        self.video_label.clicked.connect(self.on_label_clicked) # 绑定点击信号
        main_layout.addWidget(self.video_label, stretch=3)

        # --- 右侧：控制面板 ---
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

        # 2. 绝对角度设置面板
        angle_group = QGroupBox("Set Absolute Angles")
        angle_layout = QHBoxLayout()
        
        self.spin_yaw = QDoubleSpinBox()
        self.spin_yaw.setRange(-270.0, 270.0)
        self.spin_yaw.setSingleStep(1.0)
        self.spin_yaw.setDecimals(1)
        self.spin_yaw.setPrefix("Yaw: ")
        self.spin_yaw.setSuffix("°")
        self.spin_yaw.setValue(0.0)
        
        self.spin_pitch = QDoubleSpinBox()
        self.spin_pitch.setRange(-90.0, 90.0)
        self.spin_pitch.setSingleStep(1.0)
        self.spin_pitch.setDecimals(1)
        self.spin_pitch.setPrefix("Pitch: ")
        self.spin_pitch.setSuffix("°")
        self.spin_pitch.setValue(0.0)
        
        self.btn_set_angles = QPushButton("Go")
        self.btn_set_angles.setMinimumHeight(35)
        self.btn_set_angles.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        
        angle_layout.addWidget(self.spin_yaw)
        angle_layout.addWidget(self.spin_pitch)
        angle_layout.addWidget(self.btn_set_angles)
        angle_group.setLayout(angle_layout)
        right_panel.addWidget(angle_group)

        # 3. 模式控制
        mode_group = QGroupBox("Gimbal Mode")
        mode_layout = QHBoxLayout()
        self.btn_follow = QPushButton("Follow (1)")
        self.btn_lock = QPushButton("Lock (2)")
        self.btn_fpv = QPushButton("FPV (3)")
        self.btn_center = QPushButton("Center (C)")
        
        for btn in [self.btn_follow, self.btn_lock, self.btn_fpv, self.btn_center]:
            btn.setMinimumHeight(40)
            mode_layout.addWidget(btn)
        mode_group.setLayout(mode_layout)
        right_panel.addWidget(mode_group)

        # 4. 变焦与急停
        ctrl_group = QGroupBox("Zoom & Safety")
        ctrl_layout = QHBoxLayout()
        self.btn_zoom_in = QPushButton("Zoom In (+)")
        self.btn_zoom_out = QPushButton("Zoom Out (-)")
        self.btn_estop = QPushButton("EMERGENCY STOP (Space)")
        self.btn_estop.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
        
        ctrl_layout.addWidget(self.btn_zoom_in)
        ctrl_layout.addWidget(self.btn_zoom_out)
        ctrl_layout.addWidget(self.btn_estop)
        ctrl_group.setLayout(ctrl_layout)
        right_panel.addWidget(ctrl_group)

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

        hint_label = QLabel("🖱️ Mouse: Click to track | ⌨️ Keyboard: W/S A/D +/- 1/2/3 C Space")
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #888; font-size: 12px;")
        right_panel.addWidget(hint_label)

        main_layout.addLayout(right_panel, stretch=1)

        # 绑定按钮事件
        self.btn_follow.clicked.connect(lambda: self.worker.set_mode(1))
        self.btn_lock.clicked.connect(lambda: self.worker.set_mode(2))
        self.btn_fpv.clicked.connect(lambda: self.worker.set_mode(3))
        self.btn_center.clicked.connect(self.worker.center_gimbal)
        self.btn_estop.clicked.connect(self.worker.emergency_stop)
        self.btn_set_angles.clicked.connect(self.on_set_angles_clicked)
        
        self.btn_zoom_in.pressed.connect(lambda: self.worker.set_zoom(1))
        self.btn_zoom_in.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_zoom_out.pressed.connect(lambda: self.worker.set_zoom(-1))
        self.btn_zoom_out.released.connect(lambda: self.worker.set_zoom(0))

    def on_init_finished(self, success):
        if success:
            self.append_log("✅ System Ready. Start controlling!")
            self.frame_timer.start(30)
            self.status_timer.start(200) # 5Hz 刷新状态
            self.video_label.setText("")
        else:
            self.video_label.setText("Connection Failed.\nCheck Network & IP.")

    def update_video_frame(self, frame):
        """将 OpenCV 帧转换为 QPixmap 并显示"""
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)
        
        # 【关键】：保存尺寸信息，用于鼠标坐标精准转换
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
        yaw = self.spin_yaw.value()
        pitch = self.spin_pitch.value()
        self.worker.set_angles(yaw, pitch)

    # ==========================================
    # 🖱️ 核心：鼠标点击跟踪逻辑
    # ==========================================
    def on_label_clicked(self, x, y):
        """处理视频区域的鼠标点击事件"""
        # 1. 停止之前的移动任务
        if self._move_timer.isActive():
            self._move_timer.stop()
            
        # 2. 坐标转换：将 QLabel 坐标转换为原始图像帧坐标
        # 因为图像是 KeepAspectRatio 居中显示的，需要计算偏移量
        offset_x = (self._label_w - self._pixmap_w) / 2
        offset_y = (self._label_h - self._pixmap_h) / 2
        
        px = x - offset_x
        py = y - offset_y
        
        # 检查点击是否在有效图像区域内
        if 0 <= px <= self._pixmap_w and 0 <= py <= self._pixmap_h:
            # 映射到原始帧分辨率
            fx = px * (self._frame_w / self._pixmap_w)
            fy = py * (self._frame_h / self._pixmap_h)
            
            self.start_click_move(fx, fy)
        else:
            self.append_log("⚠️ Clicked outside the video frame.")

    def start_click_move(self, click_x, click_y):
        """根据点击位置计算速度并启动移动"""
        W = self._frame_w
        H = self._frame_h
        center_x = W / 2
        center_y = H / 2
        
        # 计算像素偏差
        dx = click_x - center_x
        dy = click_y - center_y
        
        # 归一化到 [-1, 1]
        nx = dx / center_x
        ny = dy / center_y
        
        # 映射为云台速度 (最大速度设为 60)
        # 注意：图像 Y 轴向下，云台 Pitch 轴向上为正，所以 ny 需要取反
        MAX_SPEED = 20 
        yaw_speed = int(-nx * MAX_SPEED)
        pitch_speed = int(-ny * MAX_SPEED)
        
        # 限制在 SDK 允许的 [-100, 100] 范围内
        yaw_speed = max(-100, min(100, yaw_speed))
        pitch_speed = max(-100, min(100, pitch_speed))
        
        self.append_log(f"🖱️ Click Track: Target({int(click_x)},{int(click_y)}) -> Yaw:{yaw_speed}, Pitch:{pitch_speed}")
        
        # 配置定时器：每 50ms 发送一次速度，共发送 30 次 (总计 1.5 秒)
        self._current_yaw_speed = yaw_speed
        self._current_pitch_speed = pitch_speed
        self._move_steps = 30 
        self._move_timer.start(50)

    def _on_move_timer(self):
        """定时器回调：持续发送速度，直到时间结束"""
        if self._move_steps > 0:
            self.worker.set_gimbal_speed(self._current_yaw_speed, self._current_pitch_speed)
            self._move_steps -= 1
        else:
            self.worker.set_gimbal_speed(0, 0) # 停止
            self._move_timer.stop()

    # ==========================================
    # ⌨️ 键盘事件处理 (会中断鼠标点击跟踪)
    # ==========================================
    def keyPressEvent(self, event):
        # 如果按下键盘，立即停止鼠标点击跟踪任务
        if self._move_timer.isActive():
            self._move_timer.stop()
            self.worker.set_gimbal_speed(0, 0)

        key = event.key()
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
        key = event.key()
        if key in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]:
            self.worker.set_gimbal_speed(0, 0)
        elif key in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]:
            self.worker.set_zoom(0)

    def closeEvent(self, event):
        self.frame_timer.stop()
        self.status_timer.stop()
        self._move_timer.stop()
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
