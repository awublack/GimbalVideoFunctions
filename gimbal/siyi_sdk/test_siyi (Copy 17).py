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
                             QDoubleSpinBox, QComboBox)
from PyQt5.QtCore import QObject, pyqtSignal, QThread, Qt, QTimer, QRect
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

# ==========================================
# 0. 核心：目标指纹验证器 (分级搜索策略)
# ==========================================
class TargetVerifier:
    """
    利用单通道 Hue 直方图作为目标的“身份指纹”。
    支持局部扩大搜索（应对短暂遮挡）和降采样全图搜索（应对目标跑远）。
    """
    def __init__(self):
        self.hist = None
        self.bins = 30
        self.range = [0, 180]
        
    def extract_signature(self, frame, bbox):
        """提取目标的 Hue 一维直方图作为指纹"""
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
        """验证当前框与初始指纹的相似度 (0.0~1.0)"""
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

    def search_target_local(self, frame, prev_bbox, scale_factor=3.0):
        """
        局部扩大搜索 (用于 OCCLUDED 状态)
        在上一帧位置的 N 倍区域内使用 CamShift 寻找目标。
        """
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
        
        ret, track_window = cv2.CamShift(backproj, track_window, 
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1))
        
        new_x, new_y, new_w, new_h = track_window
        new_bbox = (new_x + search_x, new_y + search_y, new_w, new_h)
        
        sim = self.verify(frame, new_bbox)
        if sim > 0.55: 
            return new_bbox, sim
        return None, 0.0

    def search_target_global(self, frame, prev_w, prev_h):
        """
        【核心新增】降采样全图搜索 (用于 SEARCHING 状态)
        将图像缩小后寻找全图概率最高点，既保证全图覆盖，又不牺牲实时性能。
        """
        if self.hist is None: return None, 0.0
        
        # 1. 降采样：将宽度缩小到 600 像素 (计算量降至原图的 1/9)
        target_width = 600.0
        scale = target_width / frame.shape[1]
        small_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        
        # 2. 在缩小图上进行全图反向投影
        hsv = cv2.cvtColor(small_frame, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0], self.hist, self.range, 1)
        
        # 3. 寻找全图概率最高的像素点 (比 CamShift 更适合盲目全图搜索)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(backproj)
        
        # 如果最大值太低，说明全图都没有类似颜色的东西
        if max_val < 30: 
            return None, 0.0
            
        # 4. 以最高点为中心，结合上一帧的尺寸构建候选框
        center_x, center_y = max_loc
        small_w = int(prev_w * scale)
        small_h = int(prev_h * scale)
        
        x1 = max(0, center_x - small_w // 2)
        y1 = max(0, center_y - small_h // 2)
        
        # 5. 映射回原图坐标
        orig_x = int(x1 / scale)
        orig_y = int(y1 / scale)
        orig_w = prev_w  # 保持原图的目标尺寸
        orig_h = prev_h
        
        new_bbox = (orig_x, orig_y, orig_w, orig_h)
        
        # 6. 在原图上验证该候选框
        sim = self.verify(frame, new_bbox)
        if sim > 0.55:  # 找回阈值
            return new_bbox, sim
        return None, 0.0

# ==========================================
# 1. 独立的初始化 Worker (完全保留)
# ==========================================
class InitWorker(QObject):
    finished = pyqtSignal(object, object)
    log_signal = pyqtSignal(str)
    failed = pyqtSignal()

    def __init__(self, ip, port):
        super().__init__()
        self.ip = ip
        self.port = port

    def do_init(self):
        self.log_signal.emit("Initializing SIYI SDK...")
        cam = SIYISDK(server_ip=self.ip, port=self.port, debug=False)
        if not cam.connect(maxWaitTime=5.0, maxRetries=3):
            self.log_signal.emit("❌ Failed to connect.")
            self.failed.emit(); return
        self.log_signal.emit("✅ Connected!")
        cam_str = cam.getCameraTypeString()
        self.log_signal.emit(f"📷 {cam_str} | FW: {cam.getFirmwareVersion()}")

        paths = [f"rtsp://{self.ip}:8554/main.264", f"rtsp://{self.ip}:8554/live.264",
                 f"rtsp://{self.ip}:8554/video1", f"rtsp://{self.ip}:8554/stream.264"]
        rtsp = None
        for url in paths:
            self.log_signal.emit(f"Probing: {url} ...")
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                ret, _ = cap.read(); cap.release()
                if ret:
                    self.log_signal.emit(f"✅ RTSP Found: {url}")
                    rtsp = SIYIRTSP(rtsp_url=url, cam_name=cam_str, debug=False, use_udp=True)
                    break
        if not rtsp:
            self.log_signal.emit("❌ No RTSP.")
            self.failed.emit(); return
        time.sleep(1.0)
        self.finished.emit(cam, rtsp)

# ==========================================
# 2. 自定义可交互的 QLabel (完全保留)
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
# 3. 后端核心逻辑 (融合分级搜索状态机)
# ==========================================
class CameraWorker(QObject):
    frame_signal = pyqtSignal(np.ndarray)
    status_signal = pyqtSignal(dict)
    log_signal = pyqtSignal(str)
    tracking_lost_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.cam = self.rtsp = None
        self._tracker = None
        self._tracking_mode = False
        self._tracker_bbox = None
        self._tracker_init_pending = False
        self._tracker_name = "Unknown"
        self._tracker_type = "CSRT" 
        
        self._verifier = TargetVerifier()
        self._track_state = 'NORMAL'  # 'NORMAL', 'OCCLUDED', 'SEARCHING'
        self._last_good_bbox = None
        self._lost_frames = 0
        self._max_lost_frames = 60  # 约 2 秒找不到则彻底放弃 (给全图搜索更多时间)
        self._frame_count = 0       
        self._is_first_control_frame = True 
        
        self._prev_nx = self._prev_ny = 0.0
        
        self._frame_timer = QTimer()
        self._frame_timer.timeout.connect(self.process_stream)
        self._status_timer = QTimer()
        self._status_timer.timeout.connect(self.update_status)

    def start_timers(self):
        self._frame_timer.start(30)
        self._status_timer.start(200)

    def stop_timers(self):
        self._frame_timer.stop()
        self._status_timer.stop()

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
        self.set_gimbal_speed(0, 0)

    def stop_tracking(self):
        self._tracking_mode = False
        self._tracker = None
        self._track_state = 'NORMAL'
        self.set_gimbal_speed(0, 0)
        self.log_signal.emit("⏹️ Tracking Stopped.")

    def process_stream(self):
        if not self.cam or not self.rtsp: return
            
        frame = self.rtsp.getFrame()
        if frame is not None:
            frame = cv2.flip(frame, 0)
            just_initialized = False
            
            if self._tracking_mode:
                self._frame_count += 1
                
                if self._tracker_init_pending:
                    self._tracker, self._tracker_name = self._create_tracker()
                    if self._tracker:
                        self._tracker.init(frame, self._tracker_bbox)
                        self._verifier.extract_signature(frame, self._tracker_bbox)
                        self._tracker_init_pending = False
                        just_initialized = True
                        self.log_signal.emit(f"✅ {self._tracker_name} Init. Fingerprint Extracted.")
                    else:
                        self._tracking_mode = False
                        self.tracking_lost_signal.emit()
                
                if self._tracker and not just_initialized:
                    success, bbox = self._tracker.update(frame)
                    
                    # 降频验证：每 3 帧验证一次颜色指纹
                    if self._frame_count % 3 == 0:
                        sim = self._verifier.verify(frame, bbox)
                        is_similar = sim > 0.55
                    else:
                        is_similar = (self._track_state == 'NORMAL')

                    if success:
                        if is_similar:
                            self._track_state = 'NORMAL'
                            self._lost_frames = 0
                            self._last_good_bbox = bbox
                            self._tracker_bbox = bbox
                            self._control_gimbal(frame, bbox)
                        else:
                            if self._track_state == 'NORMAL':
                                self._track_state = 'OCCLUDED'
                                self.set_gimbal_speed(0, 0)
                            self._lost_frames += 1
                    else:
                        if self._track_state != 'SEARCHING':
                            self._track_state = 'SEARCHING'
                            self.set_gimbal_speed(0, 0)
                        self._lost_frames += 1

                    # ================= 分级恢复逻辑 =================
                    if self._track_state in ['OCCLUDED', 'SEARCHING']:
                        if self._lost_frames > self._max_lost_frames:
                            self.log_signal.emit("❌ Target lost permanently.")
                            self.stop_tracking()
                            self.tracking_lost_signal.emit()
                        else:
                            search_bbox = self._last_good_bbox if self._last_good_bbox else self._tracker_bbox
                            prev_w, prev_h = search_bbox[2], search_bbox[3]
                            new_bbox, new_sim = None, 0.0
                            
                            # 策略 1：刚被遮挡 (OCCLUDED)，目标大概率在附近，使用扩大版局部搜索 (3倍区域)
                            if self._track_state == 'OCCLUDED':
                                new_bbox, new_sim = self._verifier.search_target_local(frame, search_bbox, scale_factor=3.0)
                            
                            # 策略 2：已丢失 (SEARCHING)，目标可能跑远，触发降采样全图搜索
                            elif self._track_state == 'SEARCHING':
                                # 每 3 帧执行一次全图搜索，保护 CPU
                                if self._frame_count % 3 == 0:
                                    new_bbox, new_sim = self._verifier.search_target_global(frame, prev_w, prev_h)
                            
                            if new_bbox is not None:
                                self._tracker_bbox = new_bbox
                                self._last_good_bbox = new_bbox
                                self._tracker.init(frame, self._tracker_bbox)
                                self._verifier.extract_signature(frame, self._tracker_bbox) # 更新指纹
                                self._track_state = 'NORMAL'
                                self._lost_frames = 0
                                self._is_first_control_frame = True
                                self.log_signal.emit(f"✅ Recovered! Sim: {new_sim:.2f}")

            # ================= OSD 绘制 =================
            yaw, pitch, roll = self.cam.getAttitude()
            zoom = self.cam.getCurrentZoomLevel()
            mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(self.cam.getMotionMode(), "UNKNOWN")
            
            if self._track_state == 'NORMAL': status_text, color = "TRACKING", (0, 255, 0)
            elif self._track_state == 'OCCLUDED': status_text, color = "OCCLUDED (HOLD)", (0, 255, 255)
            elif self._track_state == 'SEARCHING': status_text, color = "SEARCHING GLOBAL...", (0, 0, 255)
            else: status_text, color = "IDLE", (128, 128, 128)

            cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f} | {status_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if self._tracker_bbox and self._track_state != 'IDLE' and not just_initialized:
                x, y, w, h = [int(v) for v in self._tracker_bbox]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            self.frame_signal.emit(frame)

    def _control_gimbal(self, frame, bbox):
        frame_h, frame_w = frame.shape[:2]
        center_x, center_y = frame_w / 2, frame_h / 2
        x, y, w, h = bbox
        target_cx, target_cy = x + w / 2, y + h / 2
        
        nx = (target_cx - center_x) / center_x
        ny = (target_cy - center_y) / center_y
        
        if self._is_first_control_frame:
            dnx, dny = 0.0, 0.0
            self._is_first_control_frame = False
        else:
            dnx = nx - self._prev_nx
            dny = ny - self._prev_ny
            dny = max(-0.05, min(0.05, dny))
            
        self._prev_nx, self._prev_ny = nx, ny
        
        KP_YAW, KD_YAW = 1.5, 0.8
        DEADZONE_YAW, MAX_SPEED_YAW = 0.05, 60
        KP_PITCH, KD_PITCH = 1.2, 0.1
        DEADZONE_PITCH, MAX_SPEED_PITCH = 0.10, 40

        raw_yaw_speed = 0.0 if abs(nx) < DEADZONE_YAW else - (KP_YAW * nx + KD_YAW * dnx)
        raw_pitch_speed = 0.0 if abs(ny) < DEADZONE_PITCH else - (KP_PITCH * ny + KD_PITCH * dny)
            
        yaw_speed = int(max(-100, min(100, raw_yaw_speed * MAX_SPEED_YAW)))
        pitch_speed = int(max(-100, min(100, raw_pitch_speed * MAX_SPEED_PITCH)))
        
        if abs(nx) < 0.02 and abs(dnx) < 0.01: yaw_speed = 0
        if abs(ny) < 0.03 and abs(dny) < 0.01: pitch_speed = 0
            
        self.set_gimbal_speed(yaw_speed, pitch_speed)

    def update_status(self):
        if not self.cam: return
        self.cam.requestCurrentZoomLevel()
        zoom = self.cam.getCurrentZoomLevel()
        if zoom <= 0: zoom = self.cam.getZoomLevel()
        self.status_signal.emit({"yaw": self.cam.getAttitude()[0], "pitch": self.cam.getAttitude()[1],
                                 "zoom": zoom, "mode": self.cam.getMotionMode()})

    def set_gimbal_speed(self, yaw, pitch):
        if self.cam: self.cam.requestGimbalSpeed(yaw, pitch)
    def set_zoom(self, d):
        if self.cam:
            if d == 1: self.cam.requestZoomIn()
            elif d == -1: self.cam.requestZoomOut()
            else: self.cam.requestZoomHold()
    def set_mode(self, m):
        if self.cam:
            if m == 1: self.cam.requestFollowMode()
            elif m == 2: self.cam.requestLockMode()
            elif m == 3: self.cam.requestFPVMode()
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
            self.log_signal.emit("⚠️ EMERGENCY STOP")
    def cleanup(self):
        self.stop_timers()
        if self.rtsp: self.rtsp.close()
        if self.cam: self.cam.disconnect()

# ==========================================
# 4. 前端 UI (100% 保留您的防闪烁与交互逻辑)
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Pro (Global Search Recovery)")
        self.resize(1100, 700)
        self._app_state = 'IDLE' 
        self._freeze_video = False  
        self._was_tracking_before_drag = False 
        self._pixmap_w = self._pixmap_h = self._frame_w = self._frame_h = 0

        self.worker = CameraWorker()
        self.worker.frame_signal.connect(self.update_video_frame)
        self.worker.status_signal.connect(self.update_status_panel)
        self.worker.log_signal.connect(self.append_log)
        self.worker.tracking_lost_signal.connect(self.stop_tracking_all)

        self.init_thread = QThread()
        self.init_worker = InitWorker("192.168.144.25", 37260)
        self.init_worker.moveToThread(self.init_thread)
        self.init_thread.started.connect(self.init_worker.do_init)
        self.init_worker.finished.connect(self.on_init_success)
        self.init_worker.failed.connect(self.on_init_failed)
        self.init_worker.log_signal.connect(self.append_log)
        self.init_thread.start()
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        self.video_label = TrackingLabel("Initializing...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; color: white; border: 2px solid #444;")
        self.video_label.clicked.connect(self.on_label_clicked)
        self.video_label.roi_selected.connect(self.on_roi_selected)
        self.video_label.drag_started.connect(self.on_drag_started) 
        main_layout.addWidget(self.video_label, stretch=3)

        right_panel = QVBoxLayout()
        status_group = QGroupBox("Status"); status_layout = QGridLayout()
        self.lbl_yaw, self.lbl_pitch, self.lbl_zoom, self.lbl_mode = QLabel("0.0"), QLabel("0.0"), QLabel("1.0x"), QLabel("UNK")
        for i, (k, v) in enumerate([("Yaw:", self.lbl_yaw), ("Pitch:", self.lbl_pitch), ("Zoom:", self.lbl_zoom), ("Mode:", self.lbl_mode)]):
            status_layout.addWidget(QLabel(k), i, 0); status_layout.addWidget(v, i, 1)
        status_group.setLayout(status_layout); right_panel.addWidget(status_group)

        angle_group = QGroupBox("Set Angles"); angle_layout = QHBoxLayout()
        self.spin_yaw = QDoubleSpinBox(); self.spin_yaw.setRange(-270.0, 270.0); self.spin_yaw.setPrefix("Yaw: "); self.spin_yaw.setSuffix("°")
        self.spin_pitch = QDoubleSpinBox(); self.spin_pitch.setRange(-90.0, 90.0); self.spin_pitch.setPrefix("Pitch: "); self.spin_pitch.setSuffix("°")
        self.btn_set_angles = QPushButton("Go"); self.btn_set_angles.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        angle_layout.addWidget(self.spin_yaw); angle_layout.addWidget(self.spin_pitch); angle_layout.addWidget(self.btn_set_angles)
        angle_group.setLayout(angle_layout); right_panel.addWidget(angle_group)

        ctrl_group = QGroupBox("Tracking"); ctrl_layout = QVBoxLayout()
        top_ctrl = QHBoxLayout()
        self.combo_tracker = QComboBox(); self.combo_tracker.addItems(["CSRT (Recommended)", "KCF (Balanced)", "MOSSE (Fast)"])
        self.combo_tracker.currentTextChanged.connect(self.worker.set_tracker_type)
        self.btn_track = QPushButton("Start Tracking (Drag)"); self.btn_track.setMinimumWidth(220); self.btn_track.setMinimumHeight(40)
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
        top_ctrl.addWidget(self.combo_tracker, 1); top_ctrl.addWidget(self.btn_track, 1)
        ctrl_layout.addLayout(top_ctrl)
        self.btn_center = QPushButton("Center (C)"); ctrl_layout.addWidget(self.btn_center)
        ctrl_group.setLayout(ctrl_layout); right_panel.addWidget(ctrl_group)

        zoom_group = QGroupBox("Zoom & Safety"); zoom_layout = QHBoxLayout()
        self.btn_zoom_in, self.btn_zoom_out = QPushButton("Zoom In (+)"), QPushButton("Zoom Out (-)")
        self.btn_estop = QPushButton("EMERGENCY STOP (Space)")
        self.btn_estop.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
        zoom_layout.addWidget(self.btn_zoom_in); zoom_layout.addWidget(self.btn_zoom_out); zoom_layout.addWidget(self.btn_estop)
        zoom_group.setLayout(zoom_layout); right_panel.addWidget(zoom_group)

        log_group = QGroupBox("Logs"); log_layout = QVBoxLayout()
        self.txt_log = QTextEdit(); self.txt_log.setReadOnly(True); self.txt_log.setFixedHeight(120)
        self.txt_log.setStyleSheet("background-color: #2b2b2b; color: #00ff00; font-family: Consolas;")
        log_layout.addWidget(self.txt_log); log_group.setLayout(log_layout); right_panel.addWidget(log_group)

        hint = QLabel("🛡️ Anti-Occlusion: Local search when blocked. Global search when lost.")
        hint.setWordWrap(True); hint.setStyleSheet("color: #888; font-size: 12px;")
        right_panel.addWidget(hint)
        main_layout.addLayout(right_panel, stretch=1)

        self.btn_track.clicked.connect(self.toggle_tracking_mode)
        self.btn_center.clicked.connect(self.worker.center_gimbal)
        self.btn_estop.clicked.connect(self.worker.emergency_stop)
        self.btn_set_angles.clicked.connect(self.on_set_angles_clicked)
        self.btn_zoom_in.pressed.connect(lambda: self.worker.set_zoom(1))
        self.btn_zoom_in.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_zoom_out.pressed.connect(lambda: self.worker.set_zoom(-1))
        self.btn_zoom_out.released.connect(lambda: self.worker.set_zoom(0))
        self._update_ui_for_state()

    def on_init_success(self, cam, rtsp):
        self.worker.cam, self.worker.rtsp = cam, rtsp
        self.worker.start_timers(); self.init_thread.quit()
        self.append_log("✅ Ready. Drag to track."); self.video_label.setText("")
    def on_init_failed(self):
        self.video_label.setText("Failed."); self.init_thread.quit()

    def update_video_frame(self, frame):
        if self._freeze_video: return 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)
        self._pixmap_w, self._pixmap_h, self._frame_w, self._frame_h = pix.width(), pix.height(), w, h

    def update_status_panel(self, s):
        self.lbl_yaw.setText(f"{s['yaw']:.1f}°"); self.lbl_pitch.setText(f"{s['pitch']:.1f}°")
        self.lbl_zoom.setText(f"{s['zoom']:.1f}x"); self.lbl_mode.setText({0:"LOCK",1:"FOLLOW",2:"FPV"}.get(s['mode'],"UNK"))
    def append_log(self, msg): self.txt_log.append(msg)
    def on_set_angles_clicked(self):
        if self._app_state != 'IDLE': self.stop_tracking_all()
        self.worker.set_angles(self.spin_yaw.value(), self.spin_pitch.value())

    def _update_ui_for_state(self):
        if self._app_state == 'TRACKING':
            self.btn_track.setText("Stop Tracking (ESC)")
            self.btn_track.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold; font-size: 14px;")
            self.video_label.setCursor(Qt.CrossCursor)
        elif self._app_state == 'SELECTING': pass
        else:
            self.btn_track.setText("Start Tracking (Drag on Video)")
            self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
            self.video_label.setCursor(Qt.ArrowCursor)

    def toggle_tracking_mode(self):
        if self._app_state != 'IDLE': self.stop_tracking_all()
        else: self.append_log("🖱️ Drag to select..."); self.video_label.setCursor(Qt.CrossCursor)

    def stop_tracking_all(self):
        self._app_state = 'IDLE'; self._freeze_video = False
        self.worker.stop_tracking(); self._update_ui_for_state()

    def on_drag_started(self):
        self._was_tracking_before_drag = (self._app_state == 'TRACKING')
        self._freeze_video = True; self._app_state = 'SELECTING'

    def on_roi_selected(self, x1, y1, w, h):
        self._freeze_video = False  
        if self._was_tracking_before_drag:
            self.worker.stop_tracking(); self.append_log("🔄 Interrupting old...")
        else: self.append_log("📸 ROI selected.")
        
        if self._pixmap_w == 0: return
        lw, lh = self.video_label.width(), self.video_label.height()
        ox, oy = (lw - self._pixmap_w)/2, (lh - self._pixmap_h)/2
        px1, py1 = max(0, x1-ox), max(0, y1-oy)
        px2, py2 = min(self._pixmap_w, px1+w), min(self._pixmap_h, py1+h)
        fx1, fy1 = int(px1*(self._frame_w/self._pixmap_w)), int(py1*(self._frame_h/self._pixmap_h))
        fx2, fy2 = int(px2*(self._frame_w/self._pixmap_w)), int(py2*(self._frame_h/self._pixmap_h))
        fw, fh = fx2-fx1, fy2-fy1
        self.append_log(f"📐 ROI: {fx1},{fy1},{fw},{fh}")
        
        if fw > 10 and fh > 10:
            self._app_state = 'TRACKING'; self._update_ui_for_state() 
            self.worker.init_tracker(fx1, fy1, fw, fh)
        else:
            self.append_log("⚠️ Too small."); self._app_state = 'IDLE'; self._update_ui_for_state()

    def on_label_clicked(self, x, y):
        if self._app_state != 'IDLE' or self._pixmap_w == 0: return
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
        self._move_timer = QTimer(); self._move_timer.timeout.connect(lambda: self._on_move_timer(ys, ps))
        self._move_steps = 30; self._move_timer.start(50)

    def _on_move_timer(self, y, p):
        if self._move_steps > 0: self.worker.set_gimbal_speed(y, p); self._move_steps -= 1
        else: self.worker.set_gimbal_speed(0, 0); self._move_timer.stop()

    def keyPressEvent(self, event):
        k = event.key()
        if k == Qt.Key_T: self.toggle_tracking_mode(); return
        if k == Qt.Key_Escape:
            if self._app_state != 'IDLE': self.stop_tracking_all()
            return
        if self._app_state != 'IDLE': return
        if k == Qt.Key_W: self.worker.set_gimbal_speed(0, 30)
        elif k == Qt.Key_S: self.worker.set_gimbal_speed(0, -30)
        elif k == Qt.Key_A: self.worker.set_gimbal_speed(30, 0)
        elif k == Qt.Key_D: self.worker.set_gimbal_speed(-30, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal]: self.worker.set_zoom(1)
        elif k in [Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(-1)
        elif k == Qt.Key_1: self.worker.set_mode(1)
        elif k == Qt.Key_2: self.worker.set_mode(2)
        elif k == Qt.Key_3: self.worker.set_mode(3)
        elif k == Qt.Key_C: self.worker.center_gimbal()
        elif k == Qt.Key_Space: self.worker.emergency_stop()

    def keyReleaseEvent(self, event):
        if self._app_state != 'IDLE': return
        k = event.key()
        if k in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]: self.worker.set_gimbal_speed(0, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(0)

    def closeEvent(self, event):
        self.worker.stop_timers()
        import threading
        t = threading.Thread(target=self.worker.cleanup); t.daemon = True; t.start(); t.join(1.5)
        if self.init_thread.isRunning(): self.init_thread.quit(); self.init_thread.wait(500)
        cv2.destroyAllWindows(); event.accept()
        import os; os._exit(0)

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv); app.setFont(QFont("Segoe UI", 10))
    MainWindow().show(); sys.exit(app.exec_())
