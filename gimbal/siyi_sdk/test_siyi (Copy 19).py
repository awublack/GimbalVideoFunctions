import sys
import os
import cv2
import numpy as np
import time
import threading
from datetime import datetime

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
                             QSizePolicy)
from PyQt5.QtCore import QObject, pyqtSignal, Qt, QTimer, QRect
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen

from siyi_sdk import SIYISDK
from stream import SIYIRTSP

# ==========================================
# 0. 核心：目标指纹验证器 (保持不变)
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
        if sim > 0.55: return new_bbox, sim
        return None, 0.0

    def search_target_global(self, frame, prev_w, prev_h):
        if self.hist is None: return None, 0.0, None
        target_width = 600.0
        scale = target_width / frame.shape[1]
        small_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small_frame, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0], self.hist, self.range, 1)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(backproj)
        global_max_loc = (int(max_loc[0] / scale), int(max_loc[1] / scale))
        if max_val < 20: return None, 0.0, global_max_loc
        center_x, center_y = max_loc
        small_w = int(prev_w * scale)
        small_h = int(prev_h * scale)
        x1 = max(0, center_x - small_w // 2)
        y1 = max(0, center_y - small_h // 2)
        orig_x = int(x1 / scale)
        orig_y = int(y1 / scale)
        new_bbox = (orig_x, orig_y, prev_w, prev_h)
        sim = self.verify(frame, new_bbox)
        if sim > 0.45: return new_bbox, sim, global_max_loc
        return None, sim, global_max_loc

# ==========================================
# 1. 自定义可交互的 QLabel (保持不变)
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
# 2. 后端核心逻辑 (引入卡尔曼滤波与防过冲控制)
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
        self._track_state = 'NORMAL'
        self._last_good_bbox = None
        self._lost_frames = 0
        self._max_lost_frames = 150
        self._frame_count = 0
        self._is_first_control_frame = True
        
        # 【核心新增】卡尔曼滤波器初始化 (状态: x, y, vx, vy | 观测: x, y)
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]], np.float32)
        self.kf.measurementMatrix = np.array([[1,0,0,0], [0,1,0,0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf_initialized = False
        
        # 控制状态变量
        self._smooth_yaw_speed = 0.0
        self._smooth_pitch_speed = 0.0
        self._occlusion_debounce = 0
        self._recovery_debounce = 0
        self._smooth_sim = 1.0
        
        self._is_recording = False
        self._video_writer = None
        self._record_filename = ""
        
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

    def connect_and_start(self, ip, port, rtsp_url):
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
            
            self.log_signal.emit(f"Initializing SIYI SDK ({ip}:{port})...")
            self.cam = SIYISDK(server_ip=ip, port=port, debug=False)
            if not self.cam.connect(maxWaitTime=5.0, maxRetries=3):
                self.log_signal.emit("❌ Failed to connect to camera.")
                self.connection_failed_signal.emit()
                return
            
            self.log_signal.emit("✅ Connected!")
            cam_str = self.cam.getCameraTypeString()
            self.log_signal.emit(f"📷 {cam_str} | FW: {self.cam.getFirmwareVersion()}")
            
            paths = [
                rtsp_url,
                f"rtsp://{ip}:{rtsp_url.split(':')[2].split('/')[0]}/main.264",
                f"rtsp://{ip}:{rtsp_url.split(':')[2].split('/')[0]}/live.264",
                f"rtsp://{ip}:{rtsp_url.split(':')[2].split('/')[0]}/video1", 
                f"rtsp://{ip}:{rtsp_url.split(':')[2].split('/')[0]}/stream.264"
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
                        self.rtsp = SIYIRTSP(rtsp_url=url, cam_name=cam_str, debug=False, use_udp=True)
                        break
            
            if not self.rtsp:
                self.log_signal.emit("❌ No RTSP stream found.")
                self.connection_failed_signal.emit()
                return
            
            time.sleep(1.0)
            self.log_signal.emit("✅ Ready. Drag to track.")
            self.connection_success_signal.emit()
            
        except Exception as e:
            self.log_signal.emit(f"❌ Fatal Error: {e}")
            self.connection_failed_signal.emit()

    def disconnect_camera(self):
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
        
        # 重置卡尔曼滤波器状态
        self.kf_initialized = False
        self.kf.statePost = np.array([x + w/2, y + h/2, 0, 0], dtype=np.float32).reshape(4, 1)
        
        # 重置控制变量
        self._smooth_yaw_speed = 0.0
        self._smooth_pitch_speed = 0.0
        self._occlusion_debounce = 0
        self._recovery_debounce = 0
        self._smooth_sim = 1.0
        
        self.set_gimbal_speed(0, 0)

    def stop_tracking(self):
        self._tracking_mode = False
        self._tracker = None
        self._track_state = 'NORMAL'
        self._current_search_loc = None
        self._tracker_bbox = None      
        self._last_good_bbox = None    
        self.set_gimbal_speed(0, 0)
        self.log_signal.emit("⏹️ Tracking Stopped.")

    def take_screenshot(self):
        if not self.rtsp: return
        frame = self.rtsp.getFrame()
        if frame is not None:
            frame = cv2.flip(frame, 0)
            screenshot_dir = os.path.join(APP_DIR, "screenshots")
            os.makedirs(screenshot_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(screenshot_dir, f"screenshot_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            self.log_signal.emit(f"📸 Saved: {filename}")

    def start_recording(self):
        if not self.rtsp: return
        frame = self.rtsp.getFrame()
        if frame is not None:
            frame = cv2.flip(frame, 0)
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

    def process_stream(self):
        if not self.cam or not self.rtsp: return
        frame = self.rtsp.getFrame()
        if frame is not None:
            frame = cv2.flip(frame, 0)
            if self._is_recording and self._video_writer:
                self._video_writer.write(frame)
                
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
                        self.log_signal.emit(f"✅ {self._tracker_name} Init.")
                    else:
                        self._tracking_mode = False
                        self.tracking_lost_signal.emit()
                
                if self._tracker and not just_initialized:
                    success, bbox = self._tracker.update(frame)
                    
                    # 防遮挡相似度验证 (EMA平滑)
                    if self._frame_count % 2 == 0:
                        raw_sim = self._verifier.verify(frame, bbox)
                        self._smooth_sim = 0.6 * self._smooth_sim + 0.4 * raw_sim
                    is_similar = self._smooth_sim > 0.45

                    if success:
                        if is_similar:
                            self._occlusion_debounce = 0
                            if self._track_state != 'NORMAL':
                                self._recovery_debounce += 1
                                if self._recovery_debounce >= 5:
                                    self.log_signal.emit("✅ Target Re-acquired!")
                                    self._track_state = 'NORMAL'
                                    self._current_search_loc = None
                                    self._lost_frames = 0
                                    self._is_first_control_frame = True
                            
                            if self._track_state == 'NORMAL':
                                self._recovery_debounce = 0
                                
                                # 【核心】：获取 BBox 中心，喂给卡尔曼滤波器
                                x, y, w, h = bbox
                                raw_cx = x + w / 2
                                raw_cy = y + h / 2
                                
                                # 卡尔曼滤波更新与预测
                                measurement = np.array([raw_cx, raw_cy], np.float32).reshape(2, 1)
                                if not self.kf_initialized:
                                    self.kf.correct(measurement)
                                    self.kf_initialized = True
                                
                                self.kf.correct(measurement)
                                prediction = self.kf.predict()
                                
                                # 提取平滑后的位置和速度
                                filtered_cx = prediction[0][0]
                                filtered_cy = prediction[1][0]
                                filtered_vx = prediction[2][0] # 像素/帧
                                filtered_vy = prediction[3][0]
                                
                                self._tracker_bbox = bbox
                                self._last_good_bbox = bbox
                                self._control_gimbal(frame, filtered_cx, filtered_cy, filtered_vx, filtered_vy)
                        else:
                            self._recovery_debounce = 0
                            if self._track_state == 'NORMAL':
                                self._occlusion_debounce += 1
                                if self._occlusion_debounce >= 5:
                                    self.log_signal.emit("⚠️ Occlusion Detected! Holding...")
                                    self._track_state = 'OCCLUDED'
                                    self.set_gimbal_speed(0, 0)
                            elif self._track_state == 'OCCLUDED':
                                self.set_gimbal_speed(0, 0)
                            self._lost_frames += 1
                    else:
                        self._occlusion_debounce = 0
                        self._recovery_debounce = 0
                        if self._track_state != 'SEARCHING':
                            self.log_signal.emit("❌ Tracking Lost! Global Scanning...")
                            self._track_state = 'SEARCHING'
                            self.set_gimbal_speed(0, 0)
                        self._lost_frames += 1

                    if self._track_state in ['OCCLUDED', 'SEARCHING']:
                        if self._lost_frames > self._max_lost_frames:
                            self.log_signal.emit("❌ Target lost permanently.")
                            self.stop_tracking()
                            self.tracking_lost_signal.emit()
                        else:
                            search_bbox = self._last_good_bbox if self._last_good_bbox else self._tracker_bbox
                            prev_w, prev_h = search_bbox[2], search_bbox[3]
                            new_bbox, new_sim, search_loc = None, 0.0, None
                            if self._track_state == 'OCCLUDED':
                                new_bbox, new_sim = self._verifier.search_target_local(frame, search_bbox, scale_factor=3.0)
                            elif self._track_state == 'SEARCHING':
                                new_bbox, new_sim, search_loc = self._verifier.search_target_global(frame, prev_w, prev_h)
                            self._current_search_loc = search_loc 
                            if new_bbox is not None:
                                if self._track_state != 'NORMAL':
                                    self.log_signal.emit(f"✅ Recovered! Sim: {new_sim:.2f}")
                                self._tracker_bbox = new_bbox
                                self._last_good_bbox = new_bbox
                                self._tracker.init(frame, self._tracker_bbox)
                                self._verifier.extract_signature(frame, self._tracker_bbox)
                                self._track_state = 'NORMAL'
                                self._lost_frames = 0
                                self._is_first_control_frame = True
                                self._current_search_loc = None
                                self.kf_initialized = False # 重置卡尔曼

            # OSD 绘制
            yaw, pitch, roll = self.cam.getAttitude()
            zoom = self.cam.getCurrentZoomLevel()
            mode_str = {0: "LOCK", 1: "FOLLOW", 2: "FPV"}.get(self.cam.getMotionMode(), "UNK")
            
            if self._track_state == 'NORMAL': status_text, color = "TRACKING", (0, 255, 0)
            elif self._track_state == 'OCCLUDED': status_text, color = "OCCLUDED (HOLD)", (0, 255, 255)
            elif self._track_state == 'SEARCHING': status_text, color = "SEARCHING GLOBAL...", (0, 0, 255)
            else: status_text, color = "IDLE", (128, 128, 128)

            cv2.putText(frame, f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f} | {status_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Zoom: {zoom:4.1f}x      Mode: {mode_str}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if self._tracker_bbox and self._track_state != 'IDLE' and not just_initialized:
                x, y, w, h = [int(v) for v in self._tracker_bbox]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            if self._track_state == 'SEARCHING' and self._current_search_loc:
                sx, sy = self._current_search_loc
                cv2.circle(frame, (sx, sy), 20, (0, 0, 255), 2)
                cv2.line(frame, (sx-30, sy), (sx+30, sy), (0, 0, 255), 2)
                cv2.line(frame, (sx, sy-30), (sx, sy+30), (0, 0, 255), 2)
            
            if self._is_recording:
                cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (frame.shape[1] - 80, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            self.frame_signal.emit(frame)

    # ================= 核心重构：卡尔曼滤波 + 防过冲非线性控制 =================
    def _control_gimbal(self, frame, filtered_cx, filtered_cy, filtered_vx, filtered_vy):
        frame_h, frame_w = frame.shape[:2]
        center_x, center_y = frame_w / 2, frame_h / 2
        
        # 计算平滑后的误差
        error_x = filtered_cx - center_x
        error_y = filtered_cy - center_y
        
        # 归一化误差 [-1.0, 1.0]
        nx = error_x / center_x
        ny = error_y / center_y
        
        # 归一化速度 (像素/帧 转换为 归一化速度/帧)
        norm_vx = filtered_vx / center_x
        norm_vy = filtered_vy / center_y
        
        # 控制参数
        DEADZONE = 0.05       # 绝对死区
        MAX_SPEED_YAW = 60
        MAX_SPEED_PITCH = 40
        
        yaw_speed = 0.0
        pitch_speed = 0.0
        
        # ================= Yaw 轴防震荡控制 =================
        if abs(nx) < DEADZONE:
            yaw_speed = 0.0  # 死区内绝对停止
        else:
            # 1. 非线性比例项 (P)：误差大时速度快，误差小时速度慢
            kp = 2.5 if abs(nx) > 0.2 else 1.2
            p_term = -np.sign(nx) * min(abs(nx) * kp, 1.0) * MAX_SPEED_YAW
            
            # 2. 速度前馈阻尼项 (D)：利用卡尔曼滤波出的速度。
            # 如果目标正在靠近中心 (vx 与 nx 符号相反)，我们需要提前减速。
            d_term = - (norm_vx * 1.5) * MAX_SPEED_YAW 
            
            yaw_speed = p_term + d_term
            
            # 【核心防过冲截断机制】：
            # 如果误差已经较小 (abs(nx) < 0.15)，且正在冲过中心 (vx 与 nx 同号，说明已经过头了)
            # 此时如果计算出反向速度，直接截断为 0，让电机刹车，依靠惯性停下。
            if abs(nx) < 0.15 and ((nx > 0 and norm_vx > 0) or (nx < 0 and norm_vx < 0)):
                yaw_speed = 0.0

        # ================= Pitch 轴防震荡控制 (同理) =================
        if abs(ny) < DEADZONE:
            pitch_speed = 0.0
        else:
            kp = 2.0 if abs(ny) > 0.2 else 1.0
            p_term = -np.sign(ny) * min(abs(ny) * kp, 1.0) * MAX_SPEED_PITCH
            d_term = - (norm_vy * 1.5) * MAX_SPEED_PITCH
            pitch_speed = p_term + d_term
            
            if abs(ny) < 0.15 and ((ny > 0 and norm_vy > 0) or (ny < 0 and norm_vy < 0)):
                pitch_speed = 0.0

        # 限幅
        yaw_speed = max(-MAX_SPEED_YAW, min(MAX_SPEED_YAW, yaw_speed))
        pitch_speed = max(-MAX_SPEED_PITCH, min(MAX_SPEED_PITCH, pitch_speed))
        
        # 最后一道防线：EMA 平滑最终输出指令，消除毛刺
        SMOOTH_ALPHA = 0.4
        self._smooth_yaw_speed = SMOOTH_ALPHA * yaw_speed + (1 - SMOOTH_ALPHA) * self._smooth_yaw_speed
        self._smooth_pitch_speed = SMOOTH_ALPHA * pitch_speed + (1 - SMOOTH_ALPHA) * self._smooth_pitch_speed
        
        final_yaw = int(self._smooth_yaw_speed)
        final_pitch = int(self._smooth_pitch_speed)
        
        # 极小速度截断 (克服静摩擦阈值)
        if abs(final_yaw) < 3: final_yaw = 0
        if abs(final_pitch) < 3: final_pitch = 0
            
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
            self.log_signal.emit("⚠️ EMERGENCY STOP")

# ==========================================
# 3. 前端 UI (保持不变)
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SIYI Gimbal Pro (Kalman & Anti-Oscillation)")
        self.resize(1100, 750)
        
        self._app_state = 'IDLE' 
        self._freeze_video = False  
        self._was_tracking_before_drag = False 
        self._pixmap_w = self._pixmap_h = self._frame_w = self._frame_h = 0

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

        self.video_label = TrackingLabel("Initializing...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; color: white; border: 2px solid #444;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding) 
        
        self.video_label.clicked.connect(self.on_label_clicked)
        self.video_label.roi_selected.connect(self.on_roi_selected)
        self.video_label.drag_started.connect(self.on_drag_started) 
        main_layout.addWidget(self.video_label, stretch=3)

        right_panel = QVBoxLayout()
        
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

        media_group = QGroupBox("Media Capture")
        media_layout = QHBoxLayout()
        self.btn_screenshot = QPushButton("📷 Screenshot")
        self.btn_record = QPushButton("🔴 Start Record")
        self.btn_record.setStyleSheet("background-color: #5bc0de; color: white; font-weight: bold;")
        media_layout.addWidget(self.btn_screenshot)
        media_layout.addWidget(self.btn_record)
        media_group.setLayout(media_layout)
        right_panel.addWidget(media_group)

        status_group = QGroupBox("Status & Gimbal Info")
        status_layout = QGridLayout()
        self.lbl_yaw, self.lbl_pitch, self.lbl_zoom, self.lbl_mode = QLabel("0.0"), QLabel("0.0"), QLabel("1.0x"), QLabel("UNK")
        self.lbl_record, self.lbl_mount = QLabel("OFF"), QLabel("Normal")
        
        status_layout.addWidget(QLabel("Yaw:"), 0, 0); status_layout.addWidget(self.lbl_yaw, 0, 1)
        status_layout.addWidget(QLabel("Pitch:"), 1, 0); status_layout.addWidget(self.lbl_pitch, 1, 1)
        status_layout.addWidget(QLabel("Zoom:"), 2, 0); status_layout.addWidget(self.lbl_zoom, 2, 1)
        status_layout.addWidget(QLabel("Mode:"), 3, 0); status_layout.addWidget(self.lbl_mode, 3, 1)
        status_layout.addWidget(QLabel("Record:"), 4, 0); status_layout.addWidget(self.lbl_record, 4, 1)
        status_layout.addWidget(QLabel("Mount:"), 5, 0); status_layout.addWidget(self.lbl_mount, 5, 1)
        status_group.setLayout(status_layout)
        right_panel.addWidget(status_group)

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

        ctrl_group = QGroupBox("Tracking")
        ctrl_layout = QHBoxLayout()
        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["CSRT (Recommended)", "KCF (Balanced)", "MOSSE (Fast)"])
        self.combo_tracker.currentTextChanged.connect(self.worker.set_tracker_type)
        self.btn_track = QPushButton("Start Tracking (Drag)")
        self.btn_track.setMinimumHeight(40)
        self.btn_track.setStyleSheet("background-color: #f0ad4e; color: white; font-weight: bold; font-size: 14px;")
        ctrl_layout.addWidget(self.combo_tracker, 1)
        ctrl_layout.addWidget(self.btn_track, 1)
        ctrl_group.setLayout(ctrl_layout)
        right_panel.addWidget(ctrl_group)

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

        log_group = QGroupBox("Logs")
        log_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFixedHeight(120)
        self.txt_log.setStyleSheet("background-color: #2b2b2b; color: #00ff00; font-family: Consolas;")
        log_layout.addWidget(self.txt_log)
        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        main_layout.addLayout(right_panel, stretch=1)

        self.btn_connect.clicked.connect(self.on_connect_btn_clicked)
        self.btn_screenshot.clicked.connect(self.on_screenshot_clicked)
        self.btn_record.clicked.connect(self.on_record_clicked)
        self.btn_track.clicked.connect(self.toggle_tracking_mode)
        self.btn_zoom_in.pressed.connect(lambda: self.worker.set_zoom(1))
        self.btn_zoom_in.released.connect(lambda: self.worker.set_zoom(0))
        self.btn_zoom_out.pressed.connect(lambda: self.worker.set_zoom(-1))
        self.btn_zoom_out.released.connect(lambda: self.worker.set_zoom(0))
        self._update_ui_for_state()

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
        msg = """<b>SIYI Gimbal Pro - 详细使用帮助</b><br><br>
        <b>1. 鼠标操控：</b><br>
        - <b>左键拖拽</b>：框选目标，松开后自动 AI 跟踪。<br>
        - <b>左键单击</b>：云台自动转动，将点击位置移至画面中心。<br><br>
        <b>2. 键盘快捷键：</b><br>
        - <b>W / S / A / D</b>：Pitch/Yaw 轴 手动旋转。<br>
        - <b>+ / -</b>：变焦 放大 / 缩小。<br>
        - <b>1 / 2 / 3</b>：切换 Lock / Follow / FPV 模式。<br>
        - <b>C</b>：云台一键回中。<br>
        - <b>Space</b>：急停。<br>
        - <b>ESC</b>：停止跟踪。<br>
        - <b>F11</b>：全屏切换。<br><br>
        <b>3. 智能防诱导与防震荡：</b><br>
        - 目标被遮挡时云台自动锁定。<br>
        - 采用卡尔曼滤波与防过冲算法，快速跟踪后稳稳停住，不来回晃动。
        """
        QMessageBox.information(self, "使用帮助 (Usage Guide)", msg)

    def show_protocol_specs(self):
        msg = """<b>SIYI 云台相机 SDK 协议说明</b><br><br>
        <b>1. 通信接口：</b><br>
        - 默认 IP：192.168.144.25<br>
        - 控制端口 (Ctrl)：37260<br>
        - RTSP 端口：8554<br><br>
        <b>2. 核心指令 (CMD_ID)：</b><br>
        - <b>0x07</b>：云台速度控制<br>
        - <b>0x0E</b>：设置绝对角度<br>
        - <b>0x0C</b>：拍照/录像/模式切换<br>
        - <b>0x0A</b>：获取系统信息 (Record/Mount/Mode)<br>
        """
        QMessageBox.information(self, "协议说明 (Protocol Specs)", msg)

    def show_contact_info(self):
        msg = """<b>SIYI Gimbal Pro Test Suite</b><br>
        版本：v1.0 (Kalman & Anti-Oscillation)<br><br>
        <b>开发者 / Developer</b><br>
        - 邮箱 (Email): <a href="mailto:awublack@126.com">awublack@126.com</a><br>
        - 电话 (Phone): 13504316907<br><br>
        欢迎联系反馈问题或交流技术！"""
        QMessageBox.information(self, "关于 / 联系 (About / Contact)", msg)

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
        self.video_label.setText("Connection Failed. Check settings.")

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
        if self.worker.rtsp: self.worker.take_screenshot()
        else: self.append_log("⚠️ Not connected.")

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
        else: self.append_log("⚠️ Not connected.")

    def update_video_frame(self, frame):
        if self._freeze_video: return 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)
        self._pixmap_w, self._pixmap_h, self._frame_w, self._frame_h = pix.width(), pix.height(), w, h

    def update_status_panel(self, s):
        self.lbl_yaw.setText(f"{s['yaw']:.1f}°")
        self.lbl_pitch.setText(f"{s['pitch']:.1f}°")
        self.lbl_zoom.setText(f"{s['zoom']:.1f}x")
        self.lbl_mode.setText({0:"LOCK", 1:"FOLLOW", 2:"FPV"}.get(s['mode'], "UNK"))
        
        rec_state = s.get('record', 0)
        self.lbl_record.setText({0: "OFF", 1: "ON", 2: "No TF", 3: "Loss"}.get(rec_state, "UNK"))
        
        mount_dir = s.get('mount', 1)
        self.lbl_mount.setText({1: "Normal", 2: "Inverted"}.get(mount_dir, "UNK"))
        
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
        else: self.append_log("🖱️ Drag to select...")
        self.video_label.setCursor(Qt.CrossCursor)

    def stop_tracking_all(self):
        self._app_state = 'IDLE'
        self._freeze_video = False
        self.worker.stop_tracking()
        self._update_ui_for_state()

    def on_drag_started(self):
        self._was_tracking_before_drag = (self._app_state == 'TRACKING')
        self._freeze_video = True
        self._app_state = 'SELECTING'

    def on_roi_selected(self, x1, y1, w, h):
        self._freeze_video = False  
        if self._was_tracking_before_drag:
            self.worker.stop_tracking()
            self.append_log("🔄 Interrupting old...")
        else: self.append_log("📸 ROI selected.")
        if self._pixmap_w == 0: return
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

    def keyPressEvent(self, event):
        k = event.key()
        
        if k == Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
            
        if k == Qt.Key_T: self.toggle_tracking_mode(); return
        if k == Qt.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
            elif self._app_state != 'IDLE': 
                self.stop_tracking_all()
            return
            
        if self._app_state != 'IDLE': return
        
        if k == Qt.Key_W: self.worker.set_gimbal_speed(0, 30)
        elif k == Qt.Key_S: self.worker.set_gimbal_speed(0, -30)
        elif k == Qt.Key_A: self.worker.set_gimbal_speed(30, 0)
        elif k == Qt.Key_D: self.worker.set_gimbal_speed(-30, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal]: self.worker.set_zoom(1)
        elif k in [Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(-1)
        elif k == Qt.Key_1: self.worker.set_mode(0)
        elif k == Qt.Key_2: self.worker.set_mode(1)
        elif k == Qt.Key_3: self.worker.set_mode(2)
        elif k == Qt.Key_C: self.worker.center_gimbal()
        elif k == Qt.Key_Space: self.worker.emergency_stop()

    def keyReleaseEvent(self, event):
        if self._app_state != 'IDLE': return
        k = event.key()
        if k in [Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D]: self.worker.set_gimbal_speed(0, 0)
        elif k in [Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_Underscore]: self.worker.set_zoom(0)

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
