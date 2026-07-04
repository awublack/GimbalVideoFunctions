"""
SIYI 云台 Web 测试界面后端
"""
from flask import Flask, render_template, jsonify, request
import sys
import os

# 添加 siyi_sdk 到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
siyi_sdk_path = os.path.join(parent_dir, "gimbal/siyi_sdk")
sys.path.insert(0, siyi_sdk_path)

from siyi_sdk import SIYISDK
from time import sleep

app = Flask(__name__)

# 全局 SDK 实例
cam = None


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/connect', methods=['POST'])
def connect():
    """连接云台"""
    global cam
    
    data = request.json
    ip = data.get('ip', '192.168.144.25')
    port = int(data.get('port', 37260))
    
    try:
        cam = SIYISDK(server_ip=ip, port=port, debug=False)
        if cam.connect(maxWaitTime=5.0, maxRetries=2):
            return jsonify({'success': True, 'message': '连接成功'})
        else:
            return jsonify({'success': False, 'message': '连接失败'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/disconnect', methods=['POST'])
def disconnect():
    """断开连接"""
    global cam
    
    if cam:
        cam.disconnect()
        cam = None
    
    return jsonify({'success': True, 'message': '已断开连接'})


@app.route('/api/status', methods=['GET'])
def get_status():
    """获取云台状态"""
    if not cam or not cam.isConnected():
        return jsonify({'connected': False})
    
    try:
        # 获取各种状态
        cam.requestGimbalInfo()
        cam.requestGimbalAttitude()
        cam.requestCurrentZoomLevel()
        sleep(0.5)
        
        attitude = cam.getAttitude()
        zoom = cam.getZoomLevel()
        
        return jsonify({
            'connected': True,
            'attitude': {
                'yaw': attitude[0],
                'pitch': attitude[1],
                'roll': attitude[2]
            },
            'zoom': zoom,
            'firmware': cam.getFirmwareVersion().gimbal_firmware_ver,
            'hardware_id': cam.getHardwareID(),
            'motion_mode': cam.getMotionMode(),
            'recording_state': cam.getRecordingState()
        })
    except Exception as e:
        return jsonify({'connected': False, 'error': str(e)})


@app.route('/api/gimbal/control', methods=['POST'])
def gimbal_control():
    """控制云台"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    data = request.json
    action = data.get('action')
    
    try:
        if action == 'center':
            cam.requestCenterGimbal()
        elif action == 'follow':
            cam.requestFollowMode()
        elif action == 'lock':
            cam.requestLockMode()
        elif action == 'fpv':
            cam.requestFPVMode()
        elif action == 'rotate':
            yaw = float(data.get('yaw', 0))
            pitch = float(data.get('pitch', 0))
            cam.requestSetAngles(yaw, pitch)
        elif action == 'speed':
            yaw_speed = int(data.get('yaw_speed', 0))
            pitch_speed = int(data.get('pitch_speed', 0))
            cam.requestGimbalSpeed(yaw_speed, pitch_speed)
        
        sleep(0.5)
        
        if action == 'rotate' or action == 'speed':
            attitude = cam.getAttitude()
            return jsonify({
                'success': True,
                'attitude': {
                    'yaw': attitude[0],
                    'pitch': attitude[1],
                    'roll': attitude[2]
                }
            })
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/camera/zoom', methods=['POST'])
def camera_zoom():
    """相机变焦"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    data = request.json
    action = data.get('action')
    
    try:
        if action == 'in':
            cam.requestZoomIn()
            sleep(0.3)
            cam.requestZoomHold()
        elif action == 'out':
            cam.requestZoomOut()
            sleep(0.3)
            cam.requestZoomHold()
        elif action == 'absolute':
            level = float(data.get('level', 1))
            cam.requestAbsoluteZoom(level)
        
        sleep(0.5)
        cam.requestCurrentZoomLevel()
        sleep(0.3)
        zoom = cam.getZoomLevel()
        
        return jsonify({'success': True, 'zoom': zoom})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/camera/focus', methods=['POST'])
def camera_focus():
    """相机对焦"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    data = request.json
    action = data.get('action')
    
    try:
        if action == 'auto':
            cam.requestAutoFocus()
        elif action == 'long':
            cam.requestLongFocus()
        elif action == 'close':
            cam.requestCloseFocus()
        elif action == 'hold':
            cam.requestFocusHold()
        
        sleep(0.5)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/camera/record', methods=['POST'])
def camera_record():
    """相机录像"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    try:
        cam.requestRecording()
        sleep(0.5)
        cam.requestGimbalInfo()
        sleep(0.3)
        state = cam.getRecordingState()
        
        return jsonify({
            'success': True,
            'state': state,
            'state_text': ['OFF', 'ON', 'TF_EMPTY', 'TD_DATA_LOSS'][state]
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/camera/photo', methods=['POST'])
def camera_photo():
    """相机拍照"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    try:
        cam.requestPhoto()
        sleep(1)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/info', methods=['GET'])
def get_info():
    """获取云台信息"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    try:
        cam.requestFirmwareVersion()
        cam.requestHardwareID()
        cam.requestGimbalInfo()
        sleep(1)
        
        fw = cam.getFirmwareVersion()
        hw_id = cam.getHardwareID()
        cam_type = cam.getCameraTypeString()
        
        return jsonify({
            'success': True,
            'firmware': {
                'hardware': fw.code_board_ver,
                'gimbal': fw.gimbal_firmware_ver,
                'zoom': fw.zoom_firmware_ver
            },
            'hardware_id': hw_id,
            'camera_type': cam_type,
            'motion_mode': cam.getMotionMode(),
            'recording_state': cam.getRecordingState(),
            'mounting_direction': cam.getMountingDirection()
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/test', methods=['POST'])
def run_test():
    """运行单个测试命令"""
    if not cam or not cam.isConnected():
        return jsonify({'success': False, 'message': '未连接'})
    
    data = request.json
    test = data.get('test')
    
    try:
        result = None
        if test == 'center':
            cam.requestCenterGimbal()
            sleep(1)
            attitude = cam.getAttitude()
            result = {'attitude': attitude}
        elif test == 'info':
            cam.requestGimbalInfo()
            sleep(0.5)
            result = {
                'motion_mode': cam.getMotionMode(),
                'recording_state': cam.getRecordingState()
            }
        elif test == 'zoom_in':
            cam.requestZoomIn()
            sleep(0.3)
            cam.requestZoomHold()
            sleep(0.5)
            cam.requestCurrentZoomLevel()
            sleep(0.3)
            result = {'zoom': cam.getZoomLevel()}
        elif test == 'zoom_out':
            cam.requestZoomOut()
            sleep(0.3)
            cam.requestZoomHold()
            sleep(0.5)
            cam.requestCurrentZoomLevel()
            sleep(0.3)
            result = {'zoom': cam.getZoomLevel()}
        
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)