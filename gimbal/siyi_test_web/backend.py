#!/usr/bin/env python3
"""
SIYI 云台测试后端服务
功能覆盖：
- 云台旋转控制（ yaw/pitch/roll）
- 云台模式切换（锁定/跟随/FPV）
- 云台回中
- 云台角度设置
- 云台速度控制
- 变焦控制（手动/绝对）
- 自动/手动对焦
- 录像控制
- 温度读取
- 云台/相机重启
- 图像模式切换
- 热成像调色板
- RTSP 视频流
- 固件版本/硬件 ID 获取
- 云台信息获取
- 姿态数据流
"""

import asyncio
import json
import socket
import struct
import logging
import os
import sys
import threading
import time
from aiohttp import web, WSMsgType

# 添加 SDK 路径
sys.path.insert(0, '/home/awu/GimbalVideoFunctions/gimbal')
from siyi_sdk.siyi_sdk import SIYISDK

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('siyi-test-backend')

# ==================== 全局状态 ====================
class GimbalState:
    def __init__(self):
        self.lock = threading.Lock()
        self.sdk = None
        self.connected = False
        self.attitude = {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}
        self.gimbal_info = {}
        self.hardware_id = ''
        self.firmware_ver = ''
        self.zoom_level = 1.0
        self.recording_state = False
        self.mode = 'LOCK'  # LOCK, FOLLOW, FPV
        self.temperature = 0.0
        
g_state = GimbalState()

# ==================== SDK 管理 ====================
def init_sdk():
    """初始化 SDK 连接"""
    try:
        g_state.sdk = SIYISDK(server_ip="192.168.144.25", port=37260, debug=False)
        g_state.sdk.connect(maxWaitTime=5.0, maxRetries=3)
        time.sleep(1)
        with g_state.lock:
            g_state.connected = g_state.sdk.getConnected()
        logger.info("✅ SDK 连接成功")
        return True
    except Exception as e:
        logger.error(f"❌ SDK 连接失败：{e}")
        return False

def get_sdk():
    """获取 SDK 实例"""
    if g_state.sdk is None:
        init_sdk()
    return g_state.sdk

# ==================== API 处理函数 ====================

# --- 基础连接 ---
async def handle_connect(request):
    """连接云台"""
    try:
        success = init_sdk()
        if success:
            # 获取基本信息
            sdk = get_sdk()
            time.sleep(0.5)
            with g_state.lock:
                g_state.hardware_id = sdk._hw_msg.id if sdk._hw_msg else ""
                g_state.firmware_ver = sdk._fw_msg.gimbal_firmware_ver if sdk._fw_msg else ""
            
            return web.json_response({
                'status': 'success',
                'connected': True,
                'hardware_id': g_state.hardware_id,
                'firmware_ver': g_state.firmware_ver
            })
        else:
            return web.json_response({'status': 'error', 'reason': '连接失败'}, status=500)
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_disconnect(request):
    """断开连接"""
    try:
        if g_state.sdk:
            g_state.sdk.disconnect()
        with g_state.lock:
            g_state.connected = False
            g_state.sdk = None
        return web.json_response({'status': 'success', 'disconnected': True})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 云台控制 ---
async def handle_gimbal_rotate(request):
    """云台旋转控制"""
    try:
        data = await request.json()
        yaw_speed = int(data.get('yaw_speed', 0))
        pitch_speed = int(data.get('pitch_speed', 0))
        
        sdk = get_sdk()
        success = sdk.controlGimbalRotation(yaw_speed, pitch_speed)
        
        return web.json_response({
            'status': 'success' if success else 'failed',
            'yaw_speed': yaw_speed,
            'pitch_speed': pitch_speed
        })
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_center_gimbal(request):
    """云台回中"""
    try:
        sdk = get_sdk()
        success = sdk.centerGimbal()
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_set_angles(request):
    """设置云台绝对角度"""
    try:
        data = await request.json()
        yaw = float(data.get('yaw', 0))
        pitch = float(data.get('pitch', 0))
        
        sdk = get_sdk()
        success = sdk.setGimbalAngles(yaw, pitch, 0)
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_set_mode(request):
    """设置云台模式"""
    try:
        data = await request.json()
        mode = data.get('mode', 'LOCK')  # LOCK, FOLLOW, FPV
        
        sdk = get_sdk()
        if mode == 'LOCK':
            success = sdk.setLockMode()
        elif mode == 'FOLLOW':
            success = sdk.setFollowMode()
        elif mode == 'FPV':
            success = sdk.setFpvMode()
        else:
            return web.json_response({'status': 'error', 'reason': '无效模式'}, status=400)
        
        with g_state.lock:
            g_state.mode = mode
        
        return web.json_response({'status': 'success' if success else 'failed', 'mode': mode})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_gimbal_reset(request):
    """云台重置"""
    try:
        sdk = get_sdk()
        success = sdk.resetGimbal()
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 变焦控制 ---
async def handle_zoom(request):
    """手动变焦"""
    try:
        data = await request.json()
        level = int(data.get('level', 0))  # 1-40
        
        sdk = get_sdk()
        success = sdk.manualZoom(abs(level))
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_absolute_zoom(request):
    """绝对变焦"""
    try:
        data = await request.json()
        zoom = float(data.get('zoom', 1.0))
        
        sdk = get_sdk()
        success = sdk.requestAbsoluteZoom(zoom)
        with g_state.lock:
            g_state.zoom_level = zoom
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 对焦控制 ---
async def handle_auto_focus(request):
    """自动对焦"""
    try:
        sdk = get_sdk()
        success = sdk.setAutoFocus()
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

async def handle_manual_focus(request):
    """手动对焦"""
    try:
        data = await request.json()
        focus = int(data.get('focus', 0))
        
        sdk = get_sdk()
        success = sdk.manualFocus(focus)
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 录像控制 ---
async def handle_record(request):
    """录像控制"""
    try:
        data = await request.json()
        action = data.get('action', 'stop')  # start, stop
        
        sdk = get_sdk()
        if action == 'start':
            success = sdk.startRecording()
        elif action == 'stop':
            success = sdk.stopRecording()
        else:
            return web.json_response({'status': 'error', 'reason': '无效操作'}, status=400)
        
        with g_state.lock:
            g_state.recording_state = (action == 'start')
        
        return web.json_response({'status': 'success' if success else 'failed', 'state': g_state.recording_state})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 温度读取 ---
async def handle_temperature(request):
    """读取温度"""
    try:
        data = await request.json()
        x = float(data.get('x', 0.5))
        y = float(data.get('y', 0.5))
        
        sdk = get_sdk()
        temp, px, py = sdk.getTemperatureAtPoint(x, y)
        with g_state.lock:
            g_state.temperature = temp
        
        return web.json_response({
            'status': 'success',
            'temperature': temp,
            'x': px,
            'y': py
        })
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 重启控制 ---
async def handle_soft_restart(request):
    """软重启"""
    try:
        sdk = get_sdk()
        success = sdk.gimbalCameraSoftRestart()
        return web.json_response({'status': 'success' if success else 'failed'})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 图像模式 ---
async def handle_image_mode(request):
    """设置图像模式"""
    try:
        data = await request.json()
        mode = int(data.get('mode', 0))
        
        sdk = get_sdk()
        success = sdk.sendGimbalCameraImageModeRequest(mode)
        return web.json_response({'status': 'success' if success else 'failed', 'mode': mode})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 热成像调色板 ---
async def handle_thermal_palette(request):
    """设置热成像调色板"""
    try:
        data = await request.json()
        palette = int(data.get('palette', 0))  # 0: White_Hot, 2: Sepia, 3: Ironbow
        
        sdk = get_sdk()
        success = sdk.sendThermalPalette(palette)
        return web.json_response({'status': 'success' if success else 'failed', 'palette': palette})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# --- 信息查询 ---
async def handle_status(request):
    """获取系统状态"""
    with g_state.lock:
        return web.json_response({
            'connected': g_state.connected,
            'hardware_id': g_state.hardware_id,
            'firmware_ver': g_state.firmware_ver,
            'attitude': g_state.attitude,
            'zoom_level': g_state.zoom_level,
            'recording_state': g_state.recording_state,
            'mode': g_state.mode,
            'temperature': g_state.temperature
        })

async def handle_gimbal_info(request):
    """获取云台详细信息"""
    try:
        sdk = get_sdk()
        # 触发信息更新
        sdk.requestGimbalInfo()
        time.sleep(0.5)
        
        info = {
            'hardware_id': sdk._hw_msg.id if sdk._hw_msg else "",
            'firmware_ver': sdk._fw_msg.gimbal_firmware_ver if sdk._fw_msg else "",
            'zoom_level': sdk._manualZoom_msg.level if sdk._manualZoom_msg else 1,
            'recording_state': sdk._record_msg.state if sdk._record_msg else 0,
            'mount_dir': sdk._mountDir_msg.dir if sdk._mountDir_msg else 0,
            'motion_mode': sdk._motionMode_msg.mode if sdk._motionMode_msg else 0
        }
        
        return web.json_response({'status': 'success', 'info': info})
    except Exception as e:
        return web.json_response({'status': 'error', 'reason': str(e)}, status=500)

# ==================== WebSocket 视频流 ====================
async def websocket_handler(request):
    """WebSocket 视频流"""
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    
    logger.info("🎥 WebSocket 视频流客户端连接")
    
    try:
        # 获取 RTSP URL
        rtsp_url = "rtsp://192.168.144.25:8554/main.264"
        
        # 发送 RTSP URL 给客户端
        await ws.send_json({
            'type': 'rtsp_url',
            'url': rtsp_url
        })
        
        while not ws.closed:
            msg = await ws.receive()
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                logger.info(f"收到客户端消息：{data}")
            elif msg.type == WSMsgType.ERROR:
                logger.error(f"WebSocket 错误：{ws.exception()}")
                break
    finally:
        logger.info("WebSocket 视频流客户端断开")
    return ws

# ==================== 应用初始化 ====================
async def init_app():
    app = web.Application()
    
    # 基础连接
    app.router.add_post('/api/connect', handle_connect)
    app.router.add_post('/api/disconnect', handle_disconnect)
    
    # 云台控制
    app.router.add_post('/api/gimbal/rotate', handle_gimbal_rotate)
    app.router.add_post('/api/gimbal/center', handle_center_gimbal)
    app.router.add_post('/api/gimbal/set_angles', handle_set_angles)
    app.router.add_post('/api/gimbal/set_mode', handle_set_mode)
    app.router.add_post('/api/gimbal/reset', handle_gimbal_reset)
    
    # 变焦控制
    app.router.add_post('/api/zoom/manual', handle_zoom)
    app.router.add_post('/api/zoom/absolute', handle_absolute_zoom)
    
    # 对焦控制
    app.router.add_post('/api/focus/auto', handle_auto_focus)
    app.router.add_post('/api/focus/manual', handle_manual_focus)
    
    # 录像控制
    app.router.add_post('/api/record', handle_record)
    
    # 温度读取
    app.router.add_post('/api/temperature', handle_temperature)
    
    # 重启控制
    app.router.add_post('/api/restart', handle_soft_restart)
    
    # 图像模式
    app.router.add_post('/api/image_mode', handle_image_mode)
    
    # 热成像调色板
    app.router.add_post('/api/thermal_palette', handle_thermal_palette)
    
    # 信息查询
    app.router.add_get('/api/status', handle_status)
    app.router.add_get('/api/gimbal/info', handle_gimbal_info)
    
    # WebSocket 视频流
    app.router.add_get('/api/ws', websocket_handler)
    
    # 静态文件
    app.router.add_get('/', lambda r: web.FileResponse(os.path.join(os.path.dirname(__file__), 'index.html')))
    app.router.add_get('/{path:.*}', lambda r: web.HTTPNotFound())
    
    return app

if __name__ == '__main__':
    logger.info("🚀 SIYI 云台测试后端服务启动中...")
    app = asyncio.get_event_loop().run_until_complete(init_app())
    web.run_app(app, host='0.0.0.0', port=8082)
    logger.info("✅ 服务运行在 http://0.0.0.0:8082")