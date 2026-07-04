"""
Pytest 配置文件
"""
import pytest
import os
import sys
import asyncio

# 添加 siyi_sdk 到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
siyi_sdk_path = os.path.join(parent_dir, "gimbal/siyi_sdk")
sys.path.insert(0, siyi_sdk_path)

from siyi_sdk import connect_udp, SIYIClient

# 全局配置
SIYI_IP = os.getenv("SIYI_IP", "192.168.144.25")
SIYI_PORT = int(os.getenv("SIYI_PORT", "37260"))
DEBUG = os.getenv("SIYI_DEBUG", "0") == "1"


@pytest.fixture(scope="session")
def sdk():
    """创建 SDK 实例（会话级别）"""
    async def create_client():
        client = await connect_udp(ip=SIYI_IP, port=SIYI_PORT, auto_reconnect=True)
        # 添加 isConnected 兼容性方法
        client._connected = True
        _orig_close = client.close
        async def _close_with_flag():
            client._connected = False
            return await _orig_close()
        client.close = _close_with_flag
        client.isConnected = lambda: client._connected
        return client
    
    loop = asyncio.get_event_loop()
    cam = loop.run_until_complete(create_client())
    yield cam
    # 清理：断开连接
    try:
        loop.run_until_complete(cam.close())
    except:
        pass


@pytest.fixture(scope="function")
def connected_sdk(sdk):
    """确保连接的 SDK 实例（函数级别）"""
    # SIYIClient 通过 connect_udp 已经连接
    yield sdk


@pytest.fixture(scope="session", autouse=True)
def setup_reports():
    """设置报告目录"""
    report_dir = os.path.join(parent_dir, "reports")
    os.makedirs(report_dir, exist_ok=True)
    yield report_dir


def pytest_configure(config):
    """Pytest 配置钩子"""
    config.addinivalue_line(
        "markers", 
        "basic: 基础功能测试标记"
    )
    config.addinivalue_line(
        "markers", 
        "gimbal: 云台控制测试标记"
    )
    config.addinivalue_line(
        "markers", 
        "camera: 相机功能测试标记"
    )
    config.addinivalue_line(
        "markers", 
        "stream: 视频流测试标记"
    )
    config.addinivalue_line(
        "markers", 
        "slow: 慢速测试标记"
    )