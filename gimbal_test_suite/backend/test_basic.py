"""
基础功能测试
测试连接、固件、硬件 ID 等基础功能
"""
import pytest
from time import sleep


@pytest.mark.basic
def test_connection(connected_sdk):
    """测试云台连接"""
    assert connected_sdk.isConnected(), "云台连接失败"


@pytest.mark.basic
def test_firmware_version(connected_sdk):
    """测试固件版本获取"""
    connected_sdk.requestFirmwareVersion()
    sleep(0.5)
    fw_ver = connected_sdk.getFirmwareVersion()
    
    # 验证固件版本不为空
    assert fw_ver.code_board_ver or fw_ver.gimbal_firmware_ver, "固件版本为空"
    print(f"\n硬件版本：{fw_ver.code_board_ver}")
    print(f"云台固件：{fw_ver.gimbal_firmware_ver}")
    print(f"变焦固件：{fw_ver.zoom_firmware_ver}")


@pytest.mark.basic
def test_hardware_id(connected_sdk):
    """测试硬件 ID 获取"""
    connected_sdk.requestHardwareID()
    sleep(0.5)
    hw_id = connected_sdk.getHardwareID()
    cam_type = connected_sdk.getCameraTypeString()
    
    assert hw_id, "硬件 ID 为空"
    print(f"\n硬件 ID: {hw_id}")
    print(f"相机型号：{cam_type}")


@pytest.mark.basic
def test_gimbal_info(connected_sdk):
    """测试云台信息获取"""
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    
    recording_state = connected_sdk.getRecordingState()
    motion_mode = connected_sdk.getMotionMode()
    mount_dir = connected_sdk.getMountingDirection()
    
    print(f"\n录像状态：{recording_state}")
    print(f"运动模式：{motion_mode}")
    print(f"安装方向：{mount_dir}")
    
    # 验证数据有效性
    assert recording_state in [0, 1, 2, 3], "录像状态异常"
    assert motion_mode in [0, 1, 2], "运动模式异常"
    assert mount_dir in [0, 1], "安装方向异常"


@pytest.mark.basic
def test_attitude(connected_sdk):
    """测试云台姿态获取"""
    for i in range(3):
        connected_sdk.requestGimbalAttitude()
        sleep(0.2)
    
    attitude = connected_sdk.getAttitude()
    att_speed = connected_sdk.getAttitudeSpeed()
    
    print(f"\n姿态 (yaw, pitch, roll): {attitude}")
    print(f"角速度 (yaw, pitch, roll): {att_speed}")
    
    # 验证角度范围
    yaw, pitch, roll = attitude
    assert -180 <= yaw <= 180, f"yaw 角度超出范围：{yaw}"
    assert -90 <= pitch <= 90, f"pitch 角度超出范围：{pitch}"
    assert -45 <= roll <= 45, f"roll 角度超出范围：{roll}"


@pytest.mark.basic
def test_zoom_level(connected_sdk):
    """测试变焦级别获取"""
    connected_sdk.requestCurrentZoomLevel()
    sleep(0.5)
    
    zoom_level = connected_sdk.getZoomLevel()
    print(f"\n当前变焦级别：{zoom_level}")
    
    # 验证变焦级别
    assert zoom_level >= 1.0, f"变焦级别异常：{zoom_level}"


@pytest.mark.basic
def test_disconnect_reconnect(sdk):
    """测试断开重连"""
    # 断开
    sdk.disconnect()
    assert not sdk.isConnected(), "断开连接失败"
    
    # 重连
    result = sdk.connect(maxWaitTime=5.0, maxRetries=2)
    assert result, "重连失败"
    assert sdk.isConnected(), "重连后状态异常"