"""
云台控制测试
测试云台旋转、模式切换、速度控制等功能
"""
import pytest
from time import sleep


@pytest.mark.gimbal
def test_gimbal_rotation(connected_sdk):
    """测试云台旋转"""
    # 归中
    connected_sdk.requestCenterGimbal()
    sleep(1)
    
    # 测试 yaw 旋转
    connected_sdk.requestSetAngles(15, 0)
    sleep(1)
    attitude = connected_sdk.getAttitude()
    print(f"\nYaw +15°后姿态：{attitude}")
    
    # 测试 pitch 旋转
    connected_sdk.requestSetAngles(0, -10)
    sleep(1)
    attitude = connected_sdk.getAttitude()
    print(f"Pitch -10°后姿态：{attitude}")
    
    # 归中
    connected_sdk.requestCenterGimbal()
    sleep(1)
    attitude = connected_sdk.getAttitude()
    print(f"归中后姿态：{attitude}")


@pytest.mark.gimbal
def test_gimbal_speed(connected_sdk):
    """测试云台速度控制"""
    # 设置云台速度
    result = connected_sdk.requestGimbalSpeed(10, 5)
    sleep(0.5)
    print(f"\n设置云台速度 (yaw=10, pitch=5): {result}")
    
    # 停止
    result = connected_sdk.requestGimbalSpeed(0, 0)
    sleep(0.5)
    print(f"停止云台：{result}")


@pytest.mark.gimbal
def test_follow_mode(connected_sdk):
    """测试跟随模式"""
    connected_sdk.requestFollowMode()
    sleep(0.5)
    
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    mode = connected_sdk.getMotionMode()
    
    print(f"\n当前模式：{mode} (0=锁定，1=跟随，2=FPV)")
    assert mode == 1, f"跟随模式设置失败，当前模式：{mode}"


@pytest.mark.gimbal
def test_lock_mode(connected_sdk):
    """测试锁定模式"""
    connected_sdk.requestLockMode()
    sleep(0.5)
    
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    mode = connected_sdk.getMotionMode()
    
    print(f"\n当前模式：{mode} (0=锁定，1=跟随，2=FPV)")
    assert mode == 0, f"锁定模式设置失败，当前模式：{mode}"


@pytest.mark.gimbal
def test_fpv_mode(connected_sdk):
    """测试 FPV 模式"""
    connected_sdk.requestFPVMode()
    sleep(0.5)
    
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    mode = connected_sdk.getMotionMode()
    
    print(f"\n当前模式：{mode} (0=锁定，1=跟随，2=FPV)")
    assert mode == 2, f"FPV 模式设置失败，当前模式：{mode}"


@pytest.mark.gimbal
def test_center_gimbal(connected_sdk):
    """测试云台归中"""
    # 先旋转到某个角度
    connected_sdk.requestSetAngles(20, -15)
    sleep(1)
    
    # 归中
    connected_sdk.requestCenterGimbal()
    sleep(1)
    
    attitude = connected_sdk.getAttitude()
    print(f"\n归中后姿态：{attitude}")
    
    # 验证接近归中状态
    yaw, pitch, roll = attitude
    assert abs(yaw) < 5, f"归中后 yaw 偏差过大：{yaw}"
    assert abs(pitch) < 5, f"归中后 pitch 偏差过大：{pitch}"


@pytest.mark.gimbal
@pytest.mark.slow
def test_gimbal_range_test(connected_sdk):
    """测试云台旋转范围"""
    test_angles = [
        (0, 0),
        (15, 0),
        (-15, 0),
        (30, 0),
        (-30, 0),
        (0, -10),
        (0, -20),
        (0, 10),
        (15, -15),
        (-15, -15),
        (0, 0),  # 归中
    ]
    
    print("\n云台范围测试：")
    for yaw, pitch in test_angles:
        connected_sdk.requestSetAngles(yaw, pitch)
        sleep(1)
        attitude = connected_sdk.getAttitude()
        print(f"  设定 ({yaw:4}, {pitch:4}) -> 实际 ({attitude[0]:6.2f}, {attitude[1]:6.2f}, {attitude[2]:6.2f})")
        
        # 验证角度在合理范围内
        assert -45 <= attitude[0] <= 45, f"yaw 超出范围：{attitude[0]}"
        assert -90 <= attitude[1] <= 90, f"pitch 超出范围：{attitude[1]}"


@pytest.mark.gimbal
def test_mounting_direction(connected_sdk):
    """测试安装方向检测"""
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    mount_dir = connected_sdk.getMountingDirection()
    
    print(f"\n安装方向：{mount_dir} (0=正常，1=倒装)")
    assert mount_dir in [0, 1], f"安装方向异常：{mount_dir}"


@pytest.mark.gimbal
def test_recording_state(connected_sdk):
    """测试录像状态检测"""
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    state = connected_sdk.getRecordingState()
    
    print(f"\n录像状态：{state} (0=关闭，1=开启，2=卡空，3=数据丢失)")
    assert state in [0, 1, 2, 3], f"录像状态异常：{state}"