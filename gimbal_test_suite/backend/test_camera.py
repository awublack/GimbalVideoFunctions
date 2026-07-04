"""
相机功能测试
测试变焦、对焦、录像、拍照等功能
"""
import pytest
from time import sleep


@pytest.mark.camera
def test_zoom_in(connected_sdk):
    """测试变焦放大"""
    initial_zoom = connected_sdk.getZoomLevel()
    
    connected_sdk.requestZoomIn()
    sleep(0.5)
    connected_sdk.requestZoomHold()
    sleep(0.5)
    
    connected_sdk.requestCurrentZoomLevel()
    sleep(0.5)
    new_zoom = connected_sdk.getZoomLevel()
    
    print(f"\n初始变焦：{initial_zoom} -> 放大后：{new_zoom}")
    assert new_zoom >= initial_zoom, "变焦放大失败"


@pytest.mark.camera
def test_zoom_out(connected_sdk):
    """测试变焦缩小"""
    initial_zoom = connected_sdk.getZoomLevel()
    
    connected_sdk.requestZoomOut()
    sleep(0.5)
    connected_sdk.requestZoomHold()
    sleep(0.5)
    
    connected_sdk.requestCurrentZoomLevel()
    sleep(0.5)
    new_zoom = connected_sdk.getZoomLevel()
    
    print(f"\n初始变焦：{initial_zoom} -> 缩小后：{new_zoom}")
    assert new_zoom <= initial_zoom, "变焦缩小失败"


@pytest.mark.camera
def test_absolute_zoom(connected_sdk):
    """测试绝对变焦"""
    target_zoom = 5.0
    
    connected_sdk.requestAbsoluteZoom(target_zoom)
    sleep(1)
    
    connected_sdk.requestCurrentZoomLevel()
    sleep(0.5)
    current_zoom = connected_sdk.getZoomLevel()
    
    print(f"\n目标变焦：{target_zoom}x -> 实际：{current_zoom}x")
    # 允许一定误差
    assert abs(current_zoom - target_zoom) < 1.0, f"绝对变焦偏差过大：{current_zoom}"


@pytest.mark.camera
def test_auto_focus(connected_sdk):
    """测试自动对焦"""
    result = connected_sdk.requestAutoFocus()
    sleep(1)
    
    print(f"\n自动对焦结果：{result}")
    # 注意：实际需要对焦成功验证


@pytest.mark.camera
def test_manual_focus(connected_sdk):
    """测试手动对焦"""
    # 长焦
    connected_sdk.requestLongFocus()
    sleep(0.5)
    
    # 近焦
    connected_sdk.requestCloseFocus()
    sleep(0.5)
    
    # 保持
    connected_sdk.requestFocusHold()
    sleep(0.5)
    
    print("\n手动对焦测试完成")


@pytest.mark.camera
def test_recording(connected_sdk):
    """测试录像功能"""
    # 获取当前状态
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    initial_state = connected_sdk.getRecordingState()
    
    print(f"\n初始录像状态：{initial_state}")
    
    # 开始录像
    connected_sdk.requestRecording()
    sleep(1)
    
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    state_after_start = connected_sdk.getRecordingState()
    print(f"开始录像后状态：{state_after_start}")
    
    # 停止录像
    connected_sdk.requestRecording()
    sleep(1)
    
    connected_sdk.requestGimbalInfo()
    sleep(0.5)
    state_after_stop = connected_sdk.getRecordingState()
    print(f"停止录像后状态：{state_after_stop}")


@pytest.mark.camera
def test_photo(connected_sdk):
    """测试拍照功能"""
    result = connected_sdk.requestPhoto()
    sleep(1)
    
    print(f"\n拍照结果：{result}")
    # 注意：需要检查功能反馈消息


@pytest.mark.camera
def test_temperature(connected_sdk):
    """测试温度测量（如有热成像）"""
    # 测量中心点温度
    x, y = 320, 240  # 假设 640x480 分辨率中心
    connected_sdk.requestTemperatureAtPoint(x, y, 1)
    sleep(0.5)
    
    temp = connected_sdk.getTemperatureAtPoint()
    print(f"\n中心点温度 ({x}, {y}): {temp}°C")
    
    # 验证温度范围（合理范围 -20°C 到 150°C）
    if temp is not None:
        assert -20 <= temp <= 150, f"温度异常：{temp}°C"


@pytest.mark.camera
def test_gimbal_camera_restart(connected_sdk):
    """测试云台相机软重启"""
    # 注意：此测试会重启设备，谨慎使用
    pytest.skip("软重启测试已跳过（需要手动确认）")
    
    # 如果启用：
    # result = connected_sdk.requestGimbalCameraSoftRestart(camera_reboot=1, gimbal_reboot=0)
    # sleep(30)  # 等待重启
    # print(f"重启结果：{result}")


@pytest.mark.camera
@pytest.mark.slow
def test_zoom_full_range(connected_sdk):
    """测试全变焦范围"""
    print("\n全变焦范围测试：")
    
    # 变到最小
    for _ in range(20):
        connected_sdk.requestZoomOut()
        sleep(0.3)
    connected_sdk.requestZoomHold()
    sleep(0.5)
    
    min_zoom = connected_sdk.getZoomLevel()
    print(f"  最小变焦：{min_zoom}x")
    
    # 逐步变到最大
    for i in range(30):
        connected_sdk.requestZoomIn()
        sleep(0.3)
        if i % 5 == 0:
            connected_sdk.requestZoomHold()
            sleep(0.3)
            zoom = connected_sdk.getZoomLevel()
            print(f"  变焦级别 {i}: {zoom}x")
    
    connected_sdk.requestZoomHold()
    sleep(0.5)
    max_zoom = connected_sdk.getZoomLevel()
    print(f"  最大变焦：{max_zoom}x")
    
    assert max_zoom > min_zoom, "变焦范围异常"


@pytest.mark.camera
def test_codec_specs(connected_sdk):
    """测试编解码器规格获取"""
    # 获取主流规格
    connected_sdk.requestGimbalCameraCodecSpecs(stream_type=1)
    sleep(0.5)
    
    print("\n主流编解码器规格：")
    print(f"  视频编码：{connected_sdk._request_gimbal_camera_codec_specs_ack_msg.video_enc_type}")
    print(f"  分辨率：{connected_sdk._request_gimbal_camera_codec_specs_ack_msg.resolution_l}x"
          f"{connected_sdk._request_gimbal_camera_codec_specs_ack_msg.resolution_h}")


@pytest.mark.camera
def test_image_mode(connected_sdk):
    """测试图像模式"""
    connected_sdk.requestGimbalCameraImageMode()
    sleep(0.5)
    
    print("\n图像模式获取完成")
    # 注意：需要解析返回的图像模式数据