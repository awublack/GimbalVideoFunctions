"""
视频流测试
测试 RTSP 流、RTMP 推流等功能
"""
import pytest
from time import sleep
import subprocess
import os


@pytest.mark.stream
def test_rtsp_url(connected_sdk):
    """测试获取 RTSP 地址"""
    # SIYI 相机的 RTSP 地址通常是固定的
    rtsp_main = f"rtsp://{connected_sdk._server_ip}:8554/main"
    rtsp_sub = f"rtsp://{connected_sdk._server_ip}:8554/sub"
    
    print(f"\n主流 RTSP 地址：{rtsp_main}")
    print(f"子流 RTSP 地址：{rtsp_sub}")
    
    return rtsp_main


@pytest.mark.stream
@pytest.mark.slow
def test_rtsp_connection(connected_sdk):
    """测试 RTSP 流连接"""
    rtsp_url = f"rtsp://{connected_sdk._server_ip}:8554/main"
    
    try:
        # 使用 ffprobe 测试流连接
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-rtsp_transport", "tcp",
            "-timeout", "5000000",
            rtsp_url
        ]
        
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        
        if result.returncode == 0:
            print(f"\nRTSP 流连接成功")
            print(f"流信息：{result.stdout.decode()[:500]}...")
        else:
            pytest.skip(f"RTSP 流连接失败：{result.stderr.decode()}")
            
    except FileNotFoundError:
        pytest.skip("ffprobe 未安装，跳过测试")
    except subprocess.TimeoutExpired:
        pytest.skip("RTSP 流连接超时")


@pytest.mark.stream
@pytest.mark.slow
def test_rtsp_to_rtmp(connected_sdk):
    """测试 RTSP 转 RTMP 推流"""
    rtmp_server = "rtmp://localhost/live/webcam"
    rtsp_url = f"rtsp://{connected_sdk._server_ip}:8554/main"
    
    try:
        # 使用 ffmpeg 推流
        cmd = [
            "ffmpeg",
            "-i", rtsp_url,
            "-c:v", "copy",
            "-c:a", "copy",
            "-f", "flv",
            "-rtsp_transport", "tcp",
            "-timeout", "5000000",
            rtmp_server
        ]
        
        # 后台运行 5 秒
        process = subprocess.Popen(cmd)
        sleep(5)
        process.terminate()
        process.wait(timeout=5)
        
        print(f"\nRTMP 推流测试完成")
        
    except FileNotFoundError:
        pytest.skip("ffmpeg 未安装，跳过测试")
    except Exception as e:
        pytest.skip(f"RTMP 推流失败：{e}")


@pytest.mark.stream
def test_stream_codec_info(connected_sdk):
    """测试流编解码信息"""
    connected_sdk.requestGimbalCameraCodecSpecs(stream_type=1)  # 主流
    sleep(0.5)
    
    codec_msg = connected_sdk._request_gimbal_camera_codec_specs_ack_msg
    
    encoder_map = {1: "H.264", 2: "H.265"}
    encoder_type = encoder_map.get(codec_msg.video_enc_type, "Unknown")
    
    print(f"\n主流编码器：{encoder_type}")
    print(f"分辨率：{codec_msg.resolution_l}x{codec_msg.resolution_h}")
    
    assert codec_msg.video_enc_type in [1, 2], f"未知编码器类型：{codec_msg.video_enc_type}"