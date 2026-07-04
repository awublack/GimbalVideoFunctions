# SIYI 云台测试套件

## 📁 项目结构

```
gimbal_test_suite/
├── backend/              # 后端测试
│   ├── conftest.py      # Pytest 配置
│   ├── test_basic.py    # 基础连接测试
│   ├── test_gimbal.py   # 云台控制测试
│   ├── test_camera.py   # 相机功能测试
│   └── test_stream.py   # 视频流测试
├── frontend/            # 前端 Web 界面
│   ├── app.py          # Flask 后端
│   ├── templates/      # HTML 模板
│   └── static/         # CSS/JS
├── reports/            # 测试报告
└── README.md          # 使用文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd /home/awu/GimbalVideoFunctions/gimbal_test_suite
pip install pytest pytest-html flask requests opencv-contrib-python
```

### 2. 配置网络

确保你的计算机已配置正确的 IP 地址：
- IP: `192.168.144.12`
- 网关：`192.168.144.25`
- 子网掩码：`255.255.255.0`

### 3. 运行后端测试

```bash
# 运行所有测试
pytest backend/ -v --html=reports/test_report.html

# 只运行基础测试
pytest backend/test_basic.py -v

# 运行特定测试
pytest backend/test_gimbal.py::test_gimbal_rotation -v
```

### 4. 启动前端界面

```bash
cd frontend
python app.py
# 访问 http://localhost:5000
```

## 📋 测试覆盖

### 基础功能
- ✅ 连接/断开
- ✅ 固件版本
- ✅ 硬件 ID
- ✅ 云台信息

### 云台控制
- ✅ 旋转控制 (yaw/pitch/roll)
- ✅ 速度控制
- ✅ 模式切换 (锁定/跟随/FPV)
- ✅ 归中控制

### 相机功能
- ✅ 变焦控制
- ✅ 自动/手动对焦
- ✅ 录像控制
- ✅ 拍照
- ✅ 温度测量

### 高级功能
- ✅ 视频流 RTSP
- ✅ 编码设置
- ✅ 热成像调色板
- ✅ 图像模式

## 📊 测试报告

测试完成后，在 `reports/` 目录查看 HTML 报告：

```bash
# 在浏览器中打开报告
xdg-open reports/test_report.html
```

## ⚠️ 注意事项

1. **确保云台已通电**并通过以太网连接
2. **网络配置必须正确**，否则无法通信
3. **测试时注意安全**，确保云台旋转范围内无障碍物
4. **部分测试需要云台实际响应**，请在安全环境下运行

## 🔧 调试

如遇连接问题：

```bash
# 1. 检查网络连通性
ping 192.168.144.25

# 2. 运行简单测试
pytest backend/test_basic.py::test_connection -v

# 3. 开启调试模式
export SIYI_DEBUG=1
pytest backend/ -v -s
```

## 📚 参考

- [SIYI SDK 源码](../siyi_sdk/)
- [SIYI A8 mini 手册](https://siyi.biz/siyi_file/A8%20mini/A8%20mini%20User%20Manual%20v1.6.pdf)
- [SIYI 产品页面](https://shop.siyi.biz/collections/gimbal-camera-optical-pod)