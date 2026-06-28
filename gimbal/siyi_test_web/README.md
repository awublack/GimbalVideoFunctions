# SIYI 云台测试工具

完整的 SIYI 云台测试前端和后端，覆盖所有 SDK 功能。

## 功能覆盖

### ✅ 连接控制
- 连接/断开云台
- 获取硬件 ID
- 获取固件版本

### ✅ 云台控制
- 云台旋转控制（Yaw/Pitch 速度）
- 云台回中
- 设置绝对角度
- 云台模式切换（锁定/跟随/FPV）
- 云台重置

### ✅ 变焦控制
- 手动变焦（-40 ~ 40）
- 绝对变焦（1.0x ~ 40.0x）

### ✅ 对焦控制
- 自动对焦
- 手动对焦

### ✅ 录像控制
- 开始/停止录像
- 录像状态显示

### ✅ 温度读取
- 读取指定点温度
- 实时温度显示

### ✅ 图像设置
- 图像模式切换（分割/单画面）
- 热成像调色板切换

### ✅ 系统控制
- 软重启云台/相机
- 获取云台详细信息

### ✅ 视频流
- RTSP 视频流播放
- WebSocket 视频流支持

### ✅ 实时监控
- 姿态数据（Yaw/Pitch/Roll）
- 变焦倍率
- 温度
- 录像状态
- 云台模式

## 快速开始

### 1. 启动后端

```bash
cd /home/awu/GimbalVideoFunctions/gimbal/siyi_test_web
python3 backend.py
```

后端会运行在：**http://localhost:8082**

### 2. 访问前端

在浏览器中打开：**http://localhost:8082**

或直接用 file:// 打开 index.html

### 3. 连接云台

1. 确保云台已通电并连接到网络
2. 电脑 IP 设置为 `192.168.144.x` 网段
3. 点击 **▶ 连接** 按钮
4. 连接成功后可开始测试

## 文件结构

```
siyi_test_web/
├── backend.py          # 后端服务器 (aiohttp)
├── index.html          # 前端测试界面
├── README.md           # 本文件
└── requirements.txt    # Python 依赖
```

## 依赖安装

```bash
pip3 install aiohttp
```

SD K 依赖已在 `/home/awu/GimbalVideoFunctions/gimbal/siyi_sdk/` 中

## API 端点

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/connect` | POST | 连接云台 |
| `/api/disconnect` | POST | 断开连接 |
| `/api/gimbal/rotate` | POST | 云台旋转 |
| `/api/gimbal/center` | POST | 云台回中 |
| `/api/gimbal/set_angles` | POST | 设置角度 |
| `/api/gimbal/set_mode` | POST | 设置模式 |
| `/api/gimbal/reset` | POST | 云台重置 |
| `/api/zoom/manual` | POST | 手动变焦 |
| `/api/zoom/absolute` | POST | 绝对变焦 |
| `/api/focus/auto` | POST | 自动对焦 |
| `/api/focus/manual` | POST | 手动对焦 |
| `/api/record` | POST | 录像控制 |
| `/api/temperature` | POST | 读取温度 |
| `/api/restart` | POST | 软重启 |
| `/api/image_mode` | POST | 图像模式 |
| `/api/thermal_palette` | POST | 调色板 |
| `/api/status` | GET | 系统状态 |
| `/api/gimbal/info` | GET | 云台信息 |
| `/api/ws` | GET | WebSocket 视频流 |

## 使用方法

### 摇杆控制
- 拖拽摇杆控制云台旋转
- 松开摇杆自动回中

### 键盘控制
- 方向键或 WASD 控制云台
- Space 回中

### 测试流程
1. 连接云台
2. 查看状态信息（硬件 ID、固件版本）
3. 测试云台旋转、回中、模式切换
4. 测试变焦、对焦
5. 测试录像功能
6. 测试温度读取
7. 测试图像模式
8. 查看实时姿态数据

## 注意事项

1. **网络连接**：确保电脑和云台在同一网段
2. **IP 配置**：云台 IP 默认 `192.168.144.25`
3. **权限**：某些功能需要 SD 卡插入
4. **重启**：软重启会使云台暂时断开

## 故障排除

### 连接失败
- 检查网线连接
- 确认 IP 配置正确
- 检查云台是否通电

### 视频流无法播放
- 确认 RTSP URL 正确
- 尝试 VLC 播放器测试
- 检查防火墙设置

### 功能无响应
- 查看日志输出
- 确认云台已连接
- 重启后端服务

## 扩展开发

基于此测试工具，可以轻松扩展：
- 自动巡航功能
- 目标跟踪
- 路径规划
- 数据记录
- 自定义 UI

## 技术栈

- **后端**: Python 3 + aiohttp + SIYI SDK
- **前端**: HTML5 + CSS3 + JavaScript
- **通信**: REST API + WebSocket
- **视频**: RTSP

## License

MIT License

## 作者

基于 SIYI 官方 SDK 开发的测试工具