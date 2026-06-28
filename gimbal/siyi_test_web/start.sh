#!/bin/bash
# SIYI 云台测试工具启动脚本

echo "🚀 启动 SIYI 云台测试工具..."
echo ""
echo "后端服务地址：http://localhost:8082"
echo "前端页面：http://localhost:8082 或打开 index.html"
echo ""

cd /home/awu/GimbalVideoFunctions/gimbal/siyi_test_web

# 检查依赖
if ! python3 -c "import aiohttp" 2>/dev/null; then
    echo "⚠️  安装依赖..."
    pip3 install aiohttp
fi

echo "✅ 启动后端服务..."
python3 backend.py