#!/bin/bash
# dsv4-nc4-4shm 四层叠加版一键（宿主机重启后 /dev/shm 清空，重拷 161G 再起容器）
# 用法: bash engram-shm-serve.sh
set -e
SRC=/D/home/wannago/work/models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S
mkdir -p /dev/shm/engram
for k in 00005 00006; do
  F=$(ls "$SRC"/*-$k-of-00006.gguf)
  B=$(basename "$F")
  if [ ! -f "/dev/shm/engram/$B" ]; then
    echo "copying $B -> /dev/shm/engram/ ..."
    cp "$F" /dev/shm/engram/
  fi
done
for c in dsv4-nc4-4shm dsv4-nc4-4xh dsv4-nc4-4 dsv4-nc4-4nop2p dsv4-nc4-3; do docker stop "$c" --timeout 20 2>/dev/null || true; done
docker rm -f dsv4-nc4-4shm 2>/dev/null || true
docker run -d --name dsv4-nc4-4shm --restart unless-stopped \
  --device nvidia.com/gpu=0 --device nvidia.com/gpu=1 --device nvidia.com/gpu=2 --device nvidia.com/gpu=3 \
  --ipc=host --ulimit memlock=-1 \
  -v /D/home/wannago/work/models/DeepSeek-V4.1-Flash-1017-GGUF:/app/models/dsv4:ro \
  -v /dev/shm/engram/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00005-of-00006.gguf:/app/models/dsv4/Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00005-of-00006.gguf:ro \
  -v /dev/shm/engram/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00006-of-00006.gguf:/app/models/dsv4/Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00006-of-00006.gguf:ro \
  -v qengine-cache:/root/.cache/qengine \
  -p 12345:8080 -p 127.0.0.1:9393:9393 \
  -e QE_MODEL=/app/models/dsv4/Maya-S -e QE_DEVICES=0,1,2,3 \
  -e DSV4_NC=4 -e DSV4_XHYBRID=1 -e DSV4_HOSTOFF=1 \
  -e QE_EXTRA_ARGS="--max-ctx 1M" \
  qengine-vision:2.3.0-dsv4nc4
echo "dsv4-nc4-4shm 已启动；就绪约 80s；health: curl http://127.0.0.1:12345/health"
