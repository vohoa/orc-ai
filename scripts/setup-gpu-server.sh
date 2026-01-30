#!/bin/bash
# ============================================
# OCR AI - GPU Server Setup Script
# ============================================
# Run this on the GPU server to setup Ollama
# ============================================

set -e

echo "=========================================="
echo "OCR AI - GPU Server Setup"
echo "=========================================="

# Check if nvidia-smi is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ Error: NVIDIA GPU driver not found"
    echo "Please install NVIDIA drivers first"
    exit 1
fi

echo "✓ NVIDIA GPU detected:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo ""
echo "[1/4] Starting Ollama with GPU support..."
docker compose -f docker-compose.gpu-server.yml up -d

echo ""
echo "[2/4] Waiting for Ollama to start..."
sleep 5

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "❌ Error: Ollama is not responding"
    echo "Check logs: docker logs ollama-gpu"
    exit 1
fi
echo "✓ Ollama is running"

echo ""
echo "[3/4] Pulling AI models..."
echo "This may take 10-20 minutes depending on your internet speed."

docker exec -it ollama-gpu ollama pull qwen2.5vl:3b
docker exec -it ollama-gpu ollama pull minicpm-v

echo ""
echo "[4/4] Verifying installation..."
docker exec -it ollama-gpu ollama list

echo ""
echo "=========================================="
echo "✅ GPU Server Setup Complete!"
echo "=========================================="
echo ""
echo "Models installed:"
echo "  - qwen2.5vl:3b (Vision-Language Model)"
echo "  - minicpm-v (OCR Model)"
echo ""
echo "Ollama is running at: http://$(hostname -I | awk '{print $1}'):11434"
echo ""
echo "On your local machine, set:"
echo "  export OLLAMA_HOST=http://$(hostname -I | awk '{print $1}'):11434"
echo ""
