#!/bin/bash
# OCR AI - Model Setup Script
# Optimized for CPU-only 32GB RAM environment

set -e

echo "=========================================="
echo "OCR AI - Model Installation"
echo "Environment: CPU-only, 32GB RAM"
echo "=========================================="

# Check if ollama container is running
if ! docker ps | grep -q ollama; then
    echo "Error: Ollama container is not running."
    echo "Please run 'docker compose up -d' first."
    exit 1
fi

echo ""
echo "[1/3] Pulling Qwen2.5-VL 3B model..."
echo "This may take 10-20 minutes depending on your internet speed."
docker exec -it ollama ollama pull qwen2.5vl:3b

echo ""
echo "[2/3] Pulling Minicpm-V model (alternative OCR)..."
docker exec -it ollama ollama pull minicpm-v

echo ""
echo "[3/3] Verifying installed models..."
docker exec -it ollama ollama list

echo ""
echo "=========================================="
echo "Model installation complete!"
echo "=========================================="
echo ""
echo "Models installed:"
echo "  - qwen2.5vl:3b (Vision-Language Model)"
echo "  - minicpm-v (OCR Model)"
echo ""
echo "You can now start the app service with:"
echo "  docker compose up -d app-service"
