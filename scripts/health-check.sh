#!/bin/bash
# OCR AI - Health Check Script

echo "=========================================="
echo "OCR AI - System Health Check"
echo "=========================================="

# Check Docker containers
echo ""
echo "[1/4] Checking Docker containers..."
docker compose ps

# Check Ollama service
echo ""
echo "[2/4] Checking Ollama API..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "✓ Ollama API is responding"
else
    echo "✗ Ollama API is not responding"
fi

# Check installed models
echo ""
echo "[3/4] Installed models:"
curl -s http://localhost:11434/api/tags | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    models = data.get('models', [])
    if models:
        for m in models:
            print(f\"  - {m.get('name', 'unknown')} ({m.get('size', 0) / 1e9:.1f} GB)\")
    else:
        print('  No models installed')
except:
    print('  Could not parse response')
"

# Check App Service
echo ""
echo "[4/4] Checking App Service..."
if curl -s http://localhost:8000/api/v1/health > /dev/null 2>&1; then
    echo "✓ App Service is responding"
    curl -s http://localhost:8000/api/v1/health | python3 -m json.tool 2>/dev/null || echo ""
else
    echo "✗ App Service is not responding (may not be started yet)"
fi

echo ""
echo "=========================================="
echo "Health check complete!"
echo "=========================================="
