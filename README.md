# OCR AI - PDF to JSON Extraction with AI Models

Extract structured JSON from PDF documents using AI vision models running via Ollama.

## 🎯 Features

- **Model 1**: Qwen2.5-VL-3B - Direct PDF → JSON extraction
- **Model 2**: MiniCPM-V + Qwen2.5-VL - Two-step OCR → Markdown → JSON
- Compare both models on the same input
- Support both local and remote Ollama (GPU server)

---

## 🚀 Quick Start

### Option A: Remote GPU Server (Recommended)

#### Step 1: Setup GPU Server

```bash
# Copy docker-compose.gpu-server.yml lên server
scp docker-compose.gpu-server.yml user@192.168.1.100:~/ollama/

# SSH vào server và chạy
ssh user@192.168.1.100
cd ~/ollama
docker compose -f docker-compose.gpu-server.yml up -d

# Pull models (trên GPU server)
docker exec -it ollama-gpu ollama pull qwen2.5vl:3b
docker exec -it ollama-gpu ollama pull minicpm-v

# Verify
docker exec -it ollama-gpu ollama list
```

#### Step 2: Setup Local App Service

```bash
# Tạo file .env với IP của GPU server
echo "OLLAMA_HOST=http://192.168.1.100:11434" > .env

# Start app service
docker compose up -d app-service

# Test
curl http://localhost:8000/api/v1/health
```

---

### Option B: Local Ollama (CPU Mode - Chậm)

> ⚠️ **Cảnh báo**: Vision models rất chậm trên CPU (>5 phút/page)

```bash
# Uncomment ollama service trong docker-compose.yml
# Sau đó:
docker compose up -d

# Install models
./scripts/setup-models.sh

# Test
curl http://localhost:8000/api/v1/health
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/models/status` | GET | Check model availability |
| `/api/v1/process/model1` | POST | Process PDF with Qwen2.5-VL |
| `/api/v1/process/model2` | POST | Process PDF with MiniCPM-V + Qwen |
| `/api/v1/compare?save=true` | POST | Compare both models & save report |

### Example Usage

```bash
# Process PDF with Model 1
curl -X POST http://localhost:8000/api/v1/process/model1 \
  -F "file=@samples/input/sample.pdf"

# Compare both models and save report
curl -X POST "http://localhost:8000/api/v1/compare?save=true" \
  -F "file=@samples/input/sample.pdf"
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |

### Files

| File | Description |
|------|-------------|
| `docker-compose.yml` | Local app service |
| `docker-compose.gpu-server.yml` | GPU server (Ollama + GPU) |
| `.env` | Environment variables |

---

## 📁 Project Structure

```
OCR_AI/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Configuration
│   ├── api/
│   │   ├── routes.py        # API endpoints
│   │   └── schemas.py       # Request/Response models
│   ├── services/
│   │   ├── ollama_client.py # Ollama API wrapper
│   │   ├── model1_service.py
│   │   ├── model2_service.py
│   │   ├── comparison_service.py
│   │   └── report_service.py
│   └── utils/
│       ├── pdf_handler.py
│       └── json_converter.py
├── scripts/
│   ├── setup-models.sh
│   └── health-check.sh
├── samples/
├── reports/
├── docker-compose.yml
├── docker-compose.gpu-server.yml  # ← GPU server config
├── Dockerfile
└── README.md
```

---

## 🔧 Troubleshooting

### Models not loading
```bash
# Check Ollama logs
docker logs ollama-gpu

# Manually pull models
docker exec -it ollama-gpu ollama pull qwen2.5vl:3b
docker exec -it ollama-gpu ollama pull minicpm-v
```

### Connection refused
```bash
# Check if GPU server is accessible
curl http://192.168.1.100:11434/api/tags

# Check firewall
sudo ufw allow 11434
```

### Slow processing
- GPU mode: 5-15 giây/page ✅
- CPU mode: >5 phút/page ❌ (không khuyến khích)

---

## 📊 Hardware Requirements

| Mode | GPU VRAM | Processing Time |
|------|----------|-----------------|
| GPU (RTX 3060+) | 8-12 GB | 5-15 sec/page |
| CPU | N/A | >5 min/page ❌ |

---

## 📊 Model Comparison

| Aspect | Model 1 (Qwen only) | Model 2 (OCR + Qwen) |
|--------|---------------------|----------------------|
| Speed | Faster (single model) | Slower (two models) |
| Accuracy | Good for clear docs | Better for complex layouts |
| VRAM | ~6-8 GB | ~12-16 GB (sequential) |
