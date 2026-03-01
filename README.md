# OCR AI - PDF to JSON Extraction with AI Models

Extract structured JSON from PDF documents using AI vision models running via Ollama.

## 🎯 Features

- **Hybrid Mode**: Text extraction + LLM (recommended)
- **VLM Mode**: Vision Language Models for scanned PDFs
- **OCR to Markdown**: Convert PDF pages to Markdown format
- Support both local and remote Ollama (GPU server)

---

## 🤖 Required Models

| Model | Size | Purpose | Command |
|-------|------|---------|---------|
| `qwen3-vl:latest` | ~5GB | Vision Language Model (VLM) | `ollama pull qwen3-vl:latest` |
| `qwen2.5:3b` | ~2GB | Text LLM for structuring | `ollama pull qwen2.5:3b` |
| `deepseek-ocr:3b` | ~2GB | OCR to Markdown | `ollama pull deepseek-ocr:3b` |

### Pull All Models

```bash
# On your Ollama server (GPU recommended)
ollama pull qwen3-vl:latest
ollama pull qwen2.5:3b
ollama pull deepseek-ocr:3b

# Verify models
ollama list
```

### Using Docker (GPU Server)

```bash
# Pull models via Docker
docker exec -it ollama-gpu ollama pull qwen3-vl:latest
docker exec -it ollama-gpu ollama pull qwen2.5:3b
docker exec -it ollama-gpu ollama pull deepseek-ocr:3b

# Verify
docker exec -it ollama-gpu ollama list
```

---

## 🚀 Quick Start

### Option A: Remote GPU Server (Recommended)

#### Step 1: Setup GPU Server

```bash
# Copy docker-compose.gpu-server.yml to server
scp docker-compose.gpu-server.yml user@192.168.1.100:~/ollama/

# SSH to server and run
ssh user@192.168.1.100
cd ~/ollama
docker compose -f docker-compose.gpu-server.yml up -d

# Pull models (on GPU server)
docker exec -it ollama-gpu ollama pull qwen3-vl:latest
docker exec -it ollama-gpu ollama pull qwen2.5:3b
docker exec -it ollama-gpu ollama pull deepseek-ocr:3b

# Verify
docker exec -it ollama-gpu ollama list
```

#### Step 2: Setup Local App Service

```bash
# Create .env file with GPU server IP
echo "OLLAMA_HOST=http://192.168.1.100:11434" > .env

# Start app service
docker compose up -d

# Test
curl http://localhost:8000/api/v1/health
```

---

### Option B: Local Ollama (CPU Mode - Slow)

> ⚠️ **Warning**: Vision models are very slow on CPU (>5 min/page)

```bash
# Uncomment ollama service in docker-compose.yml
# Then:
docker compose up -d

# Install models
ollama pull qwen3-vl:latest
ollama pull qwen2.5:3b
ollama pull deepseek-ocr:3b

# Test
curl http://localhost:8000/api/v1/health
```

---

## 📡 API Endpoints

### Health & Status

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/models/status` | GET | Check model availability |

### PDF Processing

| Endpoint | Method | Model | Description |
|----------|--------|-------|-------------|
| `/api/v1/process/hybrid` | POST | `qwen2.5:3b` / `qwen3-vl` | **Recommended** - Text extraction with LLM fallback to VLM |
| `/api/v1/process/model1` | POST | `qwen3-vl` | Direct VLM extraction to JSON |
| `/api/v1/process/model2` | POST | `deepseek-ocr` + `qwen3-vl` | Two-step OCR → JSON |

### OCR to Markdown

| Endpoint | Method | Model | Description |
|----------|--------|-------|-------------|
| `/api/v1/process/ocr-markdown` | POST | `deepseek-ocr:3b` | Convert PDF to Markdown (fast, lightweight) |
| `/api/v1/process/qwen-markdown` | POST | `qwen3-vl:latest` | Convert PDF to Markdown (more accurate) |

### Other

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/normalize` | POST | Normalize raw extraction result |
| `/api/v1/compare` | POST | Compare Model 1 vs Model 2 |

---

## 📝 Example Usage

### Hybrid Processing (Recommended)

```bash
# Extract structured JSON from PDF
curl -X POST "http://localhost:8000/api/v1/process/hybrid" \
  -F "file=@document.pdf"
```

**Response:**
```json
{
  "success": true,
  "data": {
    "supplier": "株式会社AAA名古屋支店",
    "items": [
      {
        "location": "DEF2号地",
        "product_name": "ハイオク",
        "period_from": "2025-05-01",
        "period_to": "2025-05-02",
        "unit_price": 145.1
      }
    ]
  },
  "extraction_method": "text_llm"
}
```

### OCR to Markdown

```bash
# Using DeepSeek-OCR (fast)
curl -X POST "http://localhost:8000/api/v1/process/ocr-markdown" \
  -F "file=@document.pdf"

# Using Qwen3-VL (more accurate)
curl -X POST "http://localhost:8000/api/v1/process/qwen-markdown" \
  -F "file=@document.pdf"
```

**Response:**
```json
{
  "success": true,
  "total_pages": 2,
  "pages": [
    {
      "page": 1,
      "markdown": "# Document Title\n\n| Column1 | Column2 |..."
    }
  ],
  "saved_file": "/app/reports/document_ocr_20260204_120000.md"
}
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |

### Model Configuration (app/config.py)

| Setting | Default | Description |
|---------|---------|-------------|
| `model_qwen` | `qwen3-vl:latest` | Vision Language Model |
| `model_text` | `qwen2.5:3b` | Text-only LLM |
| `model_deepseek_ocr` | `deepseek-ocr:3b` | OCR Model |
| `pdf_dpi` | `150` | PDF to image resolution |
| `request_timeout` | `600` | API timeout (seconds) |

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
│   │   ├── hybrid_service.py # Hybrid extraction
│   │   ├── model1_service.py
│   │   ├── model2_service.py
│   │   └── ...
│   └── utils/
│       ├── pdf_handler.py
│       └── json_converter.py
├── samples/
├── reports/
├── docker-compose.yml
├── docker-compose.gpu-server.yml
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
docker exec -it ollama-gpu ollama pull qwen3-vl:latest
docker exec -it ollama-gpu ollama pull qwen2.5:3b
docker exec -it ollama-gpu ollama pull deepseek-ocr:3b

# List installed models
docker exec -it ollama-gpu ollama list
```

### Connection refused
```bash
# Check if GPU server is accessible
curl http://192.168.1.100:11434/api/tags

# Check firewall
sudo ufw allow 11434
```

### SSL Error with ngrok
If using ngrok tunnel and getting SSL errors, the app automatically handles SSL certificate issues.

### Slow processing
- GPU mode: 5-15 seconds/page ✅
- CPU mode: >5 minutes/page ❌ (not recommended)

---

## 📊 Hardware Requirements

| Mode | GPU VRAM | Processing Time |
|------|----------|-----------------|
| GPU (RTX 3060+) | 8-12 GB | 5-15 sec/page |
| CPU | N/A | >5 min/page ❌ |

---

## 📊 Model Comparison

| Model | Speed | Accuracy | VRAM | Best For |
|-------|-------|----------|------|----------|
| `qwen3-vl:latest` | Medium | High | ~6GB | Complex documents, tables |
| `qwen2.5:3b` | Fast | Good | ~2GB | Text structuring |
| `deepseek-ocr:3b` | Fast | Good | ~2GB | OCR to Markdown |

---

## 🔄 Hot Reload (Development)

The Docker container supports hot-reload. When you modify code in `app/`, the server automatically restarts:

```bash
# Start with hot-reload enabled
docker compose up -d

# Edit code in app/ folder
# Server will auto-reload
```
