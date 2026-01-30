# Sample Files & Testing Guide

## 📁 Cấu Trúc Thư Mục

```
samples/
├── input/
│   └── test_invoice.pdf     # PDF mẫu để test
├── expected/
│   └── test_invoice.json    # Expected output (optional)
└── README.md
```

---

## 🧪 Hướng Dẫn Test API

### Yêu Cầu Trước Khi Test

```bash
# 1. Đảm bảo Docker đang chạy
docker compose ps

# 2. Kiểm tra health
curl http://localhost:8000/api/v1/health

# 3. Kiểm tra models đã cài
curl http://localhost:8000/api/v1/models/status
```

---

## 📋 Test Cases

### Test 1: Model 1 - Qwen2.5-VL Only

Xử lý PDF trực tiếp bằng vision model.

```bash
curl -X POST "http://localhost:8000/api/v1/process/model1" \
  -F "file=@samples/input/test_invoice.pdf"
```

**Expected Response:**
```json
{
  "status": "success",
  "data": {
    "pages": [...],
    "total_pages": 1
  },
  "metadata": {
    "model_used": "qwen2.5vl:3b",
    "processing_time_seconds": 15.5,
    "pages_processed": 1,
    "pdf_dpi": 150
  }
}
```

---

### Test 2: Model 2 - MiniCPM-V + Qwen

Xử lý 2 bước: OCR → Markdown → JSON.

```bash
curl -X POST "http://localhost:8000/api/v1/process/model2" \
  -F "file=@samples/input/test_invoice.pdf"
```

**Expected Response:**
```json
{
  "status": "success",
  "data": {
    "pages": [
      {
        "page_number": 1,
        "step1_ocr": "# INVOICE #12345\n...",
        "step2_json": {...}
      }
    ],
    "total_pages": 1,
    "timing": {
      "step1_ocr_seconds": 8.2,
      "step2_conversion_seconds": 5.3
    }
  },
  "metadata": {
    "model_used": "minicpm-v + qwen2.5vl:3b",
    "processing_time_seconds": 13.5,
    "pages_processed": 1,
    "pdf_dpi": 150
  }
}
```

---

### Test 3: So Sánh Cả 2 Models

Chạy cả 2 models và so sánh kết quả.

```bash
# Không lưu report
curl -X POST "http://localhost:8000/api/v1/compare" \
  -F "file=@samples/input/test_invoice.pdf"

# Lưu report vào thư mục reports/
curl -X POST "http://localhost:8000/api/v1/compare?save=true" \
  -F "file=@samples/input/test_invoice.pdf"
```

**Expected Response:**
```json
{
  "model1_result": {...},
  "model2_result": {...},
  "comparison_report": {
    "summary": {
      "model1_success": true,
      "model2_success": true
    },
    "timing": {
      "model1_seconds": 15.5,
      "model2_seconds": 13.5,
      "faster_model": "model2"
    },
    "recommendation": "Both models perform similarly"
  },
  "saved_files": {
    "json_report": "/app/reports/test_invoice.json",
    "markdown_report": "/app/reports/test_invoice.md"
  }
}
```

---

## ⏱️ Thời Gian Xử Lý Ước Tính

| Environment | Model 1 | Model 2 | Compare |
|-------------|---------|---------|---------|
| **GPU (T4/RTX 3060)** | 5-15s | 10-20s | 15-35s |
| **CPU (32GB RAM)** | >5 min | >8 min | >13 min |

---

## 🔍 Kiểm Tra Reports

Sau khi chạy với `?save=true`:

```bash
# Xem reports đã tạo
ls -la reports/

# Xem nội dung JSON report
cat reports/test_invoice.json | python3 -m json.tool

# Xem Markdown report
cat reports/test_invoice.md
```

---

## 🐛 Troubleshooting

### Lỗi: "Model not found"
```bash
# Pull models thủ công
docker exec -it ollama ollama pull qwen2.5vl:3b
docker exec -it ollama ollama pull minicpm-v
```

### Lỗi: Timeout
- CPU mode rất chậm, cần đợi 5-10 phút
- Hoặc chuyển sang GPU/Colab

### Lỗi: "Only PDF files are supported"
- Đảm bảo file là PDF thật
- Kiểm tra đường dẫn file đúng

---

## 📝 Tạo PDF Test Mới

```bash
python3 -c "
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

c = canvas.Canvas('samples/input/my_test.pdf', pagesize=A4)
c.setFont('Helvetica-Bold', 16)
c.drawString(200, 800, 'MY TEST DOCUMENT')
c.setFont('Helvetica', 12)
c.drawString(50, 750, 'Name: John Doe')
c.drawString(50, 730, 'Date: 2026-01-29')
c.drawString(50, 710, 'Amount: \$1,234.56')
c.save()
print('Created: samples/input/my_test.pdf')
"
```

Sau đó test:
```bash
curl -X POST "http://localhost:8000/api/v1/process/model1" \
  -F "file=@samples/input/my_test.pdf"
```
