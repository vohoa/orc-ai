# OCR AI — Hướng dẫn Chạy (Run Guide)

## 1. Yêu cầu

| Thành phần | Yêu cầu |
|-----------|---------|
| Python | 3.10+ |
| Ollama | Server có model `qwen2.5vl:7b` |
| PyMuPDF | `pip install pymupdf` (PDF render) |
| httpx | `pip install httpx` (API client) |

### Cấu hình Ollama

```bash
# File .env
OLLAMA_HOST=https://your-ngrok-url.ngrok-free.dev
# hoặc
OLLAMA_HOST=http://localhost:11434
```

---

## 2. Dual Pipeline — Hai hệ thống song song

| Pipeline | Prefix | Mô tả | Folder |
|----------|--------|-------|--------|
| **Hybrid** (PyMuPDF + VLM) | `/api/v1/` | Cross-check chính xác cao | `app/services/patterns/` |
| **VLM-Only** | `/api/v1/vlm/` | Thuần VLM, đơn giản | `app/services/vlm_patterns/` |

---

## 3. VLM-Only Pipeline

### 3.1 CLI — Test Script

```bash
# Pattern mặc định (generic — tables output)
python scripts/test_vlm.py samples/input/test6.pdf

# Pattern1 (items output — location/product/period/price)
python scripts/test_vlm.py samples/input/test1.pdf --pattern pattern1

# Chỉ định model
python scripts/test_vlm.py samples/input/test6.pdf --model qwen2.5vl:7b
```

Kết quả sẽ lưu tại `reports/vlm_<pattern>_<filename>.json`

### 3.2 API — FastAPI Server

```bash
# Khởi động server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Hoặc qua Docker
docker compose up -d
```

#### Endpoints VLM-Only

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/api/v1/vlm/patterns` | GET | Danh sách VLM patterns |
| `/api/v1/vlm/process` | POST | Xử lý với pattern mặc định |
| `/api/v1/vlm/process/{pattern}` | POST | Xử lý với pattern cụ thể |

#### Ví dụ gọi API

```bash
# Liệt kê patterns
curl http://localhost:8000/api/v1/vlm/patterns

# Xử lý PDF — generic (tables output)
curl -X POST http://localhost:8000/api/v1/vlm/process/generic \
  -F "file=@document.pdf"

# Xử lý PDF — pattern1 (items output)
curl -X POST http://localhost:8000/api/v1/vlm/process/pattern1 \
  -F "file=@document.pdf"

# Chỉ định model
curl -X POST "http://localhost:8000/api/v1/vlm/process/pattern1?model=qwen2.5vl:7b" \
  -F "file=@document.pdf"

# Không lưu file
curl -X POST "http://localhost:8000/api/v1/vlm/process/generic?save=false" \
  -F "file=@document.pdf"
```

### 3.3 VLM Patterns

| Pattern | Output Format | File |
|---------|--------------|------|
| `generic` | `tables[{headers, rows}]` | `vlm_patterns/generic.py` |
| `pattern1` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern1.py` |
| `pattern2` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern2.py` |
| `pattern3` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern3.py` |
| `pattern4` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern4.py` |
| `pattern5` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern5.py` |
| `pattern6` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern6.py` |
| `pattern7` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern7.py` |
| `pattern8` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern8.py` |
| `pattern9` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern9.py` |
| `pattern10` | `items[{location, product_name, period_from, period_to, unit_price}]` | `vlm_patterns/pattern10.py` |

#### Generic Output (tables)
```json
{
  "supplier": "久保田産業株式会社",
  "document_date": "2025-04-16",
  "tables": [
    {
      "table_name": "単価見積",
      "headers": ["出荷基地", "油種", "1〜2", "3〜4"],
      "rows": [
        ["富山(油)", "灯油", "96.1", "96.1"]
      ]
    }
  ]
}
```

#### Pattern1 Output (items)
```json
{
  "supplier": "株式会社AAA",
  "document_date": "2025-05-01",
  "items": [
    {
      "location": "9号地",
      "product_name": "ハイオク",
      "period_from": "2025-05-01",
      "period_to": "2025-05-02",
      "unit_price": 145.3
    }
  ]
}
```

---

## 4. Hybrid Pipeline (PyMuPDF + VLM)

### 4.1 CLI — Test Scripts

```bash
# Pattern 3
python scripts/test_pattern3.py samples/input/test3.pdf

# Pattern 4
python scripts/test_pattern4.py samples/input/test4.pdf

# Pattern 5
python scripts/test_pattern5.py samples/input/test5.pdf

# Pattern 6
python scripts/test_pattern6.py samples/input/test6.pdf
```

### 4.2 API

```bash
# Liệt kê patterns
curl http://localhost:8000/api/v1/patterns

# Xử lý PDF
curl -X POST http://localhost:8000/api/v1/process/pattern6 \
  -F "file=@document.pdf"
```

---

## 5. Cấu trúc dự án

```
OCR_AI/
├── app/
│   ├── main.py                      # FastAPI entry point
│   ├── config.py                    # Settings (.env)
│   ├── api/
│   │   ├── routes.py                # Hybrid router (/api/v1/)
│   │   ├── vlm_routes.py            # VLM-only router (/api/v1/vlm/)
│   │   └── schemas.py
│   └── services/
│       ├── ollama_client.py          # Ollama API client (shared)
│       ├── patterns/                 # Hybrid patterns (PyMuPDF + VLM)
│       │   ├── base.py
│       │   ├── pattern1.py ~ pattern6.py
│       │   └── __init__.py
│       ├── vlm_patterns/             # VLM-only patterns
│       │   ├── base.py
│       │   ├── generic.py
│       │   ├── pattern1.py
│       │   └── __init__.py
│       └── vlm_service.py            # VLM-only service
├── scripts/
│   ├── test_vlm.py                   # Test VLM-only pipeline
│   ├── test_pattern3.py ~ test_pattern6.py
│   └── ...
├── samples/input/                    # Test PDF files
├── reports/                          # Output JSON files
├── docs/
│   ├── technical_approaches.md       # Tài liệu kỹ thuật
│   └── run_guide.md                  # Hướng dẫn chạy (this file)
└── .env                              # OLLAMA_HOST config
```

---

## 6. Troubleshooting

### Ollama không kết nối được
```bash
# Kiểm tra health
curl https://your-ngrok-url.ngrok-free.dev/api/tags \
  -H "ngrok-skip-browser-warning: true"

# Nếu dùng local
curl http://localhost:11434/api/tags
```

### VLM response trống hoặc JSON sai
- Tăng `num_predict` trong options (mặc định: 8192)
- Kiểm tra log: output có dòng `Raw response:` để debug
- Pipeline tự động recover JSON bị truncate

### Module not found
```bash
# Chạy từ project root
cd /path/to/OCR_AI
python scripts/test_vlm.py samples/input/test6.pdf
```
