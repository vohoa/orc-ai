# OCR AI — Tài liệu Tổng hợp các Phương án Trích xuất Dữ liệu

> Tài liệu này ghi lại toàn bộ các phương án (approach) đã được áp dụng từ đầu dự án đến hiện tại, bao gồm mô hình AI, thư viện, và cách kết hợp chúng.

## Tổng quan Kiến trúc

```mermaid
graph TD
    PDF["📄 PDF Input"] --> A1["Phương án 1: Docling + Text LLM"]
    PDF --> A2["Phương án 2: PaddleOCR + Rule-based"]
    PDF --> A3["Phương án 3: VLM-Only"]
    PDF --> A4["Phương án 4: Hybrid PyMuPDF + VLM"]
    PDF --> A5["Phương án 5: Hybrid PyMuPDF + VLM v2"]
    
    A1 --> JSON["📊 Structured JSON"]
    A2 --> JSON
    A3 --> JSON
    A4 --> JSON
    A5 --> JSON
```

---

## Phương án 1: Docling + Text LLM *(Thế hệ đầu)*

> **Trạng thái**: Vẫn hoạt động như fallback trong pipeline chính

### Luồng xử lý

```
PDF (bytes) → Docling (DocumentConverter) → DoclingDocument
→ Export per-page Markdown → Text LLM (qwen2.5:3b) → JSON → Validate
```

### Mô hình & Thư viện

| Thành phần | Công nghệ | Vai trò |
|-----------|-----------|---------|
| OCR / Layout | **Docling** (`docling.document_converter`) | PDF → DoclingDocument (layout, reading order, table structure) |
| Export | Docling export | → Markdown, DocTags, Lossless JSON |
| LLM | **Qwen 2.5:3b** (text-only, Ollama) | Markdown → Structured JSON |
| Validation | Custom schema validator | Type check + required fields |
| Post-process | Unicode fix, sanitize | Greek→Fullwidth, 简体→日本語 |

### Files liên quan

- `docling_service.py` — PDF → DoclingDocument → Export
- `docling_vlm_service.py` — Markdown → LLM → JSON → Validate
- `docling_pipeline.py` — Pipeline orchestrator (pattern detect + fallback)

### Ưu / Nhược điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|-------------|
| Nhanh (text-only LLM, ~3s/page) | Phụ thuộc vào chất lượng Docling OCR |
| Không cần GPU mạnh (3B model) | LLM hay bị hallucinate tên cột/hàng |
| Docling xử lý layout tốt | Không đọc được PDF scan (image-based) |
| Có schema validation | Docling + dependencies nặng (~2GB) |

---

## Phương án 2: PaddleOCR PP-StructureV3 + Rule-based Parser

> **Trạng thái**: Experimental, chưa tích hợp vào pattern chính

### Luồng xử lý

```
PDF (bytes) → Images (400 DPI) → PP-StructureV3 → JSON structure
→ Rule-based Parser → Structured JSON (no LLM needed)
```

### Mô hình & Thư viện

| Thành phần | Công nghệ | Vai trò |
|-----------|-----------|---------|
| PDF→Images | **PyMuPDF** (`fitz`) | PDF → PNG at 400 DPI |
| OCR + Structure | **PaddleOCR PP-StructureV3** | Image → Table structure (HTML) |
| Parser | Custom rule-based (`table_parser.py`) | HTML tables → Validated JSON |

### Files liên quan

- `paddle_ocr_service.py` — PP-StructureV3 pipeline
- `table_parser.py` — Rule-based fuel price table parser

### Ưu / Nhược điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|-------------|
| **Không cần LLM** (hoàn toàn deterministic) | Chỉ xử lý được format cố định |
| Nhanh, chính xác cho format đã biết | PP-StructureV3 dependencies rất nặng |
| Validation chặt (location, period, price) | Không linh hoạt với layout mới |

---

## Phương án 3: VLM-Only *(Pattern 1, 2)*

> **Trạng thái**: Đang sử dụng cho Pattern 1 (+ Docling markdown) và Pattern 2 (VLM thuần)

### Luồng xử lý

**Pattern 1** (Docling + Rule-based, không dùng VLM):
```
PDF → Docling → Markdown → Rule-based table flatten → Direct parse (no LLM)
```

**Pattern 2** (VLM thuần):
```
PDF (bytes) → PyMuPDF → Images (400 DPI) → qwen2.5vl:7b → JSON
```

### Mô hình & Thư viện

| Thành phần | Công nghệ | Vai trò |
|-----------|-----------|---------|
| PDF→Images | **PyMuPDF** (`fitz`) | Render PDF pages at 400 DPI |
| VLM | **Qwen 2.5-VL:7B** (Ollama) | Image → Structured JSON |
| JSON Parse | Regex + `json.loads` | Extract JSON from VLM response |
| Ollama Client | **httpx** + streaming | API calls with ngrok support |

### Chi tiết Pattern

| Pattern | Pipeline | Dùng LLM? | needs_raw_pdf |
|---------|----------|-----------|--------------|
| **Pattern 1** | Docling → Markdown → Rule-based flatten → Direct parse | ❌ Không | `False` |
| **Pattern 2** | PDF → Images → VLM → JSON | ✅ Có (VLM) | `True` |

### Ưu / Nhược điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|-------------|
| Đơn giản, ít code | VLM hay bị hallucinate số liệu |
| VLM hiểu layout phức tạp | Chậm (~60-90s/page qua ngrok) |
| Pattern 1 hoàn toàn deterministic | Không có cơ chế kiểm tra chéo |
| | SSL errors với ngrok tunnel |

---

## Phương án 4: Hybrid PyMuPDF + VLM *(Pattern 3, 4, 5)* — **Thế hệ chính**

> **Trạng thái**: Đang sử dụng cho Pattern 3, 4, 5

### Luồng xử lý (3 giai đoạn)

```mermaid
graph LR
    PDF["📄 PDF"] --> S1["Stage 1: PyMuPDF"]
    PDF --> S2["Stage 2: VLM"]
    S1 --> |"Ground Truth"| S3
    S2 --> |"Structure"| S3["Stage 3: Cross-check"]
    S3 --> JSON["📊 Corrected JSON"]
```

```
Stage 1: PDF → PyMuPDF (get_text "words") → Reference rows + Headers + Supplier
Stage 2: PDF → Images (400 DPI) → qwen2.5vl:7b → Table structure JSON
Stage 3: Cross-check → Correct numbers + headers + missing rows
Post:    Normalize hyphens, fix row/header mismatch
```

### Mô hình & Thư viện

| Thành phần | Công nghệ | Vai trò |
|-----------|-----------|---------|
| Ground Truth | **PyMuPDF** (`fitz`, `get_text("words")`) | Extract exact text + positions |
| Word Merge | Custom algorithm | Merge split words by X-gap |
| VLM | **Qwen 2.5-VL:7B** (Ollama, `num_predict: 8192`) | Table structure from images |
| JSON Recovery | `_recover_truncated_json()` | Fix incomplete VLM responses |
| Cross-check | Text-matching algorithm | Number correction, row injection |
| Post-process | Hyphen normalize, row/header fix | Clean final output |

### Chi tiết Cross-check (Stage 3)

| Bước | Mô tả | Phương pháp |
|------|-------|-------------|
| 3a | Supplier correction | PyMuPDF supplier → override VLM if detected |
| 3b | Header cross-check | Replace VLM headers if PyMuPDF count matches |
| 3c | Number cross-check | Match rows by product text → replace wrong numbers |
| 3d | Missing row injection | Detect rows in PyMuPDF but not VLM → inject |

### Quality Gate

```python
MIN_VALID_PRICES_FOR_CROSSCHECK = 6
# Chỉ bật cross-check khi PyMuPDF tìm được ≥6 giá trị hợp lệ
# Tránh cross-check sai khi PDF là scan/image-based
```

### Ưu / Nhược điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|-------------|
| Chính xác cao (95%+ prices) | Matching text-based không xử lý được duplicate |
| PyMuPDF nhanh (<0.1s) | Product name trùng lặp → match sai row |
| Self-correcting pipeline | Location fill bằng carry-forward có khi sai |
| JSON truncation recovery | Không xử lý được layout có location riêng dòng |

---

## Phương án 5: Hybrid PyMuPDF + VLM v2 *(Pattern 6)* — **Mới nhất**

> **Trạng thái**: Đang sử dụng cho Pattern 6, đạt 100% accuracy

### Cải tiến so với Phương án 4

```mermaid
graph TD
    subgraph "Phương án 4: text-match"
        A["Match row by product text"] --> B["Carry-forward location"]
        B --> C["Inject missing rows"]
    end
    
    subgraph "Phương án 5: positional rebuild"
        D["Two-pass location detection"] --> E["Positional row rebuild"]
        E --> F["Complete PyMuPDF ground truth"]
    end
    
    A -.->|"Fails with duplicates"| D
```

### Luồng xử lý (3 giai đoạn — cải tiến)

```
Stage 1: PDF → PyMuPDF (two-pass)
  Pass 1: Identify data rows + location labels separately
  Pass 2: Assign locations by nearest Y-position
  
Stage 2: PDF → Images → qwen2.5vl:7b → Table structure

Stage 3: Positional row rebuild
  - Skip empty VLM rows → match data rows to PyMuPDF rows in order
  - Rebuild entire row from PyMuPDF ground truth
  - Remove garbage VLM rows
```

### Kỹ thuật mới

| Kỹ thuật | Mô tả |
|---------|-------|
| **Two-pass location detection** | Pass 1: tách location labels (dòng riêng) và data rows. Pass 2: assign location bằng khoảng cách Y gần nhất |
| **Oil type classification** | Nhận biết 灯油/軽油/A重油/LSA重油 để phân biệt product vs location text |
| **Positional row rebuild** | Thay vì match text, dùng vị trí thứ tự: VLM row 0 → PyMuPDF row 0, etc. |
| **Supplier detection fix** | Không fallback recipient (có 御中) làm supplier |
| **Complete rebuild** | Khi VLM output garbled (71 rows thay vì 12), rebuild hoàn toàn từ PyMuPDF |

### Ưu / Nhược điểm

| ✅ Ưu điểm | ❌ Nhược điểm |
|-----------|-------------|
| **100% price accuracy** (72/72 trên test6) | Phụ thuộc nhiều hơn vào PyMuPDF |
| Xử lý được duplicate product names | Chỉ hoạt động tốt với text-based PDF |
| Location labels trên dòng riêng → OK | VLM vẫn cần chạy (cho metadata/headers) |
| Self-healing khi VLM output garbled | |

---

## Bảng so sánh tổng hợp

| Tiêu chí | Docling+LLM | PaddleOCR | VLM-Only | Hybrid v1 | Hybrid v2 |
|---------|------------|-----------|----------|-----------|-----------|
| **OCR Engine** | Docling | PP-StructureV3 | PyMuPDF (render) | PyMuPDF (text) | PyMuPDF (text) |
| **AI Model** | qwen2.5:3b | Không | qwen2.5vl:7b | qwen2.5vl:7b | qwen2.5vl:7b |
| **Model Type** | Text LLM | — | Vision LLM | Vision LLM | Vision LLM |
| **Cross-check** | ❌ | ❌ | ❌ | ✅ Text-match | ✅ Positional |
| **Tốc độ** | ~3s/page | ~5s/page | ~60s/page | ~60s/page | ~60s/page |
| **Accuracy** | ~80% | ~95%* | ~71% | ~95% | **100%** |
| **Scan PDF** | ⚠️ Limited | ✅ Tốt | ✅ Tốt | ⚠️ Fallback | ⚠️ Fallback |
| **Dependencies** | Docling (~2GB) | PaddleOCR (~3GB) | PyMuPDF (~20MB) | PyMuPDF (~20MB) | PyMuPDF (~20MB) |
| **Pattern** | Fallback | Experimental | 1, 2 | 3, 4, 5 | 6 |

> *PaddleOCR accuracy chỉ áp dụng cho format cố định đã hardcode

---

## Mô hình AI đang sử dụng

| Model | Type | Size | Host | Dùng trong |
|-------|------|------|------|-----------|
| **qwen2.5vl:7b** | Vision-Language Model | 7B | Ollama (ngrok) | Pattern 2-6 (VLM stage) |
| **qwen2.5:3b** | Text LLM | 3B | Ollama (ngrok) | Docling fallback pipeline |
| **qwen3-vl:latest** | Vision-Language Model | — | Ollama (ngrok) | Config sẵn, chưa dùng |
| **deepseek-ocr:3b** | OCR model | 3B | Ollama (ngrok) | Config sẵn, chưa dùng |

### Ollama Infrastructure

```
Local Machine ←── HTTPS ──→ ngrok Tunnel ←──→ Colab/GPU Server (Ollama)
                              ↑
                    versicolor-torpidly-sonja.ngrok-free.dev
```

---

## Thư viện chính

| Thư viện | Vai trò | Dùng trong |
|---------|---------|-----------|
| **PyMuPDF** (fitz) | PDF text extraction, render to images | Pattern 2-6, all hybrid |
| **Docling** | Document understanding, layout analysis | Fallback pipeline |
| **PaddleOCR** | Table structure recognition | Experimental |
| **httpx** | Async HTTP client (Ollama API) | ollama_client.py |
| **FastAPI** | REST API server | routes.py |

---

## Lịch sử phát triển

```mermaid
timeline
    title OCR AI — Lịch sử phát triển phương án
    
    Giai đoạn 1 : Docling + Text LLM
               : PDF → Docling → Markdown → qwen2.5 3b → JSON
               : Nhanh nhưng LLM hallucinate
               
    Giai đoạn 2 : VLM-Only Pattern 1 và 2
               : PDF → Images → qwen2.5vl 7b → JSON
               : Pattern 1 Rule-based không LLM
               
    Giai đoạn 3 : Hybrid v1 Pattern 3 4 5
               : PyMuPDF ground truth + VLM + Cross-check
               : Text-based row matching 95 pct accuracy
               
    Giai đoạn 4 : Hybrid v2 Pattern 6
               : Two-pass location + Positional rebuild
               : 100 pct accuracy
```
