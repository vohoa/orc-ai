# OCR CLI - Command Line Interface

A simple CLI tool to process PDF documents using the OCR AI API.

---

## Installation

### Option 1: Create symlink (Recommended)

```bash
# Create global command
sudo ln -sf /home/dragons/Documents/Projects/OCR_AI/scripts/ocr-cli.sh /usr/local/bin/ocr-cli

# Verify installation
ocr-cli --help
```

### Option 2: Add to PATH

```bash
# Add to ~/.bashrc
echo 'export PATH="$PATH:/home/dragons/Documents/Projects/OCR_AI/scripts"' >> ~/.bashrc
source ~/.bashrc

# Use directly
ocr-cli.sh -input doc.pdf -output result.json
```

---

## Usage

```bash
ocr-cli -input <pdf_file> -output <output_path> [options]
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `-input <file>` | Path to input PDF file |
| `-output <path>` | Path to output file (JSON or Markdown) |

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-endpoint <name>` | `qwen-json` | API endpoint to use |
| `-host <url>` | `http://localhost:8000` | API server URL |
| `-h, --help` | - | Show help message |

### Available Endpoints

| Endpoint | Output | Description |
|----------|--------|-------------|
| `hybrid` | JSON | Text extraction + VLM fallback (recommended) |
| `qwen-json` | JSON | VLM direct extraction to JSON |
| `qwen-markdown` | Markdown | VLM extraction to Markdown |
| `ocr-markdown` | Markdown | DeepSeek OCR to Markdown |

---

## Examples

### Basic Usage

```bash
# Extract JSON using default endpoint (qwen-json)
ocr-cli -input /path/to/document.pdf -output /path/to/result.json

# Extract JSON using hybrid mode (recommended)
ocr-cli -input document.pdf -output result.json -endpoint hybrid
```

### Markdown Output

```bash
# Using Qwen3-VL (more accurate)
ocr-cli -input document.pdf -output result.md -endpoint qwen-markdown

# Using DeepSeek-OCR (faster)
ocr-cli -input document.pdf -output result.md -endpoint ocr-markdown
```

### Custom API Host

```bash
# Use remote API server
ocr-cli -input document.pdf -output result.json -host http://192.168.1.100:8000
```

### Batch Processing

```bash
# Process multiple files
for pdf in /path/to/pdfs/*.pdf; do
    name=$(basename "$pdf" .pdf)
    ocr-cli -input "$pdf" -output "/path/to/output/${name}.json" -endpoint hybrid
done
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_API_HOST` | `http://localhost:8000` | Default API host |

### Set Default API Host

```bash
# Temporary (current session)
export OCR_API_HOST="http://192.168.1.100:8000"

# Permanent (add to ~/.bashrc)
echo 'export OCR_API_HOST="http://localhost:8000"' >> ~/.bashrc
source ~/.bashrc
```

---

## Output Formats

### JSON Output (hybrid, qwen-json)

```json
{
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
}
```

### Markdown Output (qwen-markdown, ocr-markdown)

```markdown
<!-- Page 1 -->

# Document Title

| Column1 | Column2 | Column3 |
|---------|---------|---------|
| Value1  | Value2  | Value3  |

<!-- Page 2 -->

...
```

---

## Troubleshooting

### Error: Connection refused

```bash
# Check if API server is running
curl http://localhost:8000/api/v1/health

# Start the API server
cd /home/dragons/Documents/Projects/OCR_AI
docker compose up -d
```

### Error: Model not found

```bash
# Check available models
curl http://localhost:8000/api/v1/models/status

# Pull required models on Ollama server
ollama pull qwen3-vl:latest
ollama pull qwen2.5:3b
ollama pull deepseek-ocr:3b
```

### Error: File not found

```bash
# Use absolute path
ocr-cli -input /full/path/to/document.pdf -output /full/path/to/result.json
```

---

## Quick Reference

```bash
# JSON extraction (recommended)
ocr-cli -input doc.pdf -output result.json -endpoint hybrid

# JSON extraction with VLM
ocr-cli -input doc.pdf -output result.json -endpoint qwen-json

# Markdown extraction
ocr-cli -input doc.pdf -output result.md -endpoint qwen-markdown

# Fast OCR to Markdown
ocr-cli -input doc.pdf -output result.md -endpoint ocr-markdown

# With custom host
ocr-cli -input doc.pdf -output result.json -host http://server:8000
```
