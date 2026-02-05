#!/bin/bash
# OCR AI - Simple CLI Wrapper
# Usage: ocr-cli -input <pdf_file> -output <output_path> [-endpoint <name>] [-host <url>]
#
# Install: sudo ln -sf /home/dragons/Documents/Projects/OCR_AI/scripts/ocr-cli.sh /usr/local/bin/ocr-cli

# Default values
API_HOST="${OCR_API_HOST:-http://localhost:8000}"
ENDPOINT="qwen-json"
INPUT_FILE=""
OUTPUT_PATH=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -input)
            INPUT_FILE="$2"
            shift 2
            ;;
        -output)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        -endpoint)
            ENDPOINT="$2"
            shift 2
            ;;
        -host)
            API_HOST="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ocr-cli -input <pdf_file> -output <output_path> [options]"
            echo ""
            echo "Required:"
            echo "  -input <file>      Input PDF file"
            echo "  -output <path>     Output file path"
            echo ""
            echo "Options:"
            echo "  -endpoint <name>   hybrid, qwen-json, qwen-markdown, ocr-markdown, deepseek-ocr (default: qwen-json)"
            echo "  -host <url>        API host (default: http://localhost:8000)"
            echo ""
            echo "Examples:"
            echo "  ocr-cli -input doc.pdf -output result.json"
            echo "  ocr-cli -input doc.pdf -output result.json -endpoint hybrid"
            echo "  ocr-cli -input doc.pdf -output result.md -endpoint qwen-markdown"
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'"
            exit 1
            ;;
    esac
done

# Validate
if [[ -z "$INPUT_FILE" ]]; then
    echo "Error: -input is required"
    exit 1
fi

if [[ -z "$OUTPUT_PATH" ]]; then
    echo "Error: -output is required"
    exit 1
fi

if [[ ! -f "$INPUT_FILE" ]]; then
    echo "Error: File not found: $INPUT_FILE"
    exit 1
fi

# Build endpoint URL
API_URL="${API_HOST}/api/v1/process/${ENDPOINT}?save=false"

echo "Processing: $INPUT_FILE"
echo "Endpoint: $ENDPOINT"
echo "Output: $OUTPUT_PATH"

# Call API
RESPONSE=$(curl -s -X POST "$API_URL" -F "file=@${INPUT_FILE}")

# Check for error
if echo "$RESPONSE" | grep -q '"detail"'; then
    echo "Error: $(echo "$RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin).get('detail','Unknown error'))")"
    exit 1
fi

# Save output
if [[ "$ENDPOINT" == *"markdown"* ]]; then
    # Markdown output
    echo "$RESPONSE" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for page in data.get('pages', []):
    if page.get('markdown'):
        print(f\"<!-- Page {page['page']} -->\n\")
        print(page['markdown'])
        print()
" > "$OUTPUT_PATH"
else
    # JSON output
    echo "$RESPONSE" | python3 -c "
import sys, json
data = json.load(sys.stdin)
print(json.dumps(data.get('data', data), indent=2, ensure_ascii=False))
" > "$OUTPUT_PATH"
fi

if [[ -s "$OUTPUT_PATH" ]]; then
    echo "Success! Saved to: $OUTPUT_PATH"
else
    echo "Error: Failed to save output"
    exit 1
fi
