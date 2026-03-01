"""
Test VLM-Only Pipeline

Usage:
    python scripts/test_vlm.py samples/input/test6.pdf
    python scripts/test_vlm.py samples/input/test6.pdf --pattern generic
    python scripts/test_vlm.py samples/input/test6.pdf --model qwen2.5vl:7b
"""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/test_vlm.py <pdf_file> [--pattern NAME] [--model NAME]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        sys.exit(1)

    # Parse optional args
    pattern_name = None
    model = None
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--pattern" and i + 1 < len(sys.argv):
            pattern_name = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--model" and i + 1 < len(sys.argv):
            model = sys.argv[i + 1]
            i += 2
        else:
            i += 1

    # Read PDF
    with open(pdf_path, 'rb') as f:
        pdf_bytes = f.read()

    basename = os.path.basename(pdf_path).rsplit('.', 1)[0]
    file_size = len(pdf_bytes)

    print(f"Testing VLM-Only Pipeline with: {pdf_path}")
    print(f"   File size: {file_size / 1024:.1f} KB")
    if pattern_name:
        print(f"   Pattern: {pattern_name}")
    if model:
        print(f"   Model: {model}")
    print("=" * 60)

    # Check Ollama
    from app.config import settings
    from app.services.ollama_client import ollama_client

    print(f"Ollama host: {settings.ollama_host}")
    print(f"Model: {model or settings.model_qwen_vl}")

    async def check_health():
        return await ollama_client.check_health()

    if asyncio.run(check_health()):
        print("Ollama is available")
    else:
        print("ERROR: Ollama is not available!")
        sys.exit(1)

    print("=" * 60)

    # Run extraction
    from app.services.vlm_service import process_pdf_vlm_only

    start = time.time()

    async def run():
        return await process_pdf_vlm_only(
            pdf_bytes=pdf_bytes,
            pattern_name=pattern_name,
            model=model,
        )

    result = asyncio.run(run())
    elapsed = time.time() - start

    print("=" * 60)
    print(f"Completed in {elapsed:.1f}s")

    # Show summary
    data = result.get("data", {})
    if data:
        print(f"Status: {result.get('status')}")
        print(f"Supplier: {data.get('supplier')}")
        print(f"Date: {data.get('document_date')}")
        tables = data.get("tables", [])
        print(f"Tables: {len(tables)}")
        for t in tables:
            rows = t.get("rows", [])
            print(f"   Table: {t.get('table_name', 'unnamed')} — "
                  f"{len(t.get('headers', []))} cols, {len(rows)} rows")
    else:
        print(f"Error: {result.get('error')}")

    # Save result
    os.makedirs("reports", exist_ok=True)
    pattern_tag = pattern_name or "generic"
    output_path = f"reports/vlm_{pattern_tag}_{basename}.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResult saved to: {output_path}")

    # JSON preview
    if data:
        print(f"\nJSON Preview:")
        preview = {
            "supplier": data.get("supplier"),
            "document_date": data.get("document_date"),
            "tables_count": len(data.get("tables", [])),
            "total_rows": sum(
                len(t.get("rows", []))
                for t in data.get("tables", [])
            ),
        }
        print(json.dumps(preview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
