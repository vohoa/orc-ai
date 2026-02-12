"""
Quick test for Pattern4 VLM pipeline.
Usage: python scripts/test_pattern4.py [pdf_path]
"""
import asyncio
import json
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "samples/input/test4.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    
    print(f"Testing Pattern4 with: {pdf_path}")
    print(f"   File size: {os.path.getsize(pdf_path) / 1024:.1f} KB")
    print("=" * 60)
    
    from app.services.ollama_client import ollama_client
    from app.config import settings
    
    print(f"Ollama host: {settings.ollama_host}")
    print(f"Model: {settings.model_qwen_vl}")
    
    health = await ollama_client.check_health()
    if not health:
        print("Ollama is not available!")
        return
    print("Ollama is available")
    
    model_ok = await ollama_client.check_model_exists(settings.model_qwen_vl)
    if not model_ok:
        print(f"Model {settings.model_qwen_vl} NOT found")
        return
    print(f"Model {settings.model_qwen_vl} found")
    
    print("=" * 60)
    
    from app.services.patterns.pattern4 import Pattern4
    
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    pattern = Pattern4()
    
    start = time.time()
    result = await pattern.extract_from_pdf_async(pdf_bytes)
    elapsed = time.time() - start
    
    print("=" * 60)
    print(f"Completed in {elapsed:.1f}s")
    print(f"Supplier: {result.get('supplier')}")
    print(f"Date: {result.get('document_date')}")
    print(f"Tables: {len(result.get('tables', []))}")
    
    for pr in result.get("page_results", []):
        status = "OK" if pr.get("success") else "FAIL"
        print(f"   [{status}] Page {pr['page']}: {pr.get('tables_count', 0)} tables, {pr.get('rows_count', 0)} rows")
        if not pr.get("success"):
            print(f"      Error: {pr.get('error', 'unknown')}")
    
    os.makedirs("reports", exist_ok=True)
    output_path = "reports/pattern4_test4.json"
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\nResult saved to: {output_path}")
    print("\nJSON Preview:")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    asyncio.run(main())
