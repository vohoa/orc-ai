"""
Quick test for Pattern3 VLM pipeline.
Usage: python scripts/test_pattern3.py [pdf_path]
"""
import asyncio
import json
import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "samples/input/test3.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"❌ File not found: {pdf_path}")
        return
    
    print(f"📄 Testing Pattern3 with: {pdf_path}")
    print(f"   File size: {os.path.getsize(pdf_path) / 1024:.1f} KB")
    print("=" * 60)
    
    # Check Ollama connection
    from app.services.ollama_client import ollama_client
    from app.config import settings
    
    print(f"🔗 Ollama host: {settings.ollama_host}")
    print(f"🤖 Model: {settings.model_qwen_vl}")
    
    health = await ollama_client.check_health()
    if not health:
        print("❌ Ollama is not available!")
        return
    print("✅ Ollama is available")
    
    # Check model
    model_ok = await ollama_client.check_model_exists(settings.model_qwen_vl)
    print(f"{'✅' if model_ok else '❌'} Model {settings.model_qwen_vl} {'found' if model_ok else 'NOT found'}")
    if not model_ok:
        return
    
    print("=" * 60)
    
    # Run Pattern3
    from app.services.patterns.pattern3 import Pattern3
    
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    pattern = Pattern3()
    
    start = time.time()
    result = await pattern.extract_from_pdf_async(pdf_bytes)
    elapsed = time.time() - start
    
    print("=" * 60)
    print(f"⏱️  Completed in {elapsed:.1f}s")
    print(f"🏢 Supplier: {result.get('supplier')}")
    print(f"📅 Date: {result.get('document_date')}")
    print(f"📊 Tables: {len(result.get('tables', []))}")
    
    # Show page results
    for pr in result.get("page_results", []):
        status = "✅" if pr.get("success") else "❌"
        print(f"   {status} Page {pr['page']}: {pr.get('tables_count', 0)} tables, {pr.get('rows_count', 0)} rows")
        if not pr.get("success"):
            print(f"      Error: {pr.get('error', 'unknown')}")
    
    # Save result to file
    output_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_path = f"reports/pattern3_{output_name}.json"
    os.makedirs("reports", exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Result saved to: {output_path}")
    
    # Print JSON preview
    print("\n📋 JSON Preview:")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    asyncio.run(main())
