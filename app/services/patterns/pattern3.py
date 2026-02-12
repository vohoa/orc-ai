"""
OCR AI - Pattern 3: VLM-Only Table Extraction

Pipeline: PDF → Images (400 DPI) → qwen2.5vl:7b → JSON

Simple: send each page image to VLM, get structured JSON back.
"""

import base64
import io
import json
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# Prompt for VLM
# ──────────────────────────────────────────────

VLM_PROMPT = """あなたはOCRと表データ抽出の専門AIです。
この画像を分析して、すべてのテーブルデータを抽出してください。

以下のJSON形式で返してください:

{
  "supplier": "会社名（見つかれば）",
  "document_date": "書類の日付（見つかれば、YYYY-MM-DD形式）",
  "tables": [
    {
      "table_name": "テーブルの説明",
      "headers": ["列1", "列2", "列3"],
      "rows": [
        ["値1", "値2", "値3"],
        ["値4", "値5", "値6"]
      ]
    }
  ]
}

ルール:
1. 画像内のすべてのテーブルを抽出してください
2. 数値はそのまま文字列として保持してください（例: "1,234.5"）
3. 空のセルは空文字列 "" にしてください
4. テーブルが見つからない場合は "tables": [] を返してください
5. JSONのみ返してください。説明は不要です"""


# ──────────────────────────────────────────────
# PDF → Images helper
# ──────────────────────────────────────────────

def _pdf_to_images(pdf_bytes: bytes, dpi: int = 400) -> List[bytes]:
    """Convert PDF bytes to list of PNG image bytes, one per page."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)
        img_bytes = pix.tobytes("png")
        images.append(img_bytes)

    doc.close()
    return images


# ──────────────────────────────────────────────
# JSON extraction from VLM response
# ──────────────────────────────────────────────

def _extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from VLM response, handling markdown code blocks."""
    if not response_text:
        return {}

    text = response_text.strip()

    # Remove markdown code block if present
    if text.startswith("```"):
        # Remove first line (```json or ```)
        lines = text.split("\n")
        lines = lines[1:]  # Remove opening ```
        # Remove closing ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern3(BasePattern):
    """
    Pattern 3: VLM-only table extraction using qwen2.5vl:7b.

    Pipeline: PDF → Images (400 DPI) → qwen2.5vl:7b → JSON
    Simple and effective. Send image, get JSON.
    """

    name = "pattern3"
    description = "VLM-only extraction (qwen2.5vl:7b image → JSON)"
    needs_raw_pdf = True

    def can_handle(self, pages_markdown: list) -> bool:
        # Pattern3 works with raw PDF, not markdown
        return False

    def extract(self, pages_markdown: list) -> Dict[str, Any]:
        # Not used - this pattern works with raw PDF
        return {"supplier": None, "tables": [], "page_results": []}

    async def extract_from_pdf_async(
        self,
        pdf_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        VLM pipeline: PDF → Images → qwen2.5vl:7b → JSON

        Each page is sent as an image to the VLM for analysis.
        """
        print("[Pattern3] Starting VLM extraction with qwen2.5vl:7b...")

        # Step 1: PDF → Images
        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[Pattern3] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[Pattern3] PDF to image conversion failed: {e}")
            return {
                "supplier": None,
                "document_date": None,
                "tables": [],
                "page_results": [{
                    "page": 1,
                    "success": False,
                    "error": f"PDF conversion failed: {str(e)}",
                    "method": "qwen2.5vl:7b",
                    "pattern": self.name
                }]
            }

        # Step 2: Send each page to VLM
        model = settings.model_qwen_vl  # qwen2.5vl:7b
        all_tables = []
        supplier = None
        document_date = None
        page_results = []

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[Pattern3] Processing page {page_no}/{len(images)} with {model}...")

            try:
                # Encode image to base64
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                # Send to VLM
                response = await ollama_client.generate_with_image(
                    model=model,
                    prompt=VLM_PROMPT,
                    image_base64=img_b64,
                    stream=True,
                )

                if not response:
                    print(f"[Pattern3] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "VLM returned empty response",
                        "method": model,
                        "pattern": self.name
                    })
                    continue

                # Parse JSON from response
                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[Pattern3] Page {page_no}: Could not parse JSON from response")
                    print(f"[Pattern3] Raw response: {response[:500]}")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "Could not parse JSON from VLM response",
                        "raw_response": response[:1000],
                        "method": model,
                        "pattern": self.name
                    })
                    continue

                # Extract data
                if not supplier and parsed.get("supplier"):
                    supplier = parsed["supplier"]
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                page_tables = parsed.get("tables", [])
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[Pattern3] Page {page_no}: {len(page_tables)} tables, {total_rows} rows")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": model,
                    "pattern": self.name
                })

            except Exception as e:
                print(f"[Pattern3] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": str(e),
                    "method": model,
                    "pattern": self.name
                })

        # Step 3: Return combined result
        print(f"[Pattern3] Done: {len(all_tables)} tables, supplier={supplier}, date={document_date}")

        return {
            "supplier": supplier,
            "document_date": document_date,
            "tables": all_tables,
            "page_results": page_results
        }
