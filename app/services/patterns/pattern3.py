"""
OCR AI - Pattern 3: PaddleOCR PP-StructureV3 + LLM Extraction

Pipeline: PDF → PP-StructureV3 (layout+table OCR) → Clean Markdown → qwen2.5:7b → JSON

PP-StructureV3 handles:
- Layout analysis (text, tables, figures)
- Table structure recognition with cell-level accuracy
- OCR text extraction (CJK support)
- Output: clean Markdown with properly formatted tables

Then qwen2.5:7b extracts structured JSON from the clean markdown.
"""

import re
import json
from typing import List, Dict, Any, Optional

from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# LLM Extraction Prompt — markdown → JSON
# ──────────────────────────────────────────────

LLM_EXTRACTION_PROMPT = """あなたはデータ抽出システムです。以下のMarkdownから燃料価格データをJSON形式で抽出してください。

DOCUMENT:
{markdown}

出力形式（JSONのみ、説明不要）:
{{
  "supplier": "会社名 or null",
  "items": [
    {{
      "location": "出荷地名",
      "product_name": "品名（日本語フルネーム）",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 数値
    }}
  ]
}}

抽出ルール:
1. 会社名（supplier）: 商事、株式会社を含む名前を探す
2. 出荷地名: "AA出荷地"、"BB出荷地"、"CC出荷地" などそのまま記載
3. 列の略称を日本語フルネームに変換:
   - HG → ハイオク
   - RG → レギュラー
   - KR → 灯油
   - GO → 軽油
   - A重油 → Ａ重油
   - LSA → ＬＳＡ
4. 期間の解析:
   - 文書内の年を使用（例: 2025年5月 → year=2025, month=5）
   - "01~02" → period_from="2025-05-01", period_to="2025-05-02"
   - "03~07" → period_from="2025-05-03", period_to="2025-05-07"
5. 各（出荷地 × 品名 × 期間）の組み合わせごとに1つのitemを作る
6. unit_priceは数値型（float）。通常80〜120の範囲
7. 空セルの出荷地は直前の出荷地と同じ
8. データが見つからない場合: {{"supplier": null, "items": []}}

JSON:"""


class Pattern3(BasePattern):
    """
    Pattern 3: PaddleOCR PP-StructureV3 + LLM extraction.

    PDF → PP-StructureV3 → Clean Markdown → qwen2.5:7b → JSON
    Fast, accurate, works on CPU. No VLM needed.
    """

    name = "pattern3"
    description = "PaddleOCR PP-StructureV3 + LLM extraction"
    needs_raw_pdf = True

    def can_handle(self, pages_markdown: List[str]) -> bool:
        return False

    def extract(self, pages_markdown: List[str]) -> Dict[str, Any]:
        return {"supplier": None, "items": [], "page_results": [], "flattened_pages": []}

    async def extract_from_pdf_async(
        self,
        pdf_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        PaddleOCR pipeline: PDF → PP-StructureV3 → Markdown → LLM → JSON
        """
        model_text = "qwen2.5:7b"

        merged_supplier = None
        merged_items = []
        page_results = []
        flattened_pages = []

        # === Step 1: PaddleOCR PP-StructureV3 ===
        try:
            from app.services.paddle_ocr_service import process_pdf_with_paddle
            pages_markdown = process_pdf_with_paddle(pdf_bytes)
        except Exception as e:
            print(f"[Pattern3] PaddleOCR failed: {e}")
            return {
                "supplier": None, "items": [],
                "page_results": [{"page": 1, "success": False, "items_count": 0,
                                  "error": f"PaddleOCR failed: {str(e)}",
                                  "method": "paddleocr", "pattern": self.name}],
                "flattened_pages": [],
            }

        if not pages_markdown:
            return {
                "supplier": None, "items": [],
                "page_results": [{"page": 1, "success": False, "items_count": 0,
                                  "error": "PaddleOCR returned no pages",
                                  "method": "paddleocr", "pattern": self.name}],
                "flattened_pages": [],
            }

        # === Step 2: LLM Extraction per page ===
        from app.services.ollama_client import ollama_client
        from app.services.docling_vlm_service import sanitize_extracted_data

        for page_no, page_md in pages_markdown:
            flattened_pages.append((page_no, page_md))
            print(f"[Pattern3] Page {page_no}: Extracting with {model_text}...")

            prompt = LLM_EXTRACTION_PROMPT.format(markdown=page_md)

            try:
                response = await ollama_client.generate_text(
                    model=model_text,
                    prompt=prompt,
                )
            except Exception as e:
                print(f"[Pattern3] Page {page_no}: LLM extraction failed: {e}")
                page_results.append({
                    "page": page_no, "success": False, "items_count": 0,
                    "method": f"paddleocr+llm:{model_text}",
                    "pattern": self.name,
                    "error": f"LLM failed: {str(e)}",
                })
                continue

            if not response:
                page_results.append({
                    "page": page_no, "success": False, "items_count": 0,
                    "method": f"paddleocr+llm:{model_text}",
                    "pattern": self.name,
                    "error": "Empty LLM response",
                })
                continue

            # Parse JSON from LLM response
            json_data = _extract_json_from_response(response)
            if not json_data:
                page_results.append({
                    "page": page_no, "success": False, "items_count": 0,
                    "method": f"paddleocr+llm:{model_text}",
                    "pattern": self.name,
                    "error": "No valid JSON in LLM response",
                    "raw_response": response[:500],
                })
                continue

            # Sanitize
            raw_count = len(json_data.get("items", []))
            json_data = sanitize_extracted_data(json_data)

            if not merged_supplier and json_data.get("supplier"):
                merged_supplier = json_data["supplier"]

            items = json_data.get("items", [])
            merged_items.extend(items)
            print(f"[Pattern3] Page {page_no}: {len(items)} items (raw: {raw_count})")

            page_results.append({
                "page": page_no, "success": True, "items_count": len(items),
                "method": f"paddleocr+llm:{model_text}",
                "pattern": self.name,
            })

        return {
            "supplier": merged_supplier,
            "items": merged_items,
            "page_results": page_results,
            "flattened_pages": flattened_pages,
        }


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _extract_json_from_response(response: str) -> Optional[dict]:
    """Extract JSON object from LLM response text."""
    # Try direct parse
    try:
        return json.loads(response.strip())
    except json.JSONDecodeError:
        pass

    # Try ```json ... ``` blocks
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try { ... } pattern
    brace_match = re.search(r'\{.*\}', response, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return None
