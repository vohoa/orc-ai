"""
OCR AI - Pattern 3: VLM-powered Fuel Price Extraction

Uses qwen3-vl (Vision Language Model) to OCR page images into clean
markdown, then extracts structured data via LLM text processing.

Pipeline: PDF → Images → VLM OCR → Clean Markdown → LLM Extract → JSON

This pattern bypasses Docling entirely — it handles the full pipeline
from raw PDF bytes to structured JSON output.
"""

import re
import base64
from typing import List, Dict, Any, Optional

from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# VLM OCR Prompt — converts page image to markdown
# ──────────────────────────────────────────────

VLM_OCR_PROMPT = """あなたはOCRシステムです。この画像は日本語の燃料価格表（御見積書）です。
画像の内容をMarkdown形式で正確に書き起こしてください。

## 重要な指示:

### テーブル構造:
- 必ずMarkdownテーブル形式で出力（| 列1 | 列2 | ... |）
- ヘッダー行とセパレーター行（|---|---|）を含めてください
- セルが空の場合も | | で区切りを維持してください

### 価格データ:
- 燃料価格は通常 70〜120 円/リットル の範囲です
- 小数点を含む数値（例：88.4, 87.9）を正確に読み取ってください
- 価格が0.1や1.5のような極端に小さい値になることはありません

### 品名（列ヘッダーまたは行）:
- HG = ハイオク（Hi-Octane）
- RG = レギュラー（Regular）
- KR = 灯油（Kerosene）
- GO = 軽油（Gas Oil）
- A重油 = Ａ重油（Heavy Oil A）
- LSA = ＬＳＡ（Low Sulfur A）

### 出荷地と期間:
- 出荷地名（例：AA出荷地、BB出荷地、CC出荷地）を正確に記載
- 日付期間（例：5/1~2, 5/3~7, 5/5~9）を正確に記載
- 年（例：2025年5月）を含めてください

### テーブル外テキスト:
- 会社名、FAX番号、タイトル（御見積書）、備考なども含めてください

Markdownのみ出力してください。説明は不要です。

Markdown:"""

# ──────────────────────────────────────────────
# LLM Extraction Prompt — extracts JSON from clean markdown
# ──────────────────────────────────────────────

LLM_EXTRACTION_PROMPT = """You are a data extraction system. Below is the Markdown representation of ONE PAGE from a Japanese fuel price PDF document.

DOCUMENT PAGE (Markdown format):
{markdown}

TASK: Extract ALL fuel price data from this page into structured JSON.

OUTPUT FORMAT (JSON only, no explanation):
{{
  "supplier": "supplier/sender company name or null if not found",
  "year": 2025,
  "items": [
    {{
      "location": "出荷地 name",
      "product_name": "full product name in Japanese",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 123.4
    }}
  ]
}}

RULES:
- Extract the supplier name (会社名, 商事, 株式会社) if visible
- Detect the year from text (e.g., "2025年5月")
- Products may appear as column headers (HG, RG, KR, GO, A重油, LSA) or row values
- Convert abbreviations to full Japanese names:
  HG → ハイオク, RG → レギュラー, KR → 灯油, GO → 軽油, A重油 → Ａ重油, LSA → ＬＳＡ
- Date ranges: "5/1~2" → period_from=2025-05-01, period_to=2025-05-02
- Each unique combination of (location × product × period) = ONE item
- Fuel prices are typically 70~120 yen/liter. If you see prices like 0.1 or 1.5, those are likely OCR errors
- "unit_price" must be a number (float), not string
- If no data found, return: {{"supplier": null, "year": 2025, "items": []}}
- Return ONLY valid JSON, no explanation

JSON output:"""


class Pattern3(BasePattern):
    """
    Pattern 3: VLM-powered fuel price extraction.

    Uses deepseek-ocr (or qwen3-vl) for high-quality OCR of page images,
    then uses text LLM to extract structured JSON data.
    Bypasses Docling entirely.
    """

    name = "pattern3"
    description = "VLM OCR + LLM extraction (handles any fuel price PDF)"

    # This pattern handles its own OCR — needs raw PDF bytes
    needs_raw_pdf = True

    def can_handle(self, pages_markdown: List[str]) -> bool:
        """Always returns False — this pattern is used explicitly via route."""
        return False

    def extract(self, pages_markdown: List[str]) -> Dict[str, Any]:
        """Not used — see extract_from_pdf_async."""
        return {"supplier": None, "items": [], "page_results": [], "flattened_pages": []}

    async def extract_from_pdf_async(
        self,
        pdf_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Full pipeline: PDF → Images → VLM OCR → LLM Extract → JSON.
        """
        from app.utils.pdf_handler import pdf_to_images
        from app.services.ollama_client import ollama_client
        from app.services.docling_vlm_service import sanitize_extracted_data
        from app.config import settings

        model_vlm = settings.model_deepseek_ocr   # deepseek-ocr:3b (OCR specialist)
        model_text = settings.model_text           # qwen2.5:3b for extraction


        # Step 1: PDF → page images
        print(f"[Pattern3] Step 1: Converting PDF to images (DPI={settings.pdf_dpi})...")
        page_images = pdf_to_images(pdf_bytes)
        print(f"[Pattern3] Got {len(page_images)} page images")

        merged_supplier = None
        merged_items = []
        page_results = []
        flattened_pages = []

        for page_idx, (img_bytes, img_base64) in enumerate(page_images):
            page_no = page_idx + 1

            # Step 2: VLM OCR — image → clean markdown
            print(f"[Pattern3] Page {page_no}: VLM OCR with {model_vlm}...")
            try:
                clean_md = await ollama_client.generate_with_image(
                    model=model_vlm,
                    prompt=VLM_OCR_PROMPT,
                    image_base64=img_base64,
                )
            except Exception as e:
                print(f"[Pattern3] Page {page_no}: VLM OCR failed: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "items_count": 0,
                    "method": f"vlm:{model_vlm}",
                    "pattern": self.name,
                    "error": f"VLM OCR failed: {str(e)}",
                })
                continue

            if not clean_md:
                print(f"[Pattern3] Page {page_no}: VLM returned empty")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "items_count": 0,
                    "method": f"vlm:{model_vlm}",
                    "pattern": self.name,
                    "error": "Empty VLM response",
                })
                continue

            print(f"[Pattern3] Page {page_no}: VLM OCR done, {len(clean_md)} chars")
            flattened_pages.append((page_no, clean_md))

            # Step 3: LLM Extract — markdown → JSON
            print(f"[Pattern3] Page {page_no}: Extracting data with {model_text}...")
            prompt = LLM_EXTRACTION_PROMPT.format(markdown=clean_md)

            try:
                response = await ollama_client.generate_text(
                    model=model_text,
                    prompt=prompt,
                )
            except Exception as e:
                print(f"[Pattern3] Page {page_no}: LLM extraction failed: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "items_count": 0,
                    "method": f"llm:{model_text}",
                    "pattern": self.name,
                    "error": f"LLM extraction failed: {str(e)}",
                })
                continue

            if not response:
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "items_count": 0,
                    "method": f"llm:{model_text}",
                    "pattern": self.name,
                    "error": "Empty LLM response",
                })
                continue

            # Parse JSON
            json_data = _extract_json_from_response(response)
            if not json_data:
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "items_count": 0,
                    "method": f"llm:{model_text}",
                    "pattern": self.name,
                    "error": "No valid JSON in LLM response",
                    "raw_response": response[:300],
                })
                continue

            # Sanitize
            json_data = sanitize_extracted_data(json_data)

            # Merge
            if not merged_supplier and json_data.get("supplier"):
                merged_supplier = json_data["supplier"]

            items = json_data.get("items", [])
            merged_items.extend(items)
            print(f"[Pattern3] Page {page_no}: extracted {len(items)} items")

            page_results.append({
                "page": page_no,
                "success": True,
                "items_count": len(items),
                "method": f"vlm:{model_vlm}+llm:{model_text}",
                "pattern": self.name,
            })

        return {
            "supplier": merged_supplier,
            "items": merged_items,
            "page_results": page_results,
            "flattened_pages": flattened_pages,
        }


def _extract_json_from_response(response: str) -> Optional[dict]:
    """Extract JSON object from LLM response text."""
    import json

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
