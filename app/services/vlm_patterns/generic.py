"""
OCR AI - VLM Generic Pattern

Default VLM-only pattern for table extraction.
Pipeline: PDF → Images (400 DPI) → qwen2.5vl:7b → JSON

No PyMuPDF. No cross-checking. Pure VLM extraction.
"""

import base64
import json
import re
from typing import Dict, Any, List, Optional

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.vlm_patterns.base import BaseVLMPattern


# ──────────────────────────────────────────────
# Prompt for VLM
# ──────────────────────────────────────────────

VLM_PROMPT = """あなたはOCRと表データ抽出の専門AIです。
この画像を分析して、すべてのテーブルデータを抽出してください。

重要な区別:
- supplier = 見積書を**発行した会社**（右上に記載、押印あり）
- recipient = 見積書の**宛先**（「御中」「様」が付く、ページ上部に記載）
- この2つを絶対に混同しないでください

以下のJSON形式で返してください:

{
  "supplier": "発行元の会社名",
  "document_date": "書類の日付（YYYY-MM-DD形式）",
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
2. 数値はそのまま文字列として保持してください（例: "96.1"）
3. 空のセルは空文字列 "" にしてください
4. テーブルが見つからない場合は "tables": [] を返してください
5. 行を省略・結合しない。全行を個別に出力
6. 令和→西暦変換（令和7年=2025年 → "2025-MM-DD"）
7. JSONのみ返してください。説明は不要です"""


# ──────────────────────────────────────────────
# PDF → Images (uses PyMuPDF only for rendering, not text extraction)
# ──────────────────────────────────────────────

def _pdf_to_images(pdf_bytes: bytes, dpi: int = 400) -> List[bytes]:
    """Convert PDF bytes to list of PNG image bytes, one per page."""
    import fitz  # PyMuPDF — used ONLY for rendering, not text extraction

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
    """Extract JSON from VLM response, handling markdown code blocks and truncation."""
    if not response_text:
        return {}

    text = response_text.strip()

    # Remove markdown code block if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]  # Remove opening ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Try truncation recovery
    recovered = _recover_truncated_json(text)
    if recovered:
        return recovered

    return {}


def _recover_truncated_json(text: str) -> Optional[Dict]:
    """
    Recover truncated JSON by cutting back to the last complete item.

    Strategy: find the last '}' that successfully closes an object,
    trim to that point, then close any remaining open brackets.
    """
    start = text.find("{")
    if start == -1:
        return None

    json_text = text[start:]

    # Find the position of every '}' that's NOT inside a string
    closing_positions = []
    in_string = False
    escape_next = False

    for i, ch in enumerate(json_text):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '}':
            closing_positions.append(i)

    if not closing_positions:
        return None

    # Try from the last '}' backwards
    for cut_pos in reversed(closing_positions):
        candidate = json_text[:cut_pos + 1].rstrip()
        if candidate.endswith(","):
            candidate = candidate[:-1]

        # Count remaining open brackets
        stack = []
        in_str = False
        esc = False
        for ch in candidate:
            if esc:
                esc = False
                continue
            if ch == '\\' and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in ('{', '['):
                stack.append(ch)
            elif ch == '}' and stack and stack[-1] == '{':
                stack.pop()
            elif ch == ']' and stack and stack[-1] == '[':
                stack.pop()

        closing = ""
        for opener in reversed(stack):
            closing += "}" if opener == "{" else "]"

        try:
            result = json.loads(candidate + closing)
            print(f"[VLM/JSON] Recovered truncated JSON successfully")
            return result
        except json.JSONDecodeError:
            continue

    return None


# ──────────────────────────────────────────────
# Post-processing
# ──────────────────────────────────────────────

def _normalize_hyphens(result: Dict[str, Any]):
    """Replace '-' cell values with '' in table rows."""
    for table in result.get("tables", []):
        for row in table.get("rows", []):
            for i, val in enumerate(row):
                if val in ("-", "–", "―", "ー"):
                    row[i] = ""


def _fix_row_header_mismatch(result: Dict[str, Any]):
    """Trim or pad rows to match header count."""
    for table in result.get("tables", []):
        headers = table.get("headers", [])
        if not headers:
            continue
        num_cols = len(headers)
        for i, row in enumerate(table.get("rows", [])):
            if len(row) > num_cols:
                table["rows"][i] = row[:num_cols]
            elif len(row) < num_cols:
                table["rows"][i] = row + [""] * (num_cols - len(row))


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class VLMGenericPattern(BaseVLMPattern):
    """
    Generic VLM-only table extraction.

    Pipeline: PDF → Images (400 DPI) → qwen2.5vl:7b → JSON

    No PyMuPDF text extraction. No cross-checking.
    Pure VLM extraction with JSON truncation recovery.
    """

    name = "generic"
    description = "VLM-only extraction (PDF → Images → VLM → JSON)"

    async def extract(
        self,
        pdf_bytes: bytes,
        model: str = None,
    ) -> Dict[str, Any]:
        """
        VLM pipeline: PDF → Images → VLM → JSON
        """
        model = model or settings.model_qwen_vl
        print(f"[VLM/{self.name}] Starting VLM-only extraction with {model}...")

        # Step 1: PDF → Images
        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[VLM/{self.name}] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[VLM/{self.name}] PDF to image conversion failed: {e}")
            return {
                "supplier": None,
                "document_date": None,
                "tables": [],
                "page_results": [{
                    "page": 1,
                    "success": False,
                    "error": f"PDF conversion failed: {str(e)}",
                    "method": model,
                    "pattern": f"vlm_{self.name}"
                }]
            }

        # Step 2: Send each page to VLM
        all_tables = []
        supplier = None
        document_date = None
        page_results = []

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[VLM/{self.name}] Processing page {page_no}/{len(images)} with {model}...")

            try:
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                response = await ollama_client.generate_with_image(
                    model=model,
                    prompt=VLM_PROMPT,
                    image_base64=img_b64,
                    stream=True,
                    options={"num_predict": 8192}
                )

                if not response:
                    print(f"[VLM/{self.name}] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "VLM returned empty response",
                        "method": model,
                        "pattern": f"vlm_{self.name}"
                    })
                    continue

                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[VLM/{self.name}] Page {page_no}: Could not parse JSON")
                    print(f"[VLM/{self.name}] Raw response: {response[:500]}")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "Could not parse JSON from VLM response",
                        "raw_response": response[:1000],
                        "method": model,
                        "pattern": f"vlm_{self.name}"
                    })
                    continue

                # Extract metadata
                if not supplier and parsed.get("supplier"):
                    supplier = parsed["supplier"]
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                # Extract tables
                page_tables = parsed.get("tables", [])
                for t in page_tables:
                    t["page"] = page_no
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[VLM/{self.name}] Page {page_no}: "
                      f"{len(page_tables)} tables, {total_rows} rows")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": model,
                    "pattern": f"vlm_{self.name}"
                })

            except Exception as e:
                print(f"[VLM/{self.name}] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": str(e),
                    "method": model,
                    "pattern": f"vlm_{self.name}"
                })

        # Step 3: Post-processing
        result = {
            "supplier": supplier,
            "document_date": document_date,
            "tables": all_tables,
            "page_results": page_results
        }

        _normalize_hyphens(result)
        _fix_row_header_mismatch(result)

        total_rows = sum(len(t.get("rows", [])) for t in all_tables)
        print(f"[VLM/{self.name}] Done: {len(all_tables)} tables, "
              f"{total_rows} rows, supplier={supplier}, date={document_date}")

        return result
