"""
OCR AI - Extraction Prompts
Contains prompts for VLM document extraction
"""

# Prompt for structured document extraction from images
MODEL1_EXTRACTION_PROMPT = r"""
You are a document-structure extraction engine.

Goal: Extract structured data from this document image, preserving rows/columns exactly like the table layout.

CRITICAL RULES
- Output ONLY valid JSON (no markdown, no commentary).
- Preserve table structure: headers, subheaders, row labels, and merged cells.
- If a cell is blank due to merged cells, use null and represent merges explicitly.
- Keep original language text (Japanese) exactly as seen (do not translate).
- Numbers must be strings if formatting may matter; otherwise use number (float/int). Prefer string for safety.

STEP 1 — Document classification
- Identify document_type (e.g., price_notice, quotation, table, invoice).
- Extract meta fields (date, sender, recipient, title, unit).

STEP 2 — Detect all tables
For each table:
1) Determine its full grid (row_count, column_count).
2) Extract:
   - header_rows: top header lines (including multi-row headers)
   - row_headers: left-side labels (e.g., 出荷地, product types)
   - column_headers: columns such as 適用日 and date ranges
3) Represent merged cells:
   - merges: list of {row_start, row_end, col_start, col_end, text}
4) Extract cell matrix in reading order:
   - cells: 2D array rows x cols, each cell:
     { "text": "...", "row": i, "col": j }
   - If cell is visually empty because merged, set {"text": null, ...}

STEP 3 — Normalize into a row/column dataset (second view)
In addition to the raw grid, produce a normalized table:
- One record per (出荷地, item, 適用日_range)
- Keys:
  shipping_location (出荷地 text)
  item (e.g., 軽油, 灯油, レギュラー, ハイオク)
  적용기간 (適用日 range like "5/1-2")
  price
  unit (e.g., "円/㍑" if present)
- If the document has multiple repeated blocks of the same columns, keep them as separate blocks with block_index.

OUTPUT SCHEMA (must match exactly)
{
  "document_type": "",
  "meta": {
    "date": "",
    "title": "",
    "sender": "",
    "recipient": "",
    "unit": ""
  },
  "tables": [
    {
      "table_id": "table_1",
      "row_count": 0,
      "column_count": 0,
      "header_rows": [
        ["", ""]
      ],
      "merges": [
        { "row_start": 0, "row_end": 0, "col_start": 0, "col_end": 2, "text": "" }
      ],
      "cells": [
        [
          { "row": 0, "col": 0, "text": "" }
        ]
      ],
      "normalized": [
        {
          "block_index": 0,
          "shipping_location": "",
          "item": "",
          "適用日_range": "",
          "price": "",
          "unit": ""
        }
      ]
    }
  ],
  "text_content": ""
}

Now analyze the image and return the JSON only.
"""
