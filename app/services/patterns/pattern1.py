"""
OCR AI - Pattern 1: Fuel Price Table

Handles PDF documents with fuel price tables that have multi-column
date headers (e.g., 5/1-2, 5/3-7, 5/8-9).

The pattern:
1. Detects tables with 出荷地/適用日 headers and date columns
2. Flattens multi-column tables into flat format
3. Directly parses flat tables into JSON items (no LLM needed)

Used for: test1.pdf and similar fuel price quote documents.
"""

import re
from typing import List, Tuple, Optional, Dict, Any

from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

# Date pattern: matches "5/1-2", "5/3-7", "12/1-15", etc.
DATE_COL_PATTERN = re.compile(r'^\d{1,2}/\d{1,2}(?:-\d{1,2})?$')

# Header keywords for the first two columns
HEADER_KEYWORDS = {'出荷地', '適用日', '品名'}

# Year in text: "2025年"
YEAR_PATTERN = re.compile(r'(20\d{2})\s*年')

# Company-related keywords for supplier detection
COMPANY_KEYWORDS = ['株式会社', '商事', '石油', '有限会社', '合同会社']


# ──────────────────────────────────────────────
# Table parsing helpers
# ──────────────────────────────────────────────

def _parse_table_row(line: str) -> List[str]:
    """Parse a markdown table row into cells."""
    line = line.strip()
    if not line.startswith('|'):
        return []
    cells = [c.strip() for c in line.split('|')]
    if cells and cells[0] == '':
        cells = cells[1:]
    if cells and cells[-1] == '':
        cells = cells[:-1]
    return cells


def _is_separator_row(line: str) -> bool:
    """Check if line is a markdown table separator (|---|---|)."""
    stripped = line.strip()
    if not stripped.startswith('|') or not stripped.endswith('|'):
        return False
    cleaned = stripped.replace('|', '').replace('-', '').replace(':', '').replace(' ', '')
    return cleaned == '' and '-' in stripped


def _is_header_row(cells: List[str]) -> bool:
    """Check if this row is a header row (contains 出荷地 or 適用日)."""
    if not cells:
        return False
    c0 = cells[0].strip()
    c1 = cells[1].strip() if len(cells) > 1 else ""
    return any(c0.startswith(k) for k in HEADER_KEYWORDS) or \
           any(c1.startswith(k) for k in HEADER_KEYWORDS)


def _detect_date_columns(header_cells: List[str]) -> List[Tuple[int, str]]:
    """
    Find columns that match date patterns (e.g., 5/1-2, 5/3-7).
    Returns list of (column_index, date_string).
    """
    date_cols = []
    for i, cell in enumerate(header_cells):
        cell = cell.strip()
        if DATE_COL_PATTERN.match(cell):
            date_cols.append((i, cell))
    return date_cols


def _extract_tables_and_text(markdown: str) -> List[dict]:
    """
    Split markdown into blocks: table blocks and text blocks.
    Returns list of {'type': 'table'|'text', 'content': ...}
    """
    lines = markdown.split('\n')
    blocks = []
    current_table_lines = []
    current_text_lines = []

    for line in lines:
        stripped = line.strip()
        is_table_line = stripped.startswith('|') and '|' in stripped[1:]

        if is_table_line:
            if current_text_lines:
                blocks.append({
                    'type': 'text',
                    'content': '\n'.join(current_text_lines),
                })
                current_text_lines = []
            current_table_lines.append(line)
        else:
            if current_table_lines:
                blocks.append({
                    'type': 'table',
                    'lines': current_table_lines[:],
                })
                current_table_lines = []
            current_text_lines.append(line)

    if current_table_lines:
        blocks.append({'type': 'table', 'lines': current_table_lines[:]})
    if current_text_lines:
        blocks.append({'type': 'text', 'content': '\n'.join(current_text_lines)})

    return blocks


def _flatten_table(table_lines: List[str]) -> str:
    """
    Flatten a multi-date-column table into a simple flat table.

    Handles:
    - Repeated header rows (sub-table separators)
    - Empty location cells (carry forward from previous)
    - Empty price cells (skip)
    - Extra trailing empty columns (strip)
    - Split location/product across rows (OCR quirk)
    """
    rows = []
    for line in table_lines:
        if _is_separator_row(line):
            continue
        cells = _parse_table_row(line)
        if cells:
            rows.append(cells)

    if not rows:
        return '\n'.join(table_lines)

    # Find the first header row to detect date columns
    date_cols = []
    for row in rows:
        if _is_header_row(row):
            date_cols = _detect_date_columns(row)
            if date_cols:
                break

    if not date_cols:
        return '\n'.join(table_lines)

    # First pass: collect data rows with location/product carry-forward
    data_rows = []
    current_location = ""

    for row in rows:
        if _is_header_row(row):
            continue

        location = row[0].strip() if len(row) > 0 else ""
        product = row[1].strip() if len(row) > 1 else ""

        if location:
            current_location = location

        prices = {}
        for col_idx, date_str in date_cols:
            price = row[col_idx].strip() if col_idx < len(row) else ""
            if price and price != '-':
                try:
                    float(price.replace(',', ''))
                    prices[date_str] = price
                except ValueError:
                    pass

        if product or prices:
            data_rows.append({
                'location': current_location,
                'product': product,
                'prices': prices,
            })

    # Second pass: resolve rows with prices but no product
    flat_rows = []
    i = 0
    while i < len(data_rows):
        dr = data_rows[i]

        if dr['product'] and dr['prices']:
            for date_str, price in dr['prices'].items():
                flat_rows.append((dr['location'], dr['product'], date_str, price))
        elif not dr['product'] and dr['prices']:
            product = None
            if i + 1 < len(data_rows) and data_rows[i + 1]['product']:
                product = data_rows[i + 1]['product']
            elif i > 0 and data_rows[i - 1]['product']:
                product = data_rows[i - 1]['product']

            if product:
                for date_str, price in dr['prices'].items():
                    flat_rows.append((dr['location'], product, date_str, price))

        i += 1

    if not flat_rows:
        return '\n'.join(table_lines)

    output_lines = [
        "| 出荷地 | 品名 | 期間 | 単価 |",
        "|-------|-----|------|------|",
    ]
    for loc, prod, period, price in flat_rows:
        output_lines.append(f"| {loc} | {prod} | {period} | {price} |")

    return '\n'.join(output_lines)


def _flatten_markdown(markdown: str) -> str:
    """
    Pre-process markdown: find multi-column date tables and flatten them.
    Non-table text is preserved as-is.
    """
    blocks = _extract_tables_and_text(markdown)

    result_parts = []
    for block in blocks:
        if block['type'] == 'text':
            result_parts.append(block['content'])
        elif block['type'] == 'table':
            flattened = _flatten_table(block['lines'])
            result_parts.append(flattened)

    return '\n'.join(result_parts)


# ──────────────────────────────────────────────
# Period / metadata helpers
# ──────────────────────────────────────────────

def _parse_period(period_str: str, year: int) -> Tuple[str, str]:
    """
    Convert period string like "5/1-2" to (period_from, period_to) in YYYY-MM-DD.
    """
    period_str = period_str.strip()
    m = re.match(r'^(\d{1,2})/(\d{1,2})(?:-(\d{1,2}))?$', period_str)
    if not m:
        return (period_str, period_str)

    month = int(m.group(1))
    day_from = int(m.group(2))
    day_to = int(m.group(3)) if m.group(3) else day_from

    return (
        f"{year}-{month:02d}-{day_from:02d}",
        f"{year}-{month:02d}-{day_to:02d}",
    )


def _extract_metadata(all_text: str) -> dict:
    """
    Extract supplier name and year from non-table text.
    Returns {"supplier": str or None, "year": int}
    """
    year_match = YEAR_PATTERN.search(all_text)
    year = int(year_match.group(1)) if year_match else 2025

    supplier = None
    for line in all_text.split('\n'):
        line = line.strip()
        if not line or line.startswith('|') or line.startswith('#'):
            continue
        if any(kw in line for kw in COMPANY_KEYWORDS):
            supplier = line
            break

    return {"supplier": supplier, "year": year}


def _parse_flat_table_to_items(flat_markdown: str, year: int) -> List[dict]:
    """
    Parse a flattened markdown table directly into JSON items.
    No LLM needed — pure string parsing.
    """
    items = []
    for line in flat_markdown.split('\n'):
        line = line.strip()
        if not line.startswith('|'):
            continue

        cells = _parse_table_row(line)
        if len(cells) < 4:
            continue

        location = cells[0].strip()
        product = cells[1].strip()
        period = cells[2].strip()
        price_str = cells[3].strip()

        # Skip header/separator rows
        if location in ('出荷地', '') and product in ('品名', ''):
            continue
        if not price_str or '---' in price_str:
            continue
        if location in HEADER_KEYWORDS or product in HEADER_KEYWORDS:
            continue

        try:
            price = float(price_str.replace(',', ''))
        except ValueError:
            continue

        period_from, period_to = _parse_period(period, year)

        items.append({
            "location": location,
            "product_name": product,
            "period_from": period_from,
            "period_to": period_to,
            "unit_price": price,
        })

    return items


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern1(BasePattern):
    """
    Pattern 1: Fuel price tables with multi-column date headers.

    Detects tables with 出荷地/適用日 headers and date columns (5/1-2, etc.)
    Flattens them and extracts items directly without LLM.
    """

    name = "pattern1"
    description = "Fuel price quote with multi-column date tables (出荷地/適用日)"

    def can_handle(self, pages_markdown: List[str]) -> bool:
        """
        Check if any page contains a table with 出荷地/適用日 header
        AND date columns.
        """
        for page_md in pages_markdown:
            for line in page_md.split('\n'):
                stripped = line.strip()
                if not stripped.startswith('|'):
                    continue
                if _is_separator_row(stripped):
                    continue

                cells = _parse_table_row(stripped)
                if _is_header_row(cells):
                    date_cols = _detect_date_columns(cells)
                    if date_cols:
                        return True
        return False

    def extract(
        self,
        pages_markdown: List[str],
    ) -> Dict[str, Any]:
        """
        Extract fuel price data from all pages.

        1. Detect year/supplier from text
        2. Flatten tables per page
        3. Parse flat tables directly into items
        """
        # Combine all text for metadata extraction
        all_text = '\n'.join(pages_markdown)
        meta = _extract_metadata(all_text)
        year = meta["year"]
        supplier = meta["supplier"]

        all_items = []
        page_results = []
        flattened_pages = []

        for page_idx, page_md in enumerate(pages_markdown):
            page_no = page_idx + 1

            # Flatten multi-column tables
            flat_md = _flatten_markdown(page_md)
            flattened_pages.append((page_no, flat_md))

            # Direct parse
            page_items = _parse_flat_table_to_items(flat_md, year=year)

            if page_items:
                all_items.extend(page_items)
                page_results.append({
                    "page": page_no,
                    "success": True,
                    "items_count": len(page_items),
                    "method": "direct_parse",
                    "pattern": self.name,
                })
            else:
                page_results.append({
                    "page": page_no,
                    "success": True,
                    "items_count": 0,
                    "method": "direct_parse",
                    "pattern": self.name,
                    "note": "No price data on this page",
                })

        return {
            "supplier": supplier,
            "items": all_items,
            "page_results": page_results,
            "flattened_pages": flattened_pages,
        }
