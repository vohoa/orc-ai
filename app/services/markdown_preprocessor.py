"""
Markdown Table Pre-Processor

Flattens multi-column date tables from Docling into simple flat tables
before sending to LLM. This ensures all date columns are extracted,
not just the first one.

INPUT (multi-column):
| 出荷地 | 適用日 | 5/1-2 | 5/3-7 | 5/8-9 |
| ABCD  | 灯油  | 89.0  | 88.5  | 86.0  |

OUTPUT (flat):
| 出荷地 | 品名 | 期間 | 単価 |
|-------|-----|------|------|
| ABCD | 灯油 | 5/1-2 | 89.0 |
| ABCD | 灯油 | 5/3-7 | 88.5 |
| ABCD | 灯油 | 5/8-9 | 86.0 |
"""

import re
from typing import List, Tuple, Optional


# Date pattern: matches "5/1-2", "5/3-7", "12/1-15", etc.
DATE_COL_PATTERN = re.compile(r'^\d{1,2}/\d{1,2}(?:-\d{1,2})?$')

# Header keywords for the first two columns
HEADER_KEYWORDS = {'出荷地', '適用日', '品名'}


def _parse_table_row(line: str) -> List[str]:
    """Parse a markdown table row into cells."""
    line = line.strip()
    if not line.startswith('|'):
        return []
    # Split by | and strip whitespace, ignore first/last empty splits
    cells = [c.strip() for c in line.split('|')]
    # Remove empty first/last from leading/trailing |
    if cells and cells[0] == '':
        cells = cells[1:]
    if cells and cells[-1] == '':
        cells = cells[:-1]
    return cells


def _is_separator_row(line: str) -> bool:
    """Check if line is a markdown table separator (|---|---|)."""
    stripped = line.strip()
    # Must start and end with |, contain only |, -, :, spaces
    if not stripped.startswith('|') or not stripped.endswith('|'):
        return False
    # Remove all valid separator chars — if anything remains, it's not a separator
    cleaned = stripped.replace('|', '').replace('-', '').replace(':', '').replace(' ', '')
    # Must have at least some dashes to be a separator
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
            # Flush text block
            if current_text_lines:
                blocks.append({
                    'type': 'text',
                    'content': '\n'.join(current_text_lines),
                })
                current_text_lines = []
            current_table_lines.append(line)
        else:
            # Flush table block
            if current_table_lines:
                blocks.append({
                    'type': 'table',
                    'lines': current_table_lines[:],
                })
                current_table_lines = []
            current_text_lines.append(line)

    # Flush remaining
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
    # Parse all rows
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

    # If no date columns found, return table as-is (not a multi-date table)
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

        # Update current location
        if location:
            current_location = location

        # Collect all prices from date columns
        prices = {}
        for col_idx, date_str in date_cols:
            price = row[col_idx].strip() if col_idx < len(row) else ""
            if price and price != '-':
                try:
                    float(price.replace(',', ''))
                    prices[date_str] = price
                except ValueError:
                    pass

        # Store this row's data (even if product is empty — we'll resolve later)
        if product or prices:
            data_rows.append({
                'location': current_location,
                'product': product,
                'prices': prices,
            })

    # Second pass: resolve rows with prices but no product
    # by merging them with adjacent rows that have the same location
    flat_rows = []
    i = 0
    while i < len(data_rows):
        dr = data_rows[i]

        if dr['product'] and dr['prices']:
            # Normal row: has both product and prices
            for date_str, price in dr['prices'].items():
                flat_rows.append((dr['location'], dr['product'], date_str, price))
        elif not dr['product'] and dr['prices']:
            # Row has prices but no product (OCR split row)
            # Look at adjacent rows to find the matching product
            # Check next row first (more common: location row before product row)
            product = None
            if i + 1 < len(data_rows) and data_rows[i + 1]['product']:
                product = data_rows[i + 1]['product']
            elif i > 0 and data_rows[i - 1]['product']:
                product = data_rows[i - 1]['product']

            if product:
                for date_str, price in dr['prices'].items():
                    flat_rows.append((dr['location'], product, date_str, price))
        elif dr['product'] and not dr['prices']:
            # Row has product but no prices — skip (empty price row)
            pass

        i += 1

    if not flat_rows:
        return '\n'.join(table_lines)

    # Build flat markdown table
    output_lines = [
        "| 出荷地 | 品名 | 期間 | 単価 |",
        "|-------|-----|------|------|",
    ]
    for loc, prod, period, price in flat_rows:
        output_lines.append(f"| {loc} | {prod} | {period} | {price} |")

    return '\n'.join(output_lines)


def flatten_markdown_tables(markdown: str) -> str:
    """
    Pre-process markdown: find multi-column date tables and flatten them.

    Non-table text is preserved as-is.

    Args:
        markdown: Raw markdown string (one page)

    Returns:
        Processed markdown with flat tables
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
# Direct Table → JSON Parser (no LLM needed)
# ──────────────────────────────────────────────

# Pattern to find year in text: "2025年" or "YYYY年M月" etc.
YEAR_PATTERN = re.compile(r'(20\d{2})\s*年')
# Pattern to find date like "2025年5月7日"
FULL_DATE_PATTERN = re.compile(r'(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日')


def _parse_period(period_str: str, year: int) -> Tuple[str, str]:
    """
    Convert period string like "5/1-2" to (period_from, period_to) in YYYY-MM-DD.

    Examples:
        "5/1-2"  → ("2025-05-01", "2025-05-02")
        "5/3-7"  → ("2025-05-03", "2025-05-07")
        "12/1-15" → ("2025-12-01", "2025-12-15")
        "5/1"    → ("2025-05-01", "2025-05-01")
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


def extract_metadata_from_text(markdown: str) -> dict:
    """
    Extract supplier name and year from non-table text in the markdown.

    Returns:
        {"supplier": str or None, "year": int}
    """
    # Extract year
    year_match = YEAR_PATTERN.search(markdown)
    year = int(year_match.group(1)) if year_match else 2025  # fallback

    # Extract supplier: look for patterns like "○○ 株式会社" or "△△ 商事"
    supplier = None
    lines = markdown.split('\n')
    for line in lines:
        line = line.strip()
        # Skip table lines, headers, empty lines
        if not line or line.startswith('|') or line.startswith('#'):
            continue
        # Look for company-related keywords
        if any(kw in line for kw in ['株式会社', '商事', '石油', '有限会社', '合同会社']):
            # Take the first match as supplier
            if not supplier:
                supplier = line
                break

    return {"supplier": supplier, "year": year}


def parse_flat_table_to_items(
    flat_markdown: str,
    year: Optional[int] = None,
) -> List[dict]:
    """
    Parse a flattened markdown table directly into JSON items.
    No LLM needed — pure string parsing.

    The flat table format is:
    | 出荷地 | 品名 | 期間 | 単価 |
    |-------|-----|------|------|
    | ABCD | 灯油 | 5/1-2 | 89.0 |

    Args:
        flat_markdown: Flattened markdown string (one page)
        year: Year for date conversion (default: detect from text or 2025)

    Returns:
        List of item dicts with location, product_name, period_from, period_to, unit_price
    """
    if year is None:
        meta = extract_metadata_from_text(flat_markdown)
        year = meta["year"]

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

        # Skip header keywords
        if location in HEADER_KEYWORDS or product in HEADER_KEYWORDS:
            continue

        # Parse price
        try:
            price = float(price_str.replace(',', ''))
        except ValueError:
            continue

        # Parse period
        period_from, period_to = _parse_period(period, year)

        items.append({
            "location": location,
            "product_name": product,
            "period_from": period_from,
            "period_to": period_to,
            "unit_price": price,
        })

    return items
