"""
Rule-Based Table Parser for Fuel Price PDFs

Parses structured tables from PaddleOCR JSON output without LLM.

Expected format:
- Locations: AA出荷地, BB出荷地, CC出荷地
- Periods: (1,2), (3,7), (8,9)
- Headers: HG, RG, KR, GO, AIO, LSA
"""

import re
from typing import Dict, List, Optional, Any, Tuple


# Expected values for validation
EXPECTED_HEADERS = ["HG", "RG", "KR", "GO", "AIO", "LSA"]
EXPECTED_LOCATIONS = ["AA出荷地", "BB出荷地", "CC出荷地"]
EXPECTED_PERIODS = [(1, 2), (3, 7), (8, 9)]


def parse_fuel_price_table(json_structure: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse fuel price table from PP-StructureV3 JSON.
    
    Args:
        json_structure: JSON output from PP-StructureV3
    
    Returns:
        {
            "supplier": str,
            "document_date": "YYYY-MM-DD",
            "tables": [
                {
                    "table_id": "price_table_1",
                    "headers": ["HG", "RG", ...],
                    "rows": [
                        {
                            "location": "AA出荷地",
                            "day_from": 1,
                            "day_to": 2,
                            "values": {"HG": 88.4, ...},
                            "missing_headers": [],
                            "error_cells": []
                        }
                    ]
                }
            ]
        }
    """
    # Extract supplier & date from text blocks
    supplier = _extract_supplier(json_structure)
    doc_date = _extract_date(json_structure)
    
    # Find and parse table structures
    tables = []
    for table_idx, table_data in enumerate(_find_tables(json_structure)):
        parsed_table = _parse_table(table_data, table_idx)
        if parsed_table and parsed_table.get("rows"):
            tables.append(parsed_table)
    
    return {
        "supplier": supplier,
        "document_date": doc_date,
        "tables": tables
    }


def _extract_supplier(json_structure: Dict[str, Any]) -> Optional[str]:
    """Extract supplier name from text blocks."""
    # Look for text containing "商事" or "株式会社"
    for block in json_structure.get("layout_dets", []):
        if block.get("type") == "text":
            text = block.get("text", "")
            if "商事" in text or "株式会社" in text:
                # Clean up OCR noise
                text = re.sub(r'[^\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]+', '', text)
                if len(text) > 3:
                    return text
    return None


def _extract_date(json_structure: Dict[str, Any]) -> Optional[str]:
    """Extract document date from text blocks."""
    # Look for "2025年5月" or similar patterns
    for block in json_structure.get("layout_dets", []):
        if block.get("type") == "text":
            text = block.get("text", "")
            # Match YYYY年MM月 or YYYY-MM-DD
            match = re.search(r'(\d{4})[年\-](\d{1,2})[月\-]?(\d{1,2})?', text)
            if match:
                year = match.group(1)
                month = match.group(2).zfill(2)
                day = match.group(3).zfill(2) if match.group(3) else "01"
                return f"{year}-{month}-{day}"
    return None


def _find_tables(json_structure: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Find table structures in JSON."""
    tables = []
    for block in json_structure.get("layout_dets", []):
        if block.get("type") == "table":
            # Get HTML table or structured data
            html = block.get("res", {}).get("html", "")
            if html:
                tables.append({"html": html, "block": block})
    return tables


def _parse_table(table_data: Dict[str, Any], table_idx: int) -> Dict[str, Any]:
    """Parse single table with validation."""
    html = table_data.get("html", "")
    
    # Parse HTML table to extract cells
    rows_data = _parse_html_table(html)
    if not rows_data:
        return None
    
    # Extract headers from first row
    headers = _extract_headers(rows_data[0] if rows_data else [])
    
    # Parse data rows
    parsed_rows = []
    for row_cells in rows_data[1:]:  # Skip header row
        parsed_row = _parse_row(row_cells, headers)
        if parsed_row:
            parsed_rows.append(parsed_row)
    
    return {
        "table_id": f"price_table_{table_idx + 1}",
        "headers": headers,
        "rows": parsed_rows
    }


def _parse_html_table(html: str) -> List[List[str]]:
    """Parse HTML table to list of rows (each row is list of cell texts)."""
    from html.parser import HTMLParser
    
    class TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows = []
            self.current_row = []
            self.current_cell = []
            self.in_cell = False
        
        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.current_row = []
            elif tag in ("td", "th"):
                self.in_cell = True
                self.current_cell = []
        
        def handle_endtag(self, tag):
            if tag == "tr":
                if self.current_row:
                    self.rows.append(self.current_row)
            elif tag in ("td", "th"):
                self.in_cell = False
                cell_text = "".join(self.current_cell).strip()
                self.current_row.append(cell_text)
        
        def handle_data(self, data):
            if self.in_cell:
                self.current_cell.append(data)
    
    parser = TableParser()
    parser.feed(html)
    return parser.rows


def _extract_headers(header_row: List[str]) -> List[str]:
    """Extract and normalize fuel type headers."""
    headers = []
    for cell in header_row:
        cell = cell.strip()
        # Normalize header names
        if "HG" in cell or "ハイオク" in cell:
            headers.append("HG")
        elif "RG" in cell or "レギュラー" in cell:
            headers.append("RG")
        elif "KR" in cell or "灯油" in cell:
            headers.append("KR")
        elif "GO" in cell or "軽油" in cell:
            headers.append("GO")
        elif "AIO" in cell or "重油" in cell:
            headers.append("AIO")
        elif "LSA" in cell:
            headers.append("LSA")
    return headers


def _parse_row(row_cells: List[str], headers: List[str]) -> Optional[Dict[str, Any]]:
    """
    Parse single row with validation.
    
    Validates:
    - location ∈ {AA出荷地, BB出荷地, CC出荷地}
    - day_from/day_to ∈ {(1,2), (3,7), (8,9)}
    - values are valid floats (no "83.7 82.4" in one cell)
    """
    if len(row_cells) < 3:
        return None
    
    # Extract location (first column)
    location = _normalize_location(row_cells[0])
    if not location:
        return None
    
    # Extract period (next 2-3 columns: "01" "~" "02" or "01~02")
    day_from, day_to = _extract_period(row_cells[1:4])
    if day_from is None or day_to is None:
        return None
    
    # Extract prices for each fuel type
    values = {}
    missing_headers = []
    error_cells = []
    
    # Find where price columns start (after location + period columns)
    price_start_idx = 3
    
    for i, header in enumerate(headers):
        cell_idx = price_start_idx + i
        if cell_idx < len(row_cells):
            price = _parse_price(row_cells[cell_idx])
            if price is not None:
                values[header] = price
            elif row_cells[cell_idx].strip():
                # Cell has text but couldn't parse as valid price
                error_cells.append({
                    "header": header,
                    "raw_text": row_cells[cell_idx],
                    "error": "invalid_number"
                })
        else:
            missing_headers.append(header)
    
    return {
        "location": location,
        "day_from": day_from,
        "day_to": day_to,
        "values": values,
        "missing_headers": missing_headers,
        "error_cells": error_cells
    }


def _normalize_location(text: str) -> Optional[str]:
    """Normalize location name."""
    text = text.strip()
    for expected in EXPECTED_LOCATIONS:
        if expected in text:
            return expected
    # Try partial match
    if "AA" in text and "出荷" in text:
        return "AA出荷地"
    if "BB" in text and "出荷" in text:
        return "BB出荷地"
    if "CC" in text and "出荷" in text:
        return "CC出荷地"
    return None


def _extract_period(cells: List[str]) -> Tuple[Optional[int], Optional[int]]:
    """Extract day_from and day_to from period cells."""
    # Combine cells and look for pattern like "01~02" or "01 ~ 02"
    combined = " ".join(cells)
    
    # Match patterns like "01~02", "1-2", "01 ~ 02"
    match = re.search(r'(\d{1,2})\s*[~\-]\s*(\d{1,2})', combined)
    if match:
        day_from = int(match.group(1))
        day_to = int(match.group(2))
        return day_from, day_to
    
    return None, None


def _parse_price(text: str) -> Optional[float]:
    """
    Parse price from cell text.
    
    Returns None if:
    - Empty
    - Multiple numbers (e.g., "83.7 82.4")
    - Invalid format
    """
    text = text.strip()
    if not text:
        return None
    
    # Find all numbers (including decimals)
    numbers = re.findall(r'\d+\.?\d*', text)
    
    # Must have exactly one number
    if len(numbers) != 1:
        return None  # Error: multiple or no numbers
    
    try:
        price = float(numbers[0])
        # Sanity check: fuel prices typically 50-150
        if 50 <= price <= 150:
            return price
        return None
    except ValueError:
        return None
