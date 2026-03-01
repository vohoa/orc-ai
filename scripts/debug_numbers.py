#!/usr/bin/env python3
"""Debug: verify row-level matching from pdfplumber."""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, '.')

from app.services.patterns.pattern5 import _extract_reference_rows

with open('samples/input/test5.pdf', 'rb') as f:
    pdf_bytes = f.read()

rows = _extract_reference_rows(pdf_bytes)

for page_no, page_rows in rows.items():
    print(f'\n=== Page {page_no}: {len(page_rows)} rows ===')
    for r in page_rows:
        print(f"  {r['location']}/{r['product']}: {r['numbers']}")
