#!/usr/bin/env python3
"""Prototype: PyMuPDF position-based table extraction."""
import sys
sys.stdout.reconfigure(line_buffering=True)
import fitz
import re
from collections import defaultdict

pdf_path = 'samples/input/test5.pdf'
doc = fitz.open(pdf_path)

for page_idx in range(len(doc)):
    page = doc[page_idx]
    print(f"\n{'='*60}")
    print(f"PAGE {page_idx + 1}")
    print(f"{'='*60}")
    
    # Get all words with bounding boxes
    # Each word: (x0, y0, x1, y1, "word", block_no, line_no, word_no)
    words = page.get_text("words")
    
    # Group words by Y coordinate (rows) with tolerance
    # Round Y to nearest 2 pixels to group words on same line
    ROW_TOLERANCE = 5
    rows_dict = defaultdict(list)
    
    for w in words:
        x0, y0, x1, y1, text, block_no, line_no, word_no = w
        # Use midpoint Y for grouping
        y_mid = (y0 + y1) / 2
        # Snap to nearest row
        row_key = round(y_mid / ROW_TOLERANCE) * ROW_TOLERANCE
        rows_dict[row_key].append({
            'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
            'text': text, 'y_mid': y_mid
        })
    
    # Sort rows by Y, then words within each row by X
    for y_key in sorted(rows_dict.keys()):
        row_words = sorted(rows_dict[y_key], key=lambda w: w['x0'])
        texts = [w['text'] for w in row_words]
        line = ' | '.join(texts)
        
        # Only show rows that contain decimal numbers (table data)
        if re.search(r'\d+\.\d+', line):
            x_positions = [f"{w['x0']:.0f}" for w in row_words]
            print(f"  Y={y_key:>6.0f}: {line}")
            print(f"          X: {', '.join(x_positions)}")

doc.close()
