#!/usr/bin/env python3
"""
Test cross-check: Load existing VLM JSON + run PyMuPDF cross-check + row injection.
No VLM API calls needed.
"""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, '.')
import json
import copy

from app.services.patterns.pattern5 import (
    _extract_reference_rows_pymupdf,
    _cross_check_with_rows,
    _inject_missing_rows,
)

# Load existing VLM output
print("Loading existing VLM output from reports/pattern5_test5.json...")
with open('reports/pattern5_test5.json') as f:
    vlm_result = json.load(f)

# Remove old corrections
vlm_result.pop('corrections', None)

# Load PDF for PyMuPDF
print("Extracting reference rows via PyMuPDF...")
with open('samples/input/test5.pdf', 'rb') as f:
    pdf_bytes = f.read()

ref_rows = _extract_reference_rows_pymupdf(pdf_bytes)

# Show PyMuPDF reference rows
for page_no, rows in ref_rows.items():
    print(f"\n=== PyMuPDF Page {page_no}: {len(rows)} rows ===")
    for r in rows:
        print(f"  {r['location']}/{r['product']}: {r['numbers']}")

# Deep copy for testing
vlm_copy = copy.deepcopy(vlm_result)

print(f"\n{'='*60}")
print("Stage 3a: Number cross-check...")
print(f"{'='*60}")
corrections = _cross_check_with_rows(vlm_copy, ref_rows)
print(f"Number corrections: {len(corrections)}")

print(f"\n{'='*60}")
print("Stage 3b: Row injection...")
print(f"{'='*60}")
injections = _inject_missing_rows(vlm_copy, ref_rows)
print(f"Rows injected: {len(injections)}")

# Save corrected result
vlm_copy['corrections'] = corrections
vlm_copy['injections'] = injections
with open('reports/pattern5_test5_corrected.json', 'w', encoding='utf-8') as f:
    json.dump(vlm_copy, f, ensure_ascii=False, indent=2)
print(f"\nSaved to: reports/pattern5_test5_corrected.json")

# Final verification
print(f"\n{'='*60}")
print("FINAL VERIFICATION:")
print(f"{'='*60}")
for t in vlm_copy['tables']:
    p = t['page']
    print(f"\nPage {p}: {len(t['rows'])} rows")
    for row in t['rows']:
        loc, prod = row[0], row[1]
        vals = row[2:]
        
        # Check known errors
        if prod in ('軽油', 'LSA') and loc == '9号地':
            status = '✅' if row[4] == '87.00' else '❌'
            print(f"  {status} {loc}/{prod}: {vals} (5/8-5/9 should be 87.00)")
        elif loc == '四日市' and prod == 'AF':
            print(f"  ✅ {loc}/{prod} FOUND: {vals}")
        elif loc == '四日市' and prod == 'LSA':
            exp = ['85.30', '84.30', '80.80']
            status = '✅' if vals == exp else '❌'
            print(f"  {status} {loc}/{prod}: {vals} (expected {exp})")
        else:
            print(f"     {loc}/{prod}: {vals}")
