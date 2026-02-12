#!/usr/bin/env python3
"""
Full accuracy review: compare pattern5_test5_corrected.json against PDF ground truth.
Uses PyMuPDF to extract exact text from PDF and compares cell-by-cell.
"""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, '.')
import json

from app.services.patterns.pattern5 import _extract_reference_rows_pymupdf

# Load corrected JSON
with open('reports/pattern5_test5_corrected.json') as f:
    result = json.load(f)

# Extract ground truth from PDF
with open('samples/input/test5.pdf', 'rb') as f:
    pdf_bytes = f.read()

ref_rows = _extract_reference_rows_pymupdf(pdf_bytes)

print("=" * 70)
print("FULL ACCURACY REVIEW: Corrected JSON vs PDF Ground Truth")
print("=" * 70)

total_cells = 0
correct_cells = 0
errors = []

for table in result['tables']:
    page = table['page']
    pdf_rows = ref_rows.get(page, [])
    headers = table.get('headers', [])
    
    print(f"\n{'─'*70}")
    print(f"Page {page}: {table['table_name']}")
    print(f"  Headers: {headers}")
    print(f"  JSON rows: {len(table['rows'])}, PDF rows: {len(pdf_rows)}")
    print(f"{'─'*70}")
    
    # Build lookup from PDF rows: (location, product) → numbers
    pdf_lookup = {}
    for r in pdf_rows:
        key = (r['location'], r['product'])
        pdf_lookup[key] = r['numbers']
    
    for row in table['rows']:
        loc = row[0]
        prod = row[1]
        json_values = row[2:]
        
        key = (loc, prod)
        pdf_values = pdf_lookup.get(key)
        
        if not pdf_values:
            print(f"  ⚠️  {loc}/{prod}: NOT FOUND in PDF reference")
            continue
        
        row_ok = True
        details = []
        for i, (jv, pv) in enumerate(zip(json_values, pdf_values)):
            total_cells += 1
            header = headers[i + 2] if i + 2 < len(headers) else f"col{i}"
            if jv == pv:
                correct_cells += 1
                details.append(f"{header}={jv} ✅")
            else:
                details.append(f"{header}={jv}≠{pv} ❌")
                errors.append({
                    'page': page,
                    'location': loc,
                    'product': prod,
                    'header': header,
                    'json': jv,
                    'pdf': pv
                })
                row_ok = False
        
        status = "✅" if row_ok else "❌"
        print(f"  {status} {loc}/{prod}: {', '.join(details)}")
    
    # Check for PDF rows not in JSON
    json_keys = set()
    for row in table['rows']:
        json_keys.add((row[0], row[1]))
    
    for key, vals in pdf_lookup.items():
        if key not in json_keys:
            print(f"  ⚠️  MISSING FROM JSON: {key[0]}/{key[1]}: {vals}")
            errors.append({
                'page': page,
                'location': key[0],
                'product': key[1],
                'header': 'ENTIRE ROW',
                'json': 'MISSING',
                'pdf': str(vals)
            })

# Summary
print(f"\n{'='*70}")
print(f"ACCURACY SUMMARY")
print(f"{'='*70}")
print(f"Total cells checked: {total_cells}")
print(f"Correct: {correct_cells}")
print(f"Accuracy: {correct_cells/total_cells*100:.1f}%")
print(f"Errors: {len(errors)}")

if errors:
    print(f"\nREMAINING ERRORS:")
    for e in errors:
        print(f"  P{e['page']} {e['location']}/{e['product']} [{e['header']}]: "
              f"JSON={e['json']} vs PDF={e['pdf']}")
else:
    print("\n🎉 PERFECT: All values match PDF ground truth!")
