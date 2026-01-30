#!/usr/bin/env python3
"""
Script to normalize raw OCR result to clean format
Can be run locally without Docker
"""
import json
import sys
import os
import re
from datetime import datetime
from typing import Dict, Any, List

def extract_tables_from_pages(pages: List[Dict]) -> List[Dict]:
    """Extract table data from raw pages"""
    all_tables = []
    
    for page in pages:
        # Try to parse raw_response as JSON
        raw = page.get('raw_response', '')
        
        # Extract JSON block from markdown code block
        json_match = re.search(r'```json\s*([\s\S]*?)```', raw)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                all_tables.append(data)
            except json.JSONDecodeError:
                # Try to extract partial data
                pass
        
        # Also check parsed data
        if page.get('extracted_data'):
            all_tables.append({'extracted_data': page['extracted_data']})
            
    return all_tables


def normalize_fuel_prices(raw_result: Dict) -> Dict:
    """
    Normalize fuel price data from raw OCR result
    
    Output format:
    {
        "supplier": "Company name",
        "items": [
            {
                "location": "出荷地",
                "product_name": "ハイオク",
                "period_from": "2025-05-01",
                "period_to": "2025-05-02",
                "unit_price": 145.1
            }
        ]
    }
    """
    result = {
        "supplier": None,
        "items": []
    }
    
    # Get pages data
    if 'result' in raw_result:
        data = raw_result['result'].get('data', {})
    else:
        data = raw_result.get('data', {})
    
    pages = data.get('pages', [])
    
    if not pages:
        return result
    
    # Extract company/supplier from first page
    for page in pages:
        raw = page.get('raw_response', '')
        
        # Look for company patterns
        company_patterns = [
            r'"company[_name]*":\s*"([^"]+)"',
            r'"supplier":\s*"([^"]+)"',
            r'株式会社[^\n"]+',
        ]
        
        for pattern in company_patterns:
            match = re.search(pattern, raw)
            if match:
                result['supplier'] = match.group(1) if '(' in pattern else match.group(0)
                break
        
        if result['supplier']:
            break
    
    # Extract items from tables
    # This is a simplified extraction - real implementation would need more logic
    for page in pages:
        raw = page.get('raw_response', '')
        
        # Try to find JSON data
        json_match = re.search(r'```json\s*([\s\S]*?)```', raw)
        if json_match:
            try:
                # Fix incomplete JSON
                json_str = json_match.group(1)
                # Remove trailing incomplete content
                json_str = re.sub(r',\s*\]', ']', json_str)
                json_str = re.sub(r',\s*}', '}', json_str)
                
                page_data = json.loads(json_str)
                
                # Extract from extracted_data if available
                if 'extracted_data' in page_data:
                    ext = page_data['extracted_data']
                    if 'company' in ext or 'company_name' in ext:
                        result['supplier'] = ext.get('company') or ext.get('company_name')
                
            except json.JSONDecodeError:
                pass
    
    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python normalize_local.py <input_json> [output_json]")
        print("Example: python normalize_local.py reports/test1_20260130_040017.json")
        sys.exit(1)
    
    input_file = sys.argv[1]
    
    # Handle relative paths
    if not os.path.isabs(input_file):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(script_dir)
        input_file = os.path.join(project_dir, input_file)
    
    if not os.path.exists(input_file):
        print(f"Error: File not found: {input_file}")
        sys.exit(1)
    
    # Load raw data
    with open(input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    print(f"Loaded: {input_file}")
    print(f"Keys: {raw_data.keys()}")
    
    # Normalize
    normalized = normalize_fuel_prices(raw_data)
    
    # Output file
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    else:
        base = os.path.splitext(os.path.basename(input_file))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(os.path.dirname(input_file), f"{base}_normalized_{timestamp}.json")
    
    # Save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(normalized, f, indent=2, ensure_ascii=False)
    
    print(f"Saved: {output_file}")
    print(json.dumps(normalized, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
