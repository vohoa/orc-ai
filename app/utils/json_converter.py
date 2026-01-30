"""
OCR AI - JSON Converter Utility
Convert Markdown/text to structured JSON
"""
import json
import re
from typing import Dict, Any, Optional


def markdown_to_json(markdown_text: str) -> Dict[str, Any]:
    """
    Convert Markdown text to structured JSON
    
    Args:
        markdown_text: Markdown formatted text from OCR
        
    Returns:
        Structured JSON dictionary
    """
    result = {
        "raw_text": markdown_text,
        "tables": [],
        "sections": [],
        "metadata": {}
    }
    
    # Extract tables (simple markdown table parsing)
    table_pattern = r'\|(.+)\|'
    table_matches = re.findall(table_pattern, markdown_text)
    
    if table_matches:
        current_table = []
        for match in table_matches:
            # Skip separator lines
            if re.match(r'^[\s\-\|:]+$', match):
                continue
            cells = [cell.strip() for cell in match.split('|')]
            if cells:
                current_table.append(cells)
        
        if current_table:
            result["tables"].append({
                "headers": current_table[0] if current_table else [],
                "rows": current_table[1:] if len(current_table) > 1 else []
            })
    
    # Extract sections (headers)
    section_pattern = r'^(#{1,6})\s+(.+)$'
    sections = re.findall(section_pattern, markdown_text, re.MULTILINE)
    
    for hashes, title in sections:
        result["sections"].append({
            "level": len(hashes),
            "title": title.strip()
        })
    
    return result


def extract_json_from_response(response_text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON from AI response text
    
    Args:
        response_text: Raw response from AI model
        
    Returns:
        Parsed JSON dictionary or None
    """
    # Try to find JSON block in response
    json_patterns = [
        r'```json\s*([\s\S]*?)\s*```',  # ```json ... ```
        r'```\s*([\s\S]*?)\s*```',       # ``` ... ```
        r'\{[\s\S]*\}',                   # Raw JSON object
    ]
    
    for pattern in json_patterns:
        matches = re.findall(pattern, response_text)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
    
    # If no JSON found, try parsing entire response
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass
    
    return None


def clean_json_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean and normalize JSON response
    
    Args:
        data: Raw JSON data
        
    Returns:
        Cleaned JSON dictionary
    """
    def clean_value(v):
        if isinstance(v, str):
            return v.strip()
        elif isinstance(v, dict):
            return {k: clean_value(val) for k, val in v.items()}
        elif isinstance(v, list):
            return [clean_value(item) for item in v]
        return v
    
    return clean_value(data)
