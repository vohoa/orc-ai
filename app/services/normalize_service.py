"""
OCR AI - Data Normalization Service
Uses AI to transform raw extracted data into clean, standardized format
"""
import json
from typing import Dict, Any, Optional

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.json_converter import extract_json_from_response


# Prompt to normalize fuel price data
NORMALIZE_FUEL_PRICE_PROMPT = """You are a data transformation specialist. Convert the extracted OCR data into a clean, standardized JSON format.

INPUT DATA:
{raw_data}

REQUIRED OUTPUT FORMAT:
{{
    "supplier": "Company name (nhà cung cấp)",
    "items": [
        {{
            "location": "Shipping location (出荷地)",
            "product_name": "Product name (ハイオク/レギュラー/灯油/軽油)",
            "period_from": "Start date in YYYY-MM-DD format",
            "period_to": "End date in YYYY-MM-DD format", 
            "unit_price": numeric_value (no currency symbol)
        }}
    ]
}}

INSTRUCTIONS:
1. Extract the supplier/company name from the document header
2. For each product at each location with each date range, create a separate item
3. Convert date formats like "5/1-2" to proper date range (period_from: "2025-05-01", period_to: "2025-05-02")
4. Use the year from the document date (e.g., "2025年5月7日" means year 2025)
5. Extract numeric prices only (remove 円 or other currency symbols)
6. Product names should be one of: ハイオク, レギュラー, 灯油, 軽油
7. If data is unclear or missing, skip that item
8. Output ONLY valid JSON, no explanation

IMPORTANT:
- Each row in the price table becomes multiple items (one per date range column)
- Combine location info with product info correctly
- Ensure all dates are in YYYY-MM-DD format

OUTPUT:"""


async def normalize_extracted_data(
    raw_result: Dict[str, Any],
    document_type: str = "fuel_price"
) -> Dict[str, Any]:
    """
    Normalize raw extracted data into clean format using AI
    
    Args:
        raw_result: Raw ProcessingResponse data
        document_type: Type of document for selecting appropriate prompt
        
    Returns:
        Normalized data in standardized format
    """
    # Extract relevant data from raw result
    pages_data = []
    
    if raw_result.get('data') and raw_result['data'].get('pages'):
        for page in raw_result['data']['pages']:
            # Collect all available data from the page
            page_info = {
                "page_number": page.get('page_number'),
                "raw_response": page.get('raw_response', ''),
                "extracted_data": page.get('extracted_data', {}),
                "tables": page.get('tables', []),
                "text_content": page.get('text_content', '')
            }
            pages_data.append(page_info)
    
    if not pages_data:
        return {
            "error": "No data to normalize",
            "normalized": None
        }
    
    # Prepare the data for normalization prompt
    raw_data_str = json.dumps(pages_data, ensure_ascii=False, indent=2)
    
    # Select prompt based on document type
    if document_type == "fuel_price":
        prompt = NORMALIZE_FUEL_PRICE_PROMPT.format(raw_data=raw_data_str)
    else:
        # Generic normalization prompt
        prompt = NORMALIZE_FUEL_PRICE_PROMPT.format(raw_data=raw_data_str)
    
    try:
        # Call text-only AI model to normalize (NOT VLM to avoid GGML errors)
        response = await ollama_client.generate_text(
            model=settings.model_text,
            prompt=prompt
        )
        
        if response:
            # Extract JSON from response
            normalized_data = extract_json_from_response(response)
            
            if normalized_data:
                return {
                    "success": True,
                    "normalized": normalized_data,
                    "raw_response": response
                }
            else:
                return {
                    "success": False,
                    "error": "Could not parse normalized JSON from AI response",
                    "raw_response": response
                }
        else:
            return {
                "success": False,
                "error": "No response from AI model"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"Normalization error: {str(e)}"
        }


async def normalize_from_file(
    json_file_path: str,
    document_type: str = "fuel_price"
) -> Dict[str, Any]:
    """
    Load raw result from JSON file and normalize it
    
    Args:
        json_file_path: Path to raw result JSON file
        document_type: Type of document
        
    Returns:
        Normalized data
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Handle both direct result and wrapped result format
        if 'result' in raw_data:
            result_data = raw_data['result']
        else:
            result_data = raw_data
            
        return await normalize_extracted_data(result_data, document_type)
        
    except FileNotFoundError:
        return {
            "success": False,
            "error": f"File not found: {json_file_path}"
        }
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "error": f"Invalid JSON file: {str(e)}"
        }
