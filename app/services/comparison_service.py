"""
OCR AI - Comparison Service
Compare results between Model 1 and Model 2
"""
import json
from typing import Dict, Any, List, Optional
from datetime import datetime

from app.api.schemas import ProcessingResponse, ProcessingStatus


def calculate_text_similarity(text1: str, text2: str) -> float:
    """
    Calculate simple text similarity between two strings
    
    Returns:
        Similarity score between 0 and 1
    """
    if not text1 or not text2:
        return 0.0
    
    # Simple word-based similarity
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    union = words1 | words2
    
    return len(intersection) / len(union)


def compare_json_structure(json1: Dict, json2: Dict) -> Dict[str, Any]:
    """
    Compare structure of two JSON objects
    
    Returns:
        Comparison metrics
    """
    def count_keys(obj, depth=0):
        if not isinstance(obj, dict):
            return 0
        count = len(obj)
        for v in obj.values():
            if isinstance(v, dict):
                count += count_keys(v, depth + 1)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        count += count_keys(item, depth + 1)
        return count
    
    keys1 = count_keys(json1)
    keys2 = count_keys(json2)
    
    return {
        "model1_keys": keys1,
        "model2_keys": keys2,
        "key_difference": abs(keys1 - keys2),
        "more_detailed": "model1" if keys1 > keys2 else "model2" if keys2 > keys1 else "equal"
    }


def generate_comparison_report(
    result1: ProcessingResponse,
    result2: ProcessingResponse,
    filename: str = None
) -> Dict[str, Any]:
    """
    Generate detailed comparison report between two model results
    
    Args:
        result1: Result from Model 1 (Qwen only)
        result2: Result from Model 2 (OCR + Qwen)
        filename: Original PDF filename
        
    Returns:
        Comparison report dictionary
    """
    report = {
        "report_generated": datetime.now().isoformat(),
        "input_file": filename,
        "summary": {
            "model1_success": result1.status == ProcessingStatus.SUCCESS,
            "model2_success": result2.status == ProcessingStatus.SUCCESS,
        },
        "timing": {},
        "quality": {},
        "recommendation": None
    }
    
    # Timing comparison
    time1 = result1.metadata.processing_time_seconds if result1.metadata else None
    time2 = result2.metadata.processing_time_seconds if result2.metadata else None
    
    report["timing"] = {
        "model1_seconds": time1,
        "model2_seconds": time2,
        "faster_model": None,
        "time_difference_seconds": None
    }
    
    if time1 and time2:
        if time1 < time2:
            report["timing"]["faster_model"] = "model1"
            report["timing"]["time_difference_seconds"] = round(time2 - time1, 2)
        else:
            report["timing"]["faster_model"] = "model2"
            report["timing"]["time_difference_seconds"] = round(time1 - time2, 2)
    
    # Quality comparison (if both succeeded)
    if result1.status == ProcessingStatus.SUCCESS and result2.status == ProcessingStatus.SUCCESS:
        data1 = result1.data or {}
        data2 = result2.data or {}
        
        # Compare JSON structure
        report["quality"]["structure_comparison"] = compare_json_structure(data1, data2)
        
        # Compare page counts
        pages1 = data1.get("total_pages", 0)
        pages2 = data2.get("total_pages", 0)
        report["quality"]["pages_processed"] = {
            "model1": pages1,
            "model2": pages2
        }
    
    # Generate recommendation
    if result1.status == ProcessingStatus.SUCCESS and result2.status != ProcessingStatus.SUCCESS:
        report["recommendation"] = "Use Model 1 (Qwen only) - Model 2 failed"
    elif result2.status == ProcessingStatus.SUCCESS and result1.status != ProcessingStatus.SUCCESS:
        report["recommendation"] = "Use Model 2 (OCR + Qwen) - Model 1 failed"
    elif time1 and time2:
        if time1 < time2 * 0.8:  # 20% faster
            report["recommendation"] = "Use Model 1 (Qwen only) - significantly faster"
        elif time2 < time1 * 0.8:
            report["recommendation"] = "Use Model 2 (OCR + Qwen) - significantly faster"
        else:
            report["recommendation"] = "Both models perform similarly - choose based on output quality"
    
    return report
