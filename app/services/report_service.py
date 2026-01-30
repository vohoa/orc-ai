"""
OCR AI - Report Service
Generate and save comparison reports
"""
import json
import os
from typing import Dict, Any
from datetime import datetime

from app.config import settings


def save_report(
    report: Dict[str, Any],
    filename: str = None
) -> str:
    """
    Save report to JSON file
    
    Args:
        report: Report dictionary
        filename: Base filename (without extension)
        
    Returns:
        Path to saved report
    """
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"comparison_report_{timestamp}"
    
    # Ensure reports directory exists
    os.makedirs(settings.reports_dir, exist_ok=True)
    
    # Save as JSON
    filepath = os.path.join(settings.reports_dir, f"{filename}.json")
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    
    return filepath


def generate_markdown_report(report: Dict[str, Any]) -> str:
    """
    Generate Markdown formatted report
    
    Args:
        report: Comparison report dictionary
        
    Returns:
        Markdown string
    """
    md = []
    md.append("# OCR AI - Comparison Report\n")
    md.append(f"**Generated:** {report.get('report_generated', 'N/A')}\n")
    md.append(f"**Input File:** {report.get('input_file', 'N/A')}\n")
    
    # Summary
    md.append("\n## Summary\n")
    summary = report.get('summary', {})
    md.append(f"- Model 1 Success: {'✅' if summary.get('model1_success') else '❌'}\n")
    md.append(f"- Model 2 Success: {'✅' if summary.get('model2_success') else '❌'}\n")
    
    # Timing
    md.append("\n## Timing Comparison\n")
    timing = report.get('timing', {})
    md.append(f"| Model | Processing Time |\n")
    md.append(f"|-------|----------------|\n")
    md.append(f"| Model 1 (Qwen) | {timing.get('model1_seconds', 'N/A')}s |\n")
    md.append(f"| Model 2 (OCR+Qwen) | {timing.get('model2_seconds', 'N/A')}s |\n")
    
    if timing.get('faster_model'):
        md.append(f"\n**Faster:** {timing['faster_model']} ")
        md.append(f"(by {timing.get('time_difference_seconds', 0)}s)\n")
    
    # Quality
    if 'quality' in report:
        md.append("\n## Quality Comparison\n")
        quality = report['quality']
        
        if 'structure_comparison' in quality:
            struct = quality['structure_comparison']
            md.append(f"- Model 1 JSON keys: {struct.get('model1_keys', 0)}\n")
            md.append(f"- Model 2 JSON keys: {struct.get('model2_keys', 0)}\n")
            md.append(f"- More detailed: {struct.get('more_detailed', 'N/A')}\n")
    
    # Recommendation
    if report.get('recommendation'):
        md.append(f"\n## Recommendation\n")
        md.append(f"**{report['recommendation']}**\n")
    
    return ''.join(md)


def save_markdown_report(
    report: Dict[str, Any],
    filename: str = None
) -> str:
    """
    Save report as Markdown file
    
    Args:
        report: Report dictionary
        filename: Base filename (without extension)
        
    Returns:
        Path to saved report
    """
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"comparison_report_{timestamp}"
    
    # Ensure reports directory exists
    os.makedirs(settings.reports_dir, exist_ok=True)
    
    # Generate and save Markdown
    md_content = generate_markdown_report(report)
    filepath = os.path.join(settings.reports_dir, f"{filename}.md")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    return filepath


def generate_processing_report_markdown(
    result: Dict[str, Any],
    model_name: str,
    input_file: str = None
) -> str:
    """
    Generate Markdown report for single model processing result
    
    Args:
        result: ProcessingResponse as dict
        model_name: Name of model used (e.g., "Model 1 (Qwen2.5-VL)")
        input_file: Original input filename
        
    Returns:
        Markdown formatted string
    """
    md = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    md.append(f"# OCR AI - Báo cáo xử lý\n")
    md.append(f"**Thời gian:** {timestamp}\n")
    md.append(f"**File đầu vào:** {input_file or 'N/A'}\n")
    md.append(f"**Model sử dụng:** {model_name}\n")
    
    # Status
    status = result.get('status', 'unknown')
    status_icon = "✅" if status == "success" else "❌"
    md.append(f"\n## Trạng thái: {status_icon} {status.upper()}\n")
    
    # Error if any
    if result.get('error'):
        md.append(f"\n### ⚠️ Lỗi\n")
        md.append(f"```\n{result['error']}\n```\n")
    
    # Metadata
    metadata = result.get('metadata', {})
    if metadata:
        md.append(f"\n## Thông tin xử lý\n")
        md.append(f"| Thuộc tính | Giá trị |\n")
        md.append(f"|------------|--------|\n")
        md.append(f"| Model sử dụng | {metadata.get('model_used', 'N/A')} |\n")
        md.append(f"| Thời gian xử lý | {metadata.get('processing_time_seconds', 'N/A')}s |\n")
        md.append(f"| Số trang đã xử lý | {metadata.get('pages_processed', 'N/A')} |\n")
        md.append(f"| PDF DPI | {metadata.get('pdf_dpi', 'N/A')} |\n")
    
    # Extracted Data
    data = result.get('data', {})
    if data:
        md.append(f"\n## Dữ liệu trích xuất\n")
        total_pages = data.get('total_pages', 0)
        md.append(f"**Tổng số trang:** {total_pages}\n")
        
        pages = data.get('pages', [])
        for page in pages:
            page_num = page.get('page_number', '?')
            md.append(f"\n### 📄 Trang {page_num}\n")
            
            # Document type if detected
            if page.get('document_type'):
                md.append(f"**Loại tài liệu:** {page['document_type']}\n")
            
            # Tables
            tables = page.get('tables', [])
            if tables:
                md.append(f"\n#### Bảng dữ liệu\n")
                for idx, table in enumerate(tables, 1):
                    headers = table.get('headers', [])
                    rows = table.get('rows', [])
                    
                    if headers:
                        md.append(f"\n**Bảng {idx}:**\n")
                        md.append(f"| {' | '.join(str(h) for h in headers)} |\n")
                        md.append(f"|{'|'.join(['---'] * len(headers))}|\n")
                        for row in rows:
                            md.append(f"| {' | '.join(str(cell) for cell in row)} |\n")
            
            # Extracted data section
            extracted = page.get('extracted_data', {})
            if extracted:
                md.append(f"\n#### Chi tiết dữ liệu\n")
                for key, value in extracted.items():
                    md.append(f"- **{key}:** {value}\n")
            
            # Text content
            text_content = page.get('text_content', '')
            if text_content:
                md.append(f"\n#### Nội dung văn bản\n")
                md.append(f"```\n{text_content}\n```\n")
            
            # Raw response (fallback)
            if page.get('raw_response') and not tables and not extracted:
                md.append(f"\n#### Phản hồi gốc\n")
                md.append(f"```\n{page['raw_response'][:1000]}...\n```\n")
    
    md.append(f"\n---\n")
    md.append(f"*Báo cáo được tạo tự động bởi OCR AI*\n")
    
    return ''.join(md)


def save_processing_report(
    result: Dict[str, Any],
    model_name: str,
    input_file: str = None,
    filename: str = None
) -> Dict[str, str]:
    """
    Save processing result to both JSON and Markdown files
    
    Args:
        result: ProcessingResponse as dict
        model_name: Name of model used
        input_file: Original input filename
        filename: Base filename (without extension)
        
    Returns:
        Dict with paths to saved files: {"json": path, "markdown": path}
    """
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = input_file.rsplit('.', 1)[0] if input_file else "result"
        filename = f"{base_name}_{timestamp}"
    
    # Ensure reports directory exists
    os.makedirs(settings.reports_dir, exist_ok=True)
    
    # Prepare report data
    report_data = {
        "report_generated": datetime.now().isoformat(),
        "input_file": input_file,
        "model_name": model_name,
        "result": result
    }
    
    # Save JSON
    json_path = os.path.join(settings.reports_dir, f"{filename}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False, default=str)
    
    # Save Markdown
    md_content = generate_processing_report_markdown(result, model_name, input_file)
    md_path = os.path.join(settings.reports_dir, f"{filename}.md")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    return {
        "json_report": json_path,
        "markdown_report": md_path
    }
