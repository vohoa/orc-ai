"""
OCR AI - Configuration Module
Optimized for CPU-only 32GB RAM environment
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings"""
    
    # Ollama Configuration
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    # Model names
    model_qwen: str = "qwen3-vl:latest"  # Qwen3-VL for table/OCR extraction
    model_qwen_vl: str = "qwen2.5vl:32b"  # Qwen2.5-VL 32B for high-quality OCR
    model_deepseek_ocr: str = "deepseek-ocr:3b"  # DeepSeek-OCR for text extraction
    model_text: str = "qwen2.5:3b"  # Text-only model for normalization qwen2.5:3b
    
    # Processing settings
    request_timeout: int = 1800  # 30 minutes for VLM direct at high DPI
    pdf_dpi: int = 400  # Balanced DPI for VLM OCR
    max_pages_per_request: int = 10  # Limit pages to prevent OOM
    
    # Paths
    samples_dir: str = "/app/samples"
    reports_dir: str = "/app/reports"
    
    class Config:
        env_file = ".env"


settings = Settings()
