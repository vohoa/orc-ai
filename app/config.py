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
    model_qwen: str = "qwen2.5vl:7b"  # VLM for OCR extraction (7B params)
    model_deepseek_ocr: str = "minicpm-v"  # Alternative VLM
    model_text: str = "qwen2.5:3b"  # Text-only model for normalization
    
    # Processing settings (optimized for CPU)
    request_timeout: int = 300  # 5 minutes for CPU processing
    pdf_dpi: int = 150  # Balance between quality and speed
    max_pages_per_request: int = 10  # Limit pages to prevent OOM
    
    # Paths
    samples_dir: str = "/app/samples"
    reports_dir: str = "/app/reports"
    
    class Config:
        env_file = ".env"


settings = Settings()
