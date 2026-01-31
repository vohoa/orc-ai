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
    model_qwen: str = "minicpm-v:latest"  # VLM for OCR extraction
    model_deepseek_ocr: str = "minicpm-v"  # Alternative VLM
    model_text: str = "qwen2.5:3b"  # Text-only model for normalization
    
    # Processing settings
    request_timeout: int = 600  # 10 minutes for large models via remote server
    pdf_dpi: int = 100  # Reduced for smaller payloads over ngrok
    max_pages_per_request: int = 10  # Limit pages to prevent OOM
    
    # Paths
    samples_dir: str = "/app/samples"
    reports_dir: str = "/app/reports"
    
    class Config:
        env_file = ".env"


settings = Settings()
