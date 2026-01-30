"""
OCR AI - Pydantic Schemas for API
"""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from enum import Enum


class ModelType(str, Enum):
    """Available model types"""
    MODEL1 = "model1"  # Qwen2.5-VL only
    MODEL2 = "model2"  # DeepSeek-OCR + Qwen2.5-VL


class ProcessingStatus(str, Enum):
    """Processing status"""
    SUCCESS = "success"
    ERROR = "error"
    PROCESSING = "processing"


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    ollama_available: bool
    models_loaded: List[str]


class ModelStatusResponse(BaseModel):
    """Model status response"""
    ollama_host: str
    available_models: List[Dict[str, Any]]
    required_models: Dict[str, bool]


class ProcessingMetadata(BaseModel):
    """Metadata for processing results"""
    model_used: str
    processing_time_seconds: float
    pages_processed: int
    pdf_dpi: int


class ProcessingResponse(BaseModel):
    """Response from PDF processing"""
    status: ProcessingStatus
    data: Optional[Dict[str, Any]] = None
    metadata: Optional[ProcessingMetadata] = None
    error: Optional[str] = None


class ComparisonResult(BaseModel):
    """Result of comparing two models"""
    model1_result: ProcessingResponse
    model2_result: ProcessingResponse
    comparison: Dict[str, Any]
