"""
OCR AI - FastAPI Application Entry Point
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.vlm_routes import vlm_router
from app.config import settings

app = FastAPI(
    title="OCR AI",
    description="Extract structured JSON from PDF files using AI models",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1")
app.include_router(vlm_router, prefix="/api/v1/vlm")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "OCR AI",
        "version": "1.0.0",
        "environment": "CPU-only",
        "ollama_host": settings.ollama_host,
    }
