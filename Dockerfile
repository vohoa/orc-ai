# OCR AI - App Service Dockerfile
# Optimized for CPU-only 32GB RAM environment

FROM python:3.11-slim

# Install system deps: poppler (pdf2image), OpenGL/GLib (OpenCV), gomp (PaddlePaddle)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    poppler-utils \
    curl \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY app/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create directories for samples and reports
RUN mkdir -p samples reports

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Run the application with hot-reload enabled
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/app"]
