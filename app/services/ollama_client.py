"""
OCR AI - Ollama API Client
Wrapper for Ollama API with timeout handling for CPU mode
"""
import base64
import ssl
import httpx
from typing import Optional, List, Dict, Any

from app.config import settings


# Create a permissive SSL context for ngrok connections
def create_ssl_context():
    """Create SSL context that handles ngrok's SSL issues"""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class OllamaClient:
    """Client for interacting with Ollama API"""
    
    # Headers to bypass ngrok free tier interstitial page
    NGROK_HEADERS = {
        "ngrok-skip-browser-warning": "true",
        "User-Agent": "OCR-AI-Client/1.0"
    }
    
    def __init__(self):
        self.base_url = settings.ollama_host
        self.timeout = settings.request_timeout
    
    async def check_health(self) -> bool:
        """Check if Ollama is available"""
        try:
            async with httpx.AsyncClient(
                timeout=10,
                headers=self.NGROK_HEADERS,
                verify=create_ssl_context()
            ) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        """List all available models"""
        try:
            async with httpx.AsyncClient(
                timeout=10,
                headers=self.NGROK_HEADERS,
                verify=create_ssl_context()
            ) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    return data.get("models", [])
        except Exception:
            pass
        return []
    
    async def check_model_exists(self, model_name: str) -> bool:
        """Check if a specific model is installed"""
        models = await self.list_models()
        return any(m.get("name", "").startswith(model_name) for m in models)
    
    async def generate_with_image(
        self,
        model: str,
        prompt: str,
        image_base64: str,
        stream: bool = False,
        format: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate response from model with image input

        Args:
            model: Model name (e.g., 'glm-ocr')
            prompt: Text prompt
            image_base64: Base64 encoded image
            stream: Whether to stream response
            format: JSON Schema for structured outputs (Ollama structured outputs)

        Returns:
            Generated text response or None on error
        """
        try:
            # Build request payload
            payload = {
                "model": model,
                "prompt": prompt,
                "images": [image_base64],
                "stream": stream,
            }

            # Add format for structured outputs if provided
            if format is not None:
                payload["format"] = format

            # Use SSL context to handle ngrok SSL issues
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers=self.NGROK_HEADERS,
                verify=create_ssl_context()
            ) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )

                if response.status_code == 200:
                    data = response.json()
                    return data.get("response", "")

        except httpx.TimeoutException:
            raise TimeoutError(f"Request timed out after {self.timeout}s (CPU mode is slower)")
        except Exception as e:
            raise RuntimeError(f"Ollama API error: {str(e)}")

        return None

    async def generate_text(
        self,
        model: str,
        prompt: str,
        stream: bool = False,
        format: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate response from model with text-only input

        Args:
            model: Model name
            prompt: Text prompt
            stream: Whether to stream response
            format: JSON Schema for structured outputs (Ollama structured outputs)

        Returns:
            Generated text response or None on error
        """
        try:
            # Build request payload
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": stream,
            }

            # Add format for structured outputs if provided
            if format is not None:
                payload["format"] = format

            # Use SSL context to handle ngrok SSL issues
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers=self.NGROK_HEADERS,
                verify=create_ssl_context()
            ) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return data.get("response", "")
                else:
                    # Log non-200 responses for debugging
                    print(f"[OllamaClient] Non-200 response: {response.status_code}")
                    print(f"[OllamaClient] Response body: {response.text[:500]}")
                    return None
                    
        except httpx.TimeoutException:
            raise TimeoutError(f"Request timed out after {self.timeout}s")
        except Exception as e:
            raise RuntimeError(f"Ollama API error: {str(e)}")
        
        return None


# Singleton instance
ollama_client = OllamaClient()
