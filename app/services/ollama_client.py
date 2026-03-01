"""
OCR AI - Ollama API Client
Wrapper for Ollama API with timeout handling for CPU mode
"""
import base64
import httpx
from typing import Optional, List, Dict, Any

from app.config import settings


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
                verify=False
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
                verify=False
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
        stream: bool = True,
        format: Optional[Dict[str, Any]] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate response from model with image input

        Args:
            model: Model name (e.g., 'glm-ocr')
            prompt: Text prompt
            image_base64: Base64 encoded image
            stream: Whether to stream response (default: True for better ngrok compatibility)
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

            # Add options (e.g., num_predict) if provided
            if options is not None:
                payload["options"] = options

            # Use verify=False to handle ngrok SSL issues
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers=self.NGROK_HEADERS,
                verify=False
            ) as client:
                if stream:
                    # Streaming mode - collect chunks
                    full_response = ""
                    async with client.stream(
                        "POST",
                        f"{self.base_url}/api/generate",
                        json=payload
                    ) as response:
                        if response.status_code == 200:
                            async for line in response.aiter_lines():
                                if line:
                                    try:
                                        import json
                                        chunk = json.loads(line)
                                        if "response" in chunk:
                                            full_response += chunk["response"]
                                        if chunk.get("done", False):
                                            break
                                    except json.JSONDecodeError:
                                        continue
                            return full_response if full_response else None
                        else:
                            error_body = ""
                            try:
                                await response.aread()
                                error_body = response.text[:500]
                            except Exception:
                                pass
                            print(f"[OllamaClient] Non-200 response: {response.status_code}")
                            if error_body:
                                print(f"[OllamaClient] Error detail: {error_body}")
                            return None
                else:
                    # Non-streaming mode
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
        stream: bool = True,
        format: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate response from model with text-only input

        Args:
            model: Model name
            prompt: Text prompt
            stream: Whether to stream response (default: True for better ngrok compatibility)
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

            # Use verify=False to handle ngrok SSL issues
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers=self.NGROK_HEADERS,
                verify=False
            ) as client:
                if stream:
                    # Streaming mode - collect chunks
                    full_response = ""
                    async with client.stream(
                        "POST",
                        f"{self.base_url}/api/generate",
                        json=payload
                    ) as response:
                        if response.status_code == 200:
                            async for line in response.aiter_lines():
                                if line:
                                    try:
                                        import json
                                        chunk = json.loads(line)
                                        if "response" in chunk:
                                            full_response += chunk["response"]
                                        if chunk.get("done", False):
                                            break
                                    except json.JSONDecodeError:
                                        continue
                            return full_response if full_response else None
                        else:
                            print(f"[OllamaClient] Non-200 response: {response.status_code}")
                            return None
                else:
                    # Non-streaming mode
                    response = await client.post(
                        f"{self.base_url}/api/generate",
                        json=payload
                    )
                    if response.status_code == 200:
                        data = response.json()
                        return data.get("response", "")
                    else:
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
