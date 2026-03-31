from __future__ import annotations

from typing import Any, Dict, List

import requests


class OllamaError(RuntimeError):
    """Raised when the local Ollama server returns an error."""


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = requests.post(
            f"{self.base_url}{endpoint}",
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise OllamaError(
                f"Ollama request failed ({response.status_code}) at {endpoint}: {response.text}"
            )
        return response.json()

    def ensure_connection(self) -> None:
        response = requests.get(f"{self.base_url}/api/tags", timeout=15)
        if response.status_code >= 400:
            raise OllamaError(
                f"Could not reach Ollama at {self.base_url}: {response.status_code} {response.text}"
            )

    def list_models(self) -> List[str]:
        data = self._safe_get_tags()
        return [model.get("name", "") for model in data.get("models", []) if model.get("name")]

    def _safe_get_tags(self) -> Dict[str, Any]:
        response = requests.get(f"{self.base_url}/api/tags", timeout=15)
        if response.status_code >= 400:
            raise OllamaError(
                f"Could not list Ollama models: {response.status_code} {response.text}"
            )
        return response.json()

    def embed(self, model: str, text: str) -> List[float]:
        payload = {"model": model, "input": text}
        try:
            data = self._post("/api/embed", payload)
            embeddings = data.get("embeddings")
            if not embeddings:
                raise OllamaError("/api/embed returned no embeddings.")
            return embeddings[0]
        except Exception:
            # Backward compatibility with older Ollama versions.
            fallback = self._post("/api/embeddings", {"model": model, "prompt": text})
            embedding = fallback.get("embedding")
            if not embedding:
                raise OllamaError("Ollama returned no embedding vector.")
            return embedding

    def chat(self, model: str, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        data = self._post(
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        message = data.get("message", {})
        content = message.get("content")
        if not content:
            raise OllamaError("Ollama chat response did not include message content.")
        return content.strip()
