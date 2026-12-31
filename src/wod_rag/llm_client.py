"""Cliente de generación vía LiteLLM (/v1/chat/completions) con medición de latencia y tokens."""

import time
from dataclasses import dataclass

import httpx


class GenerationError(RuntimeError):
    """Error al invocar el endpoint de chat de LiteLLM."""


@dataclass(frozen=True)
class GenerationResult:
    """Respuesta del modelo con telemetría de latencia y uso de tokens."""

    model: str
    content: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int


class LiteLLMChatClient:
    """Cliente OpenAI-compatible para el proxy LiteLLM."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._client = client

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 400,
        extra_params: dict[str, object] | None = None,
    ) -> GenerationResult:
        """Envía una petición de chat y registra latencia y tokens."""
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_params:
            payload.update(extra_params)

        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        started = time.perf_counter()
        try:
            response = client.post(url, headers=headers, json=payload)
            elapsed = time.perf_counter() - started
            if response.status_code != 200:
                raise GenerationError(
                    f"LiteLLM devolvió HTTP {response.status_code}: {response.text[:300]}"
                )
            data = response.json()
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return GenerationResult(
                model=model,
                content=str(choice).strip(),
                latency_s=elapsed,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            )
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            raise GenerationError(f"Error llamando a {url} ({model}): {exc}") from exc
        finally:
            if owns_client:
                client.close()
