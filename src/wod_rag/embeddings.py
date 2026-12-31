"""Cliente de embeddings vía LiteLLM (/v1/embeddings) con validación dimensional."""

import httpx


class EmbeddingError(RuntimeError):
    """Error al solicitar o validar embeddings desde LiteLLM."""


class LiteLLMEmbedder:
    """Genera embeddings por lotes usando el proxy LiteLLM."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "bge-m3",
        expected_dim: int = 1024,
        batch_size: int = 16,
        timeout: float = 180.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.expected_dim = expected_dim
        self.batch_size = batch_size
        self.timeout = timeout
        self._client = client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Genera un vector por cada texto respetando el orden de entrada."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.base_url}/v1/embeddings"

        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    url,
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                if response.status_code != 200:
                    raise EmbeddingError(
                        f"LiteLLM /v1/embeddings devolvió HTTP {response.status_code}: "
                        f"{response.text[:300]}"
                    )
                payload = response.json()
                data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
                if len(data) != len(batch):
                    raise EmbeddingError(
                        f"Se esperaban {len(batch)} embeddings y se recibieron {len(data)}"
                    )
                for item in data:
                    vec = item.get("embedding", [])
                    if len(vec) != self.expected_dim:
                        raise EmbeddingError(
                            f"Dimensión inesperada para {self.model}: "
                            f"{len(vec)} != {self.expected_dim}"
                        )
                    vectors.append(vec)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Error de red llamando a {url}: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        return vectors
