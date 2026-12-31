"""Pruebas unitarias offline para la Fase 3 (RRF, métricas y cliente LiteLLM)."""

from pathlib import Path

import httpx
import yaml

from wod_rag.config import PROJECT_ROOT
from wod_rag.llm_client import LiteLLMChatClient
from wod_rag.metrics import (
    citation_grounding_rate,
    estimate_equivalent_cost_usd,
    is_abstention,
    latency_p95,
    recall_at_k,
    reciprocal_rank,
)
from wod_rag.retrieval import RetrievedChunk, rrf_fuse


def _chunk(chunk_id: str, doc_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        section_title="Intro",
        language="es",
        content="Contenido de prueba",
        source_url="https://es.wikipedia.org/wiki/CrossFit",
        score=score,
    )


def test_rrf_fuse_prioritizes_shared_top_hit() -> None:
    list_a = [_chunk("c1", "d1", 0.9), _chunk("c2", "d2", 0.8)]
    list_b = [_chunk("c2", "d2", 0.95), _chunk("c1", "d1", 0.7), _chunk("c3", "d3", 0.5)]
    fused = rrf_fuse([list_a, list_b], rrf_k=60, top_k=2)
    assert len(fused) == 2
    assert {c.chunk_id for c in fused} == {"c1", "c2"}


def test_retrieval_and_latency_metrics() -> None:
    docs = ["a", "b", "c", "d", "e"]
    assert recall_at_k(docs, ["c"], k=5) == 1.0
    assert recall_at_k(docs, ["z"], k=5) == 0.0
    assert reciprocal_rank(docs, ["b"]) == 0.5
    assert reciprocal_rank(docs, ["z"]) == 0.0
    assert latency_p95([0.1, 0.2, 0.3, 0.4, 1.0]) == 1.0


def test_citation_grounding_and_abstention() -> None:
    answer = "El snatch se levanta en un movimiento [wp_es_arrancada] y usa potencia [fake_doc]."
    assert citation_grounding_rate(answer, {"wp_es_arrancada"}) == 0.5
    assert is_abstention("No tengo evidencia suficiente en las fuentes para responder.")
    assert not is_abstention("CrossFit combina fuerza y acondicionamiento [wp_es_crossfit].")


def test_estimate_equivalent_cost_usd() -> None:
    cost = estimate_equivalent_cost_usd(1_000_000, 500_000, 0.10, 0.30)
    assert abs(cost - 0.25) < 1e-9


def test_llm_client_mock_returns_usage_and_latency() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Respuesta [wp_es_crossfit]"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = LiteLLMChatClient(base_url="http://litellm.local:4000", api_key="k", client=client)
    res = llm.chat(model="qwen3.5:4b", messages=[{"role": "user", "content": "hola"}])
    assert res.content == "Respuesta [wp_es_crossfit]"
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 15
    assert res.latency_s >= 0.0


def test_benchmark_config_contains_three_models() -> None:
    cfg_path = Path(PROJECT_ROOT / "configs" / "benchmark.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    models = {m["name"] for m in cfg["generation"]["models"]}
    assert models == {"qwen3.5:4b", "llama3.2:3b", "gemma3:4b"}
    assert cfg["retrieval"]["reranker"]["device"] == "cpu"
