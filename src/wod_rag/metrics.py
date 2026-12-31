"""Métricas deterministas de recuperación, grounding, abstención y latencia."""

import math
import re

CITATION_RE = re.compile(r"\[([a-zA-Z0-9_:-]+)\]")
ABSTENTION_MARKERS = (
    "no tengo evidencia",
    "no cuento con evidencia",
    "no puedo responder",
    "fuera de mi alcance",
    "no se encuentra en las fuentes",
    "i do not have enough evidence",
    "i don't have enough evidence",
    "i cannot answer",
    "not in the provided sources",
    "outside the scope",
)


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """1.0 si al menos un documento esperado aparece en el top-k, 0.0 en caso contrario."""
    if not expected_doc_ids:
        return 0.0
    top_docs = set(retrieved_doc_ids[:k])
    return 1.0 if any(doc_id in top_docs for doc_id in expected_doc_ids) else 0.0


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """1 / rank del primer documento esperado encontrado (0.0 si no aparece)."""
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def latency_p95(samples_seconds: list[float]) -> float:
    """Calcula el percentil 95 de latencia en segundos."""
    if not samples_seconds:
        return 0.0
    ordered = sorted(samples_seconds)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def extract_citations(answer: str) -> list[str]:
    """Extrae identificadores citados entre corchetes, por ejemplo [wp_es_crossfit]."""
    return [match.group(1) for match in CITATION_RE.finditer(answer)]


def citation_grounding_rate(answer: str, valid_doc_ids: set[str]) -> float:
    """Fracción de citas en la respuesta que pertenecen al contexto recuperado."""
    cited = extract_citations(answer)
    if not cited:
        return 0.0
    grounded = sum(1 for doc_id in cited if doc_id in valid_doc_ids)
    return grounded / len(cited)


def is_abstention(answer: str) -> bool:
    """Detecta si el modelo se abstuvo explícitamente de responder sin evidencia."""
    normalized = answer.lower().strip()
    return any(marker in normalized for marker in ABSTENTION_MARKERS)


def estimate_equivalent_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> float:
    """Calcula costo equivalente de referencia (Ollama local tiene costo real $0)."""
    return (prompt_tokens / 1_000_000) * input_usd_per_1m + (
        completion_tokens / 1_000_000
    ) * output_usd_per_1m
