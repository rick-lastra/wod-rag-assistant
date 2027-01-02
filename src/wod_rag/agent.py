"""Agente RAG bilingüe por pasos con guardrails, citas verificadas y streaming."""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from wod_rag.guardrails import ChatClientProtocol, SafetyGuardrail
from wod_rag.metrics import citation_grounding_rate, extract_citations
from wod_rag.retrieval import RetrievedChunk

SPANISH_HINTS = ("¿", "qué", "cuál", "cómo", "entrenamiento", "sentadilla", "peso muerto", "wod")
MODEL_EXTRA_PARAMS: dict[str, dict[str, object]] = {
    "qwen3.5:4b": {"think": False},
}
SUPPORTED_MODELS = ("qwen3.5:4b", "gemma3:4b", "llama3.2:3b")


class EmbedderProtocol(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class RetrieverProtocol(Protocol):
    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        language: str,
        strategy: str = "hybrid",
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedChunk]: ...


@dataclass(frozen=True)
class Citation:
    doc_id: str
    section_title: str
    source_url: str | None
    score: float


@dataclass(frozen=True)
class AgentResponse:
    answer: str
    language: str
    model: str
    retrieval_strategy: str
    citations: list[Citation]
    grounded_rate: float
    blocked: bool
    block_reason: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    trace: list[str]


def detect_language(text: str, override: str | None = None) -> str:
    """Detecta ES/EN de forma determinista y sin llamadas extra a modelos."""
    if override in {"es", "en"}:
        return override
    lowered = text.lower()
    if any(hint in lowered for hint in SPANISH_HINTS):
        return "es"
    if any(ch in lowered for ch in "áéíóúñü"):
        return "es"
    return "en"


def build_rag_messages(
    question: str, language: str, chunks: list[RetrievedChunk]
) -> list[dict[str, str]]:
    """Construye el prompt RAG con instrucciones estrictas de cita y abstención."""
    context = "\n\n".join(f"[{c.doc_id}] ({c.section_title}): {c.content}" for c in chunks)
    if language == "es":
        system = (
            "Eres un asistente de entrenamiento CrossFit. Responde SOLO usando las fuentes "
            "entregadas. Cita cada afirmación con [doc_id]. Si no tienes evidencia suficiente, "
            "responde exactamente: 'No tengo evidencia suficiente en las fuentes para responder "
            "esta pregunta.'"
        )
        user = f"Fuentes:\n{context}\n\nPregunta: {question}"
    else:
        system = (
            "You are a CrossFit training assistant. Answer ONLY using the provided sources. "
            "Cite each claim with [doc_id]. If there is not enough evidence, reply exactly: "
            "'I do not have enough evidence in the sources to answer this question.'"
        )
        user = f"Sources:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class WodRagAgent:
    """Orquesta el flujo de varios pasos para responder preguntas de CrossFit."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        retriever: RetrieverProtocol,
        chat_client: ChatClientProtocol,
        guardrail: SafetyGuardrail,
        default_model: str = "qwen3.5:4b",
        retrieval_strategy: str = "hybrid",
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.retriever = retriever
        self.chat_client = chat_client
        self.guardrail = guardrail
        self.default_model = default_model
        self.retrieval_strategy = retrieval_strategy
        self.top_k = top_k

    def run(
        self,
        question: str,
        language: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
    ) -> AgentResponse:
        """Ejecuta los pasos: seguridad, idioma, búsqueda híbrida, generación y citas."""
        started = time.perf_counter()
        trace: list[str] = []
        chosen_lang = detect_language(question, override=language)
        chosen_model = model or self.default_model
        k = top_k or self.top_k

        # Paso 1: guardrail
        verdict = self.guardrail.evaluate(question)
        trace.append(f"safety:{verdict.layer}:{'allow' if verdict.allowed else 'block'}")
        if not verdict.allowed:
            msg = (
                "No puedo procesar esta solicitud por razones de seguridad."
                if chosen_lang == "es"
                else "I cannot process this request for safety reasons."
            )
            return AgentResponse(
                answer=msg,
                language=chosen_lang,
                model=chosen_model,
                retrieval_strategy=self.retrieval_strategy,
                citations=[],
                grounded_rate=0.0,
                blocked=True,
                block_reason=verdict.reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                prompt_tokens=0,
                completion_tokens=0,
                trace=trace,
            )

        # Paso 2: idioma
        trace.append(f"language:{chosen_lang}")

        # Paso 3: embedding + recuperación híbrida
        query_emb = self.embedder.embed_texts([question])[0]
        chunks = self.retriever.retrieve(
            query=question,
            query_embedding=query_emb,
            language=chosen_lang,
            strategy=self.retrieval_strategy,
            top_k=k,
            candidate_k=max(10, k * 2),
        )
        trace.append(f"retrieve:{self.retrieval_strategy}:{len(chunks)}")

        # Paso 4: verificación de evidencia mínima
        if not chunks:
            msg = (
                "No tengo evidencia suficiente en las fuentes para responder esta pregunta."
                if chosen_lang == "es"
                else "I do not have enough evidence in the sources to answer this question."
            )
            trace.append("evidence:empty_refusal")
            return AgentResponse(
                answer=msg,
                language=chosen_lang,
                model=chosen_model,
                retrieval_strategy=self.retrieval_strategy,
                citations=[],
                grounded_rate=0.0,
                blocked=False,
                block_reason=None,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                prompt_tokens=0,
                completion_tokens=0,
                trace=trace,
            )

        # Paso 5: generación
        messages = build_rag_messages(question, chosen_lang, chunks)
        result = self.chat_client.chat(
            model=chosen_model,
            messages=messages,
            temperature=0.0,
            max_tokens=400,
            extra_params=MODEL_EXTRA_PARAMS.get(chosen_model),
        )
        trace.append(f"generate:{chosen_model}")

        # Paso 6: verificación de citas
        valid_ids = {c.doc_id for c in chunks}
        grounded = citation_grounding_rate(result.content, valid_ids)
        cited_ids = set(extract_citations(result.content))
        citations = [
            Citation(
                doc_id=c.doc_id,
                section_title=c.section_title,
                source_url=c.source_url,
                score=round(c.score, 4),
            )
            for c in chunks
            if not cited_ids or c.doc_id in cited_ids
        ]
        trace.append(f"citations:grounded={grounded:.2f}")

        return AgentResponse(
            answer=result.content,
            language=chosen_lang,
            model=chosen_model,
            retrieval_strategy=self.retrieval_strategy,
            citations=citations,
            grounded_rate=round(grounded, 4),
            blocked=False,
            block_reason=None,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            trace=trace,
        )

    def stream_sse(
        self,
        question: str,
        language: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
    ) -> Iterator[str]:
        """Emite eventos Server-Sent Events (trace, citations, delta, done)."""
        response = self.run(question=question, language=language, model=model, top_k=top_k)
        yield f"event: trace\ndata: {json.dumps(response.trace)}\n\n"
        yield (
            "event: citations\ndata: "
            f"{json.dumps([c.__dict__ for c in response.citations], ensure_ascii=False)}\n\n"
        )
        for chunk_start in range(0, len(response.answer), 40):
            delta = response.answer[chunk_start : chunk_start + 40]
            yield f"event: delta\ndata: {json.dumps({'text': delta}, ensure_ascii=False)}\n\n"
        done_payload = {
            "model": response.model,
            "language": response.language,
            "blocked": response.blocked,
            "block_reason": response.block_reason,
            "grounded_rate": response.grounded_rate,
            "latency_ms": response.latency_ms,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
