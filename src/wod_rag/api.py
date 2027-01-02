"""API REST FastAPI con streaming SSE, logging estructurado y factory create_app()."""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from wod_rag.agent import SUPPORTED_MODELS, WodRagAgent
from wod_rag.config import Settings, load_settings
from wod_rag.embeddings import LiteLLMEmbedder
from wod_rag.guardrails import SafetyGuardrail
from wod_rag.llm_client import LiteLLMChatClient
from wod_rag.retrieval import PostgresRetriever

logger = logging.getLogger("wod_rag.api")


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1500)
    language: str | None = Field(default=None, pattern="^(es|en)$")
    model: str | None = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=10)


class CitationOut(BaseModel):
    doc_id: str
    section_title: str
    source_url: str | None
    score: float


class ChatResponse(BaseModel):
    answer: str
    language: str
    model: str
    retrieval_strategy: str
    citations: list[CitationOut]
    grounded_rate: float
    blocked: bool
    block_reason: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    trace: list[str]


def _build_default_agent(settings: Settings) -> WodRagAgent:
    embedder = LiteLLMEmbedder(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
        model=settings.embedding_model,
        expected_dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )
    retriever = PostgresRetriever(connection_url=settings.postgres_connection_url)
    chat_client = LiteLLMChatClient(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
    )
    guardrail = SafetyGuardrail(
        chat_client=chat_client,
        safety_model=settings.safety_model,
        use_classifier=settings.enable_safety_classifier,
    )
    return WodRagAgent(
        embedder=embedder,
        retriever=retriever,
        chat_client=chat_client,
        guardrail=guardrail,
        default_model=settings.default_chat_model,
        retrieval_strategy=settings.default_retrieval_strategy,
        top_k=settings.default_top_k,
    )


def create_app(agent: WodRagAgent | None = None, settings: Settings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI con inyección opcional para pruebas offline."""
    cfg = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.agent = agent if agent is not None else _build_default_agent(cfg)
        yield

    app = FastAPI(
        title="wod-rag-assistant API",
        version="0.4.0",
        description="Asistente RAG bilingüe (ES/EN) sobre CrossFit con citas y guardrails.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            )
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.4.0"}

    @app.get("/v1/models")
    def list_models() -> dict[str, object]:
        return {
            "default_model": cfg.default_chat_model,
            "default_retrieval_strategy": cfg.default_retrieval_strategy,
            "models": list(SUPPORTED_MODELS),
        }

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        if payload.model and payload.model not in SUPPORTED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Modelo no soportado: {payload.model}. Opciones: {SUPPORTED_MODELS}",
            )
        active_agent: WodRagAgent = request.app.state.agent
        res = active_agent.run(
            question=payload.question,
            language=payload.language,
            model=payload.model,
            top_k=payload.top_k,
        )
        return ChatResponse(
            answer=res.answer,
            language=res.language,
            model=res.model,
            retrieval_strategy=res.retrieval_strategy,
            citations=[CitationOut(**c.__dict__) for c in res.citations],
            grounded_rate=res.grounded_rate,
            blocked=res.blocked,
            block_reason=res.block_reason,
            latency_ms=res.latency_ms,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            trace=res.trace,
        )

    @app.post("/v1/chat/stream")
    def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        if payload.model and payload.model not in SUPPORTED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Modelo no soportado: {payload.model}. Opciones: {SUPPORTED_MODELS}",
            )
        active_agent: WodRagAgent = request.app.state.agent
        return StreamingResponse(
            active_agent.stream_sse(
                question=payload.question,
                language=payload.language,
                model=payload.model,
                top_k=payload.top_k,
            ),
            media_type="text/event-stream",
        )

    return app
