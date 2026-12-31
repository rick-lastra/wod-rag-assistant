"""Recuperación vectorial, texto completo, fusión RRF y reranking en CPU."""

from dataclasses import dataclass
from typing import Protocol

import psycopg
from pgvector.psycopg import register_vector


@dataclass(frozen=True)
class RetrievedChunk:
    """Fragmento recuperado con puntaje y metadatos para citas."""

    chunk_id: str
    doc_id: str
    section_title: str
    language: str
    content: str
    source_url: str | None
    score: float


class Reranker(Protocol):
    """Interfaz mínima para desacoplar el reranker en pruebas offline."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]: ...


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Fusiona múltiples rankings usando Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    items: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            items[chunk.chunk_id] = chunk

    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
    return [
        RetrievedChunk(
            chunk_id=items[cid].chunk_id,
            doc_id=items[cid].doc_id,
            section_title=items[cid].section_title,
            language=items[cid].language,
            content=items[cid].content,
            source_url=items[cid].source_url,
            score=score,
        )
        for cid, score in ordered
    ]


class CrossEncoderReranker:
    """Reranker multilingüe en CPU (lazy load de sentence-transformers)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
            )
        return self._model

    def warmup(self) -> None:
        """Precarga el modelo en memoria antes de medir latencias por consulta."""
        self._load()

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._load()
        pairs = [(query, f"{c.section_title}\n{c.content}") for c in candidates]
        raw_scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scored = [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                section_title=chunk.section_title,
                language=chunk.language,
                content=chunk.content,
                source_url=chunk.source_url,
                score=float(score),
            )
            for chunk, score in zip(candidates, raw_scores, strict=True)
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:top_k]


class PostgresRetriever:
    """Ejecuta búsqueda vectorial, híbrida (RRF) e híbrida con reranking."""

    def __init__(
        self,
        connection_url: str,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.connection_url = connection_url
        self.reranker = reranker
        self.rrf_k = rrf_k

    def search_vector(
        self,
        query_embedding: list[float],
        language: str | None = None,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        """Recuperación densa por similitud coseno en pgvector."""
        sql = """
            SELECT chunk_id, doc_id, section_title, language, content,
                   metadata->>'source_url' AS source_url,
                   1.0 - (embedding <=> %(emb)s::vector) AS score
            FROM chunks
            WHERE (%(lang)s::text IS NULL OR language = %(lang)s::text)
            ORDER BY embedding <=> %(emb)s::vector
            LIMIT %(limit)s;
        """
        with psycopg.connect(self.connection_url) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(sql, {"emb": query_embedding, "lang": language, "limit": limit})
                return [
                    RetrievedChunk(
                        chunk_id=row[0],
                        doc_id=row[1],
                        section_title=row[2],
                        language=row[3],
                        content=row[4],
                        source_url=row[5],
                        score=float(row[6]),
                    )
                    for row in cur.fetchall()
                ]

    def search_fts(
        self,
        query: str,
        language: str = "es",
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        """Recuperación léxica con tsvector bilingüe en PostgreSQL."""
        regconfig = "spanish" if language == "es" else "english"
        sql = """
            SELECT chunk_id, doc_id, section_title, language, content,
                   metadata->>'source_url' AS source_url,
                   ts_rank_cd(fts, websearch_to_tsquery(%(cfg)s::regconfig, %(q)s)) AS score
            FROM chunks
            WHERE language = %(lang)s
              AND fts @@ websearch_to_tsquery(%(cfg)s::regconfig, %(q)s)
            ORDER BY score DESC
            LIMIT %(limit)s;
        """
        with psycopg.connect(self.connection_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"cfg": regconfig, "q": query, "lang": language, "limit": limit})
                return [
                    RetrievedChunk(
                        chunk_id=row[0],
                        doc_id=row[1],
                        section_title=row[2],
                        language=row[3],
                        content=row[4],
                        source_url=row[5],
                        score=float(row[6]),
                    )
                    for row in cur.fetchall()
                ]

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        language: str,
        strategy: str = "hybrid",
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedChunk]:
        """Ejecuta la estrategia solicitada: vector, hybrid o hybrid_rerank."""
        if strategy == "vector":
            return self.search_vector(query_embedding, language=language, limit=top_k)

        if strategy not in {"hybrid", "hybrid_rerank"}:
            raise ValueError(f"Estrategia no soportada: {strategy}")

        vec_hits = self.search_vector(query_embedding, language=language, limit=candidate_k)
        fts_hits = self.search_fts(query, language=language, limit=candidate_k)
        fused = rrf_fuse([vec_hits, fts_hits], rrf_k=self.rrf_k, top_k=candidate_k)

        if strategy == "hybrid":
            return fused[:top_k]

        if self.reranker is None:
            raise RuntimeError("Se solicitó hybrid_rerank sin reranker configurado.")
        return self.reranker.rerank(query, fused, top_k=top_k)
