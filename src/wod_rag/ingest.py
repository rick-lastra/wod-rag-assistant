"""Ingesta idempotente de documentos y chunks en PostgreSQL + pgvector."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from wod_rag.chunking import ChunkRecord, RawDocument, chunk_document


class Embedder(Protocol):
    """Interfaz mínima para desacoplar embeddings en pruebas offline."""

    model: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class IngestStats:
    """Resumen auditable de una corrida de ingesta."""

    documents_processed: int = 0
    chunks_total: int = 0
    chunks_upserted: int = 0
    chunks_skipped: int = 0
    chunks_deleted: int = 0
    by_language: dict[str, int] | None = None
    embedding_model: str = "bge-m3"
    generated_at: str = ""


def load_documents_jsonl(path: Path) -> list[RawDocument]:
    """Carga documentos normalizados desde un archivo JSONL en data/raw/."""
    docs: list[RawDocument] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        docs.append(
            RawDocument(
                doc_id=item["doc_id"],
                title=item["title"],
                language=item["language"],
                source_type=item["source_type"],
                license=item["license"],
                content=item["content"],
                source_url=item.get("source_url"),
                fetched_at=item.get("fetched_at"),
            )
        )
    return docs


def partition_chunks_for_upsert(
    chunks: list[ChunkRecord],
    existing_hashes: dict[str, tuple[str, str]],
    embedding_model: str,
) -> tuple[list[ChunkRecord], list[ChunkRecord], list[str]]:
    """Separa chunks a actualizar, omitidos y huérfanos para ingesta idempotente."""
    to_upsert: list[ChunkRecord] = []
    skipped: list[ChunkRecord] = []
    new_ids: set[str] = set()

    for chunk in chunks:
        new_ids.add(chunk.chunk_id)
        existing = existing_hashes.get(chunk.chunk_id)
        if existing == (chunk.content_hash, embedding_model):
            skipped.append(chunk)
        else:
            to_upsert.append(chunk)

    stale_ids = sorted(set(existing_hashes.keys()) - new_ids)
    return to_upsert, skipped, stale_ids


def ingest_documents(
    connection_url: str,
    documents: list[RawDocument],
    embedder: Embedder,
    summary_path: Path | None = None,
    max_chars: int = 1600,
    overlap_chars: int = 200,
) -> IngestStats:
    """Ejecuta upsert idempotente de documentos y chunks en PostgreSQL + pgvector."""
    stats = IngestStats(
        by_language={"es": 0, "en": 0},
        embedding_model=embedder.model,
        generated_at=datetime.now(UTC).isoformat(),
    )

    with psycopg.connect(connection_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for doc in documents:
                stats.documents_processed += 1
                assert stats.by_language is not None
                stats.by_language[doc.language] = stats.by_language.get(doc.language, 0) + 1

                cur.execute(
                    """
                    INSERT INTO documents (
                        doc_id, title, language, source_type, source_url,
                        license, content_hash, fetched_at, updated_at
                    )
                    VALUES (
                        %(doc_id)s, %(title)s, %(language)s, %(source_type)s, %(source_url)s,
                        %(license)s, %(content_hash)s, COALESCE(%(fetched_at)s::timestamptz, NOW()),
                        NOW()
                    )
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        language = EXCLUDED.language,
                        source_type = EXCLUDED.source_type,
                        source_url = EXCLUDED.source_url,
                        license = EXCLUDED.license,
                        content_hash = EXCLUDED.content_hash,
                        updated_at = NOW();
                    """,
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "language": doc.language,
                        "source_type": doc.source_type,
                        "source_url": doc.source_url,
                        "license": doc.license,
                        "content_hash": doc.content_hash,
                        "fetched_at": doc.fetched_at,
                    },
                )

                chunks = chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars)
                stats.chunks_total += len(chunks)

                cur.execute(
                    "SELECT chunk_id, content_hash, embedding_model FROM chunks WHERE doc_id = %s;",
                    (doc.doc_id,),
                )
                existing_hashes = {row[0]: (row[1], row[2]) for row in cur.fetchall()}

                to_upsert, skipped, stale_ids = partition_chunks_for_upsert(
                    chunks, existing_hashes, embedder.model
                )
                stats.chunks_skipped += len(skipped)

                if stale_ids:
                    cur.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s);", (stale_ids,))
                    stats.chunks_deleted += len(stale_ids)

                if to_upsert:
                    vectors = embedder.embed_texts(
                        [f"{c.section_title}\n\n{c.content}" for c in to_upsert]
                    )
                    for chunk, vector in zip(to_upsert, vectors, strict=True):
                        regconfig = "spanish" if chunk.language == "es" else "english"
                        cur.execute(
                            """
                            INSERT INTO chunks (
                                chunk_id, doc_id, section_title, section_index, chunk_index,
                                language, content, token_estimate, content_hash, embedding_model,
                                embedding, fts, metadata
                            )
                            VALUES (
                                %(chunk_id)s, %(doc_id)s, %(section_title)s, %(section_index)s,
                                %(chunk_index)s, %(language)s, %(content)s, %(token_estimate)s,
                                %(content_hash)s, %(embedding_model)s, %(embedding)s,
                                to_tsvector(%(regconfig)s::regconfig, %(fts_text)s), %(metadata)s
                            )
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                section_title = EXCLUDED.section_title,
                                section_index = EXCLUDED.section_index,
                                chunk_index = EXCLUDED.chunk_index,
                                language = EXCLUDED.language,
                                content = EXCLUDED.content,
                                token_estimate = EXCLUDED.token_estimate,
                                content_hash = EXCLUDED.content_hash,
                                embedding_model = EXCLUDED.embedding_model,
                                embedding = EXCLUDED.embedding,
                                fts = EXCLUDED.fts,
                                metadata = EXCLUDED.metadata;
                            """,
                            {
                                "chunk_id": chunk.chunk_id,
                                "doc_id": chunk.doc_id,
                                "section_title": chunk.section_title,
                                "section_index": chunk.section_index,
                                "chunk_index": chunk.chunk_index,
                                "language": chunk.language,
                                "content": chunk.content,
                                "token_estimate": chunk.token_estimate,
                                "content_hash": chunk.content_hash,
                                "embedding_model": embedder.model,
                                "embedding": vector,
                                "regconfig": regconfig,
                                "fts_text": f"{chunk.section_title} {chunk.content}",
                                "metadata": Jsonb(chunk.metadata),
                            },
                        )
                    stats.chunks_upserted += len(to_upsert)

        conn.commit()

    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return stats
