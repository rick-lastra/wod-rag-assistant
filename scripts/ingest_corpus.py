"""CLI para ingestar data/raw/documents.jsonl de forma idempotente en PostgreSQL + pgvector."""

import sys

from wod_rag.config import PROJECT_ROOT, load_settings
from wod_rag.embeddings import LiteLLMEmbedder
from wod_rag.ingest import ingest_documents, load_documents_jsonl

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "docs" / "corpus_summary.json"


def main() -> int:
    """Ejecuta la ingesta idempotente y reporta métricas."""
    if not INPUT_PATH.is_file():
        print(f"[FAIL] No existe {INPUT_PATH}. Ejecuta primero: make fetch-corpus")
        return 1

    settings = load_settings()
    documents = load_documents_jsonl(INPUT_PATH)
    embedder = LiteLLMEmbedder(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
        model=settings.embedding_model,
        expected_dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )

    stats = ingest_documents(
        connection_url=settings.postgres_connection_url,
        documents=documents,
        embedder=embedder,
        summary_path=SUMMARY_PATH,
    )
    print(
        f"[OK] Docs: {stats.documents_processed} | "
        f"Chunks total: {stats.chunks_total} | "
        f"Upserted: {stats.chunks_upserted} | "
        f"Skipped: {stats.chunks_skipped} | "
        f"Deleted: {stats.chunks_deleted}"
    )
    print(f"[OK] Resumen guardado en {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
