"""Pruebas unitarias offline para la Fase 2 (chunking, embeddings, idempotencia y golden set)."""

from pathlib import Path

import httpx
import pytest
import yaml
from scripts.fetch_corpus import fetch_wikipedia_extract

from wod_rag.chunking import (
    RawDocument,
    chunk_document,
    split_into_sections,
    split_section_text,
)
from wod_rag.config import PROJECT_ROOT
from wod_rag.embeddings import EmbeddingError, LiteLLMEmbedder
from wod_rag.ingest import partition_chunks_for_upsert


def test_fetch_wikipedia_extract_retries_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        httpx.Response(429, headers={"Retry-After": "0"}),
        httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "42": {
                            "title": "Squat (exercise)",
                            "extract": "A strength exercise.",
                        }
                    }
                }
            },
        ),
    ]
    request_count = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return responses.pop(0)

    monkeypatch.setattr("scripts.fetch_corpus.time.sleep", lambda _: None)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    article = fetch_wikipedia_extract(client, "en", "Squat (exercise)")

    assert request_count == 2
    assert article["title"] == "Squat (exercise)"
    assert article["content"] == "A strength exercise."


def test_split_into_sections_handles_markdown_and_wiki_and_skips_refs() -> None:
    sample = (
        "Intro text.\n"
        "== Technique ==\n"
        "Keep back neutral.\n"
        "### Breathing\n"
        "Brace the core.\n"
        "== References ==\n"
        "Should be ignored."
    )
    sections = split_into_sections(sample, default_title="Introduction")
    titles = [title for title, _ in sections]
    assert titles == ["Introduction", "Technique", "Breathing"]


def test_split_section_text_respects_max_chars_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    pieces = split_section_text(text, max_chars=200, overlap_chars=40)
    assert len(pieces) > 2
    assert all(len(piece) <= 200 for piece in pieces)


def test_chunk_document_is_deterministic() -> None:
    doc = RawDocument(
        doc_id="wp_es_test",
        title="Prueba",
        language="es",
        source_type="wikipedia",
        license="CC BY-SA 4.0",
        source_url="https://es.wikipedia.org/wiki/Prueba",
        content="## Concepto\nTexto de entrenamiento de fuerza.\n",
    )
    first = chunk_document(doc)
    second = chunk_document(doc)
    assert len(first) == 1
    assert first[0].chunk_id == second[0].chunk_id
    assert first[0].content_hash == second[0].content_hash
    assert first[0].metadata["source_url"] == "https://es.wikipedia.org/wiki/Prueba"


def test_embedder_batches_and_validates_dimension() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        payload = [{"index": i, "embedding": [0.1] * 4} for i in range(2)]
        return httpx.Response(200, json={"data": payload})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = LiteLLMEmbedder(
        base_url="http://litellm.local:4000",
        api_key="test-key",
        model="bge-m3",
        expected_dim=4,
        batch_size=2,
        client=client,
    )
    vectors = embedder.embed_texts(["hola", "hello"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 4


def test_embedder_rejects_wrong_dimension() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = LiteLLMEmbedder(
        base_url="http://litellm.local:4000",
        api_key="test-key",
        model="bge-m3",
        expected_dim=1024,
        client=client,
    )
    with pytest.raises(EmbeddingError, match="Dimensión inesperada"):
        embedder.embed_texts(["hola"])


def test_partition_chunks_for_idempotent_upsert() -> None:
    doc = RawDocument(
        doc_id="wp_en_test",
        title="Test",
        language="en",
        source_type="wikipedia",
        license="CC BY-SA 4.0",
        content="## A\nAlpha.\n## B\nBeta.\n",
    )
    chunks = chunk_document(doc)
    existing = {
        chunks[0].chunk_id: (chunks[0].content_hash, "bge-m3"),
        chunks[1].chunk_id: ("old_hash", "bge-m3"),
        "wp_en_test::99_orphan::00": ("orphan_hash", "bge-m3"),
    }
    to_upsert, skipped, stale = partition_chunks_for_upsert(chunks, existing, "bge-m3")
    assert [c.chunk_id for c in skipped] == [chunks[0].chunk_id]
    assert [c.chunk_id for c in to_upsert] == [chunks[1].chunk_id]
    assert stale == ["wp_en_test::99_orphan::00"]


def test_eval_questions_schema_and_balance() -> None:
    eval_path = Path(PROJECT_ROOT / "configs" / "eval_questions.yaml")
    data = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
    questions = data["questions"]
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    assert any(q["language"] == "es" and q["answerable"] for q in questions)
    assert any(q["language"] == "en" and q["answerable"] for q in questions)
    assert any(not q["answerable"] for q in questions)

    sources_path = Path(PROJECT_ROOT / "configs" / "corpus_sources.yaml")
    sources = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    valid_doc_ids = {item["doc_id"] for item in sources["wikipedia_sources"]}
    for q in questions:
        for doc_id in q["expected_doc_ids"]:
            assert doc_id in valid_doc_ids, f"doc_id inexistente en {q['id']}: {doc_id}"
