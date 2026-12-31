"""Descarga artículos de Wikipedia (ES/EN) y lee notas locales hacia data/raw/documents.jsonl."""

import json
import sys
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import yaml

from wod_rag.config import PROJECT_ROOT

SOURCES_PATH = PROJECT_ROOT / "configs" / "corpus_sources.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"
NOTES_DIR = PROJECT_ROOT / "data" / "raw" / "notes"
USER_AGENT = "wod-rag-assistant/0.1 (local educational RAG project)"
MAX_REQUEST_ATTEMPTS = 5
REQUEST_INTERVAL_SECONDS = 1.0


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Respeta Retry-After; si falta, aplica backoff exponencial moderado."""
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=UTC)
                return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return min(2.0**attempt, 30.0)


def fetch_wikipedia_extract(client: httpx.Client, language: str, title: str) -> dict[str, Any]:
    """Obtiene el extracto de texto plano de una página de Wikipedia vía MediaWiki API."""
    api_url = f"https://{language}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
        "titles": title,
    }
    for attempt in range(MAX_REQUEST_ATTEMPTS):
        response = client.get(api_url, params=params)
        if response.status_code not in {429, 500, 502, 503, 504}:
            response.raise_for_status()
            break
        if attempt == MAX_REQUEST_ATTEMPTS - 1:
            response.raise_for_status()
        time.sleep(_retry_delay(response, attempt))

    pages = response.json().get("query", {}).get("pages", {})
    if not pages:
        raise ValueError(f"Sin resultados para [{language}] {title}")

    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract", "").strip():
        raise ValueError(f"Artículo no encontrado o vacío: [{language}] {title}")

    resolved_title = page["title"]
    page_url = f"https://{language}.wikipedia.org/wiki/{quote(resolved_title.replace(' ', '_'))}"
    return {
        "title": resolved_title,
        "content": page["extract"].strip(),
        "source_url": page_url,
    }


def load_personal_notes(notes_dir: Path) -> list[dict[str, Any]]:
    """Carga notas propias en Markdown si existen en data/raw/notes/*.md."""
    if not notes_dir.is_dir():
        return []
    docs: list[dict[str, Any]] = []
    fetched_at = datetime.now(UTC).isoformat()
    for note_path in sorted(notes_dir.glob("*.md")):
        lang = "en" if note_path.stem.endswith("_en") else "es"
        docs.append(
            {
                "doc_id": f"note_{note_path.stem}",
                "title": note_path.stem.replace("_", " ").title(),
                "language": lang,
                "source_type": "personal_note",
                "source_url": None,
                "license": "Personal",
                "fetched_at": fetched_at,
                "content": note_path.read_text(encoding="utf-8").strip(),
            }
        )
    return docs


def main() -> int:
    """Descarga y guarda el corpus normalizado en data/raw/documents.jsonl."""
    config = yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))
    default_license = config.get("license_default", "CC BY-SA 4.0")
    entries = config.get("wikipedia_sources", [])

    documents: list[dict[str, Any]] = []
    fetched_at = datetime.now(UTC).isoformat()
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(timeout=20.0, headers=headers) as client:
        for index, entry in enumerate(entries):
            if index:
                time.sleep(REQUEST_INTERVAL_SECONDS)
            doc_id = entry["doc_id"]
            language = entry["language"]
            title = entry["title"]
            try:
                article = fetch_wikipedia_extract(client, language, title)
            except (httpx.HTTPError, ValueError) as exc:
                print(f"[WARN] Omitiendo {doc_id} ({title}): {exc}")
                continue

            documents.append(
                {
                    "doc_id": doc_id,
                    "title": article["title"],
                    "language": language,
                    "source_type": "wikipedia",
                    "source_url": article["source_url"],
                    "license": default_license,
                    "fetched_at": fetched_at,
                    "content": article["content"],
                }
            )
            print(f"[OK] {doc_id} ({language}): {len(article['content'])} chars")

    notes = load_personal_notes(NOTES_DIR)
    documents.extend(notes)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
        for doc in documents:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(
        f"Corpus guardado en {OUTPUT_PATH} "
        f"({len(documents)} documentos; {len(notes)} notas personales)."
    )
    return 0 if documents else 1


if __name__ == "__main__":
    sys.exit(main())
