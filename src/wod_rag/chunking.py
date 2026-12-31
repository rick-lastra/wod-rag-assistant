"""Parser de secciones y fragmentación determinista para documentos ES/EN."""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

HEADING_MD_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
HEADING_WIKI_RE = re.compile(r"^(={2,4})\s*(.*?)\s*\1\s*$")
SLUG_RE = re.compile(r"[^a-z0-9]+")

SKIP_SECTIONS = {
    "references",
    "see also",
    "external links",
    "further reading",
    "notes",
    "referencias",
    "vease tambien",
    "véase también",
    "enlaces externos",
    "bibliografia",
    "bibliografía",
    "notas",
}


@dataclass(frozen=True)
class RawDocument:
    """Documento normalizado previo a la fragmentación."""

    doc_id: str
    title: str
    language: str
    source_type: str
    license: str
    content: str
    source_url: str | None = None
    fetched_at: str | None = None

    @property
    def content_hash(self) -> str:
        """Hash SHA-256 determinista del contenido normalizado."""
        return sha256_text(f"{self.title}\n{self.content.strip()}")


@dataclass(frozen=True)
class ChunkRecord:
    """Fragmento listo para embedding e inserción en PostgreSQL."""

    chunk_id: str
    doc_id: str
    section_title: str
    section_index: int
    chunk_index: int
    language: str
    content: str
    token_estimate: int
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def sha256_text(text: str) -> str:
    """Calcula el hash SHA-256 en hexadecimal."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slugify(text: str) -> str:
    """Convierte un título de sección en un slug seguro para IDs."""
    cleaned = SLUG_RE.sub("_", text.lower().strip()).strip("_")
    return cleaned[:40] or "section"


def estimate_tokens(text: str) -> int:
    """Estimación rápida y determinista de tokens (~4 caracteres por token)."""
    return max(1, (len(text) + 3) // 4) if text.strip() else 0


def split_into_sections(text: str, default_title: str = "Introducción") -> list[tuple[str, str]]:
    """Divide texto Markdown o Wikipedia (extracto plano) por encabezados de sección."""
    sections: list[tuple[str, str]] = []
    current_title = default_title
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body and current_title.lower().strip() not in SKIP_SECTIONS:
            sections.append((current_title.strip(), body))
        buffer.clear()

    for line in text.splitlines():
        md_match = HEADING_MD_RE.match(line)
        wiki_match = HEADING_WIKI_RE.match(line)
        if md_match or wiki_match:
            flush()
            current_title = (md_match.group(2) if md_match else wiki_match.group(2)).strip()
            continue
        buffer.append(line)

    flush()
    return sections


def split_section_text(text: str, max_chars: int = 1600, overlap_chars: int = 200) -> list[str]:
    """Divide una sección larga en bloques con solapamiento respetando límites de palabra."""
    if max_chars <= 0:
        raise ValueError("max_chars debe ser mayor que 0")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars debe ser >= 0 y menor que max_chars")

    normalized = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_at = normalized.rfind("\n\n", start, end)
            if split_at <= start:
                split_at = normalized.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - overlap_chars, start + 1)
        if next_start > 0 and next_start < length and normalized[next_start] != " ":
            next_space = normalized.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        start = next_start

    return chunks


def chunk_document(
    document: RawDocument,
    max_chars: int = 1600,
    overlap_chars: int = 200,
) -> list[ChunkRecord]:
    """Genera fragmentos deterministas por sección con metadatos para citas."""
    default_title = "Introducción" if document.language == "es" else "Introduction"
    sections = split_into_sections(document.content, default_title=default_title)
    records: list[ChunkRecord] = []

    for section_index, (section_title, body) in enumerate(sections):
        section_slug = slugify(section_title)
        pieces = split_section_text(body, max_chars=max_chars, overlap_chars=overlap_chars)
        for chunk_index, content in enumerate(pieces):
            chunk_id = f"{document.doc_id}::{section_index:02d}_{section_slug}::{chunk_index:02d}"
            content_hash = sha256_text(f"{document.language}\n{section_title}\n{content}")
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    section_title=section_title,
                    section_index=section_index,
                    chunk_index=chunk_index,
                    language=document.language,
                    content=content,
                    token_estimate=estimate_tokens(content),
                    content_hash=content_hash,
                    metadata={
                        "title": document.title,
                        "source_type": document.source_type,
                        "source_url": document.source_url,
                        "license": document.license,
                    },
                )
            )

    return records
