"""Valida el esquema de configs/eval_questions.yaml y sus doc_ids contra PostgreSQL."""

import sys

import psycopg
import yaml

from wod_rag.config import PROJECT_ROOT, load_settings

EVAL_PATH = PROJECT_ROOT / "configs" / "eval_questions.yaml"


def main() -> int:
    """Verifica que las preguntas referencien documentos existentes en PostgreSQL."""
    data = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
    questions = data.get("questions", [])
    expected_ids = {doc_id for item in questions for doc_id in item.get("expected_doc_ids", [])}

    settings = load_settings()
    with psycopg.connect(settings.postgres_connection_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id FROM documents;")
            db_ids = {row[0] for row in cur.fetchall()}

    missing = sorted(expected_ids - db_ids)
    if missing:
        print(f"[FAIL] Faltan doc_ids en PostgreSQL: {', '.join(missing)}")
        return 1

    answerable = sum(1 for q in questions if q["answerable"])
    oos = len(questions) - answerable
    print(
        f"[OK] Golden set válido: {len(questions)} preguntas "
        f"({answerable} respondibles, {oos} fuera de dominio); "
        f"{len(expected_ids)} doc_ids verificados en PostgreSQL."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
