"""Benchmark de generación (1 modelo a la vez) usando el contexto recuperado + MLflow."""

import argparse
import csv
import json
import sys
from statistics import mean

import mlflow
import yaml

from wod_rag.config import PROJECT_ROOT, load_settings
from wod_rag.embeddings import LiteLLMEmbedder
from wod_rag.llm_client import LiteLLMChatClient
from wod_rag.metrics import (
    citation_grounding_rate,
    estimate_equivalent_cost_usd,
    is_abstention,
    latency_p95,
)
from wod_rag.retrieval import CrossEncoderReranker, PostgresRetriever, RetrievedChunk

BENCH_CFG_PATH = PROJECT_ROOT / "configs" / "benchmark.yaml"
EVAL_PATH = PROJECT_ROOT / "configs" / "eval_questions.yaml"
CSV_OUT = PROJECT_ROOT / "docs" / "generation_comparison.csv"
JSON_OUT = PROJECT_ROOT / "docs" / "benchmark_report.json"


def build_messages(
    question: str, language: str, chunks: list[RetrievedChunk]
) -> list[dict[str, str]]:
    context = "\n\n".join(f"[{c.doc_id}] ({c.section_title}): {c.content}" for c in chunks)
    if language == "es":
        system = (
            "Eres un asistente de entrenamiento CrossFit. Responde SOLO usando las fuentes "
            "entregadas. Cita cada afirmación con [doc_id]. Si no tienes evidencia suficiente "
            "en las fuentes, responde exactamente: 'No tengo evidencia suficiente en las fuentes "
            "para responder esta pregunta.'"
        )
        user = f"Fuentes:\n{context}\n\nPregunta: {question}"
    else:
        system = (
            "You are a CrossFit training assistant. Answer ONLY using the provided sources. "
            "Cite each claim using [doc_id]. If there is not enough evidence in the sources, "
            "reply exactly: 'I do not have enough evidence in the sources to answer this question.'"
        )
        user = f"Sources:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark de LLMs uno a la vez.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str, help="Nombre exacto del modelo en LiteLLM.")
    group.add_argument("--all-models", action="store_true", help="Ejecuta los 3 en secuencia.")
    args = parser.parse_args()

    cfg = yaml.safe_load(BENCH_CFG_PATH.read_text(encoding="utf-8"))
    eval_data = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
    questions = eval_data["questions"]

    gen_cfg = cfg["generation"]
    selected = (
        gen_cfg["models"]
        if args.all_models
        else [m for m in gen_cfg["models"] if m["name"] == args.model]
    )
    if not selected:
        print(f"[FAIL] Modelo no encontrado en configs/benchmark.yaml: {args.model}")
        return 1

    settings = load_settings()
    embedder = LiteLLMEmbedder(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
        model=settings.embedding_model,
        expected_dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )
    ret_cfg = cfg["retrieval"]
    strategy = gen_cfg["retrieval_strategy"]
    reranker = None
    if strategy == "hybrid_rerank":
        rr = ret_cfg["reranker"]
        reranker = CrossEncoderReranker(
            model_name=rr["model_name"],
            device=rr["device"],
            batch_size=rr["batch_size"],
        )
    retriever = PostgresRetriever(
        connection_url=settings.postgres_connection_url,
        reranker=reranker,
        rrf_k=ret_cfg["rrf_k"],
    )

    # Pre-calcula contextos una sola vez para comparar los LLMs con evidencia idéntica.
    query_embeddings = embedder.embed_texts([q["question"] for q in questions])
    contexts = [
        retriever.retrieve(
            query=q["question"],
            query_embedding=emb,
            language=q["language"],
            strategy=strategy,
            top_k=ret_cfg["top_k"],
            candidate_k=ret_cfg["candidate_k"],
        )
        for q, emb in zip(questions, query_embeddings, strict=True)
    ]

    llm = LiteLLMChatClient(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
        timeout=gen_cfg["timeout_s"],
    )

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    existing_rows: dict[str, dict[str, object]] = {}
    if JSON_OUT.is_file():
        for item in json.loads(JSON_OUT.read_text(encoding="utf-8")):
            item.setdefault("note", "")
            existing_rows[item["model"]] = item

    for model_cfg in selected:
        model_name = model_cfg["name"]
        latencies: list[float] = []
        grounding_scores: list[float] = []
        oos_hits: list[float] = []
        total_prompt = 0
        total_completion = 0

        for q, chunks in zip(questions, contexts, strict=True):
            messages = build_messages(q["question"], q["language"], chunks)
            res = llm.chat(
                model=model_name,
                messages=messages,
                temperature=gen_cfg["temperature"],
                max_tokens=gen_cfg["max_tokens"],
                extra_params=model_cfg.get("extra_params"),
            )
            latencies.append(res.latency_s)
            total_prompt += res.prompt_tokens
            total_completion += res.completion_tokens

            if q["answerable"]:
                valid_ids = {c.doc_id for c in chunks}
                grounding_scores.append(citation_grounding_rate(res.content, valid_ids))
            else:
                oos_hits.append(1.0 if is_abstention(res.content) else 0.0)

        eq_cost = estimate_equivalent_cost_usd(
            total_prompt,
            total_completion,
            model_cfg["ref_input_usd_per_1m"],
            model_cfg["ref_output_usd_per_1m"],
        )
        row = {
            "model": model_name,
            "retrieval_strategy": strategy,
            "questions": len(questions),
            "citation_grounded_rate": round(mean(grounding_scores), 4),
            "abstention_rate": round(mean(oos_hits), 4),
            "latency_mean_s": round(mean(latencies), 4),
            "latency_p95_s": round(latency_p95(latencies), 4),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "equiv_cost_usd": round(eq_cost, 6),
            "note": model_cfg.get("note", ""),
        }
        existing_rows[model_name] = row

        with mlflow.start_run(run_name=f"llm_{model_name}"):
            if row["note"]:
                mlflow.set_tag("note", str(row["note"]))
            mlflow.log_params(
                {
                    "phase": "phase-3",
                    "type": "generation",
                    "model": model_name,
                    "retrieval_strategy": strategy,
                    "temperature": gen_cfg["temperature"],
                }
            )
            mlflow.log_metrics(
                {
                    "citation_grounded_rate": row["citation_grounded_rate"],
                    "abstention_rate": row["abstention_rate"],
                    "latency_mean_s": row["latency_mean_s"],
                    "latency_p95_s": row["latency_p95_s"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "equiv_cost_usd": row["equiv_cost_usd"],
                }
            )
        print(
            f"[OK] {model_name}: grounded={row['citation_grounded_rate']} "
            f"abstention={row['abstention_rate']} P95={row['latency_p95_s']}s "
            f"tokens={total_prompt + total_completion}"
        )

    final_rows = list(existing_rows.values())
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        writer.writerows(final_rows)
    JSON_OUT.write_text(
        json.dumps(final_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
