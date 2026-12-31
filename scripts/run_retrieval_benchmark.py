"""Benchmark de recuperación: vector vs hybrid vs hybrid_rerank con tracking en MLflow."""

import csv
import json
import sys
import time
from statistics import mean

import mlflow
import yaml

from wod_rag.config import PROJECT_ROOT, load_settings
from wod_rag.embeddings import LiteLLMEmbedder
from wod_rag.metrics import latency_p95, recall_at_k, reciprocal_rank
from wod_rag.retrieval import CrossEncoderReranker, PostgresRetriever

BENCH_CFG_PATH = PROJECT_ROOT / "configs" / "benchmark.yaml"
EVAL_PATH = PROJECT_ROOT / "configs" / "eval_questions.yaml"
CSV_OUT = PROJECT_ROOT / "docs" / "retrieval_comparison.csv"
JSON_OUT = PROJECT_ROOT / "docs" / "retrieval_benchmark.json"


def main() -> int:
    cfg = yaml.safe_load(BENCH_CFG_PATH.read_text(encoding="utf-8"))
    eval_data = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
    answerable = [q for q in eval_data["questions"] if q["answerable"]]

    settings = load_settings()
    embedder = LiteLLMEmbedder(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_master_key,
        model=settings.embedding_model,
        expected_dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )
    print(f"[INFO] Generando embeddings para {len(answerable)} preguntas...", flush=True)
    query_embeddings = embedder.embed_texts([q["question"] for q in answerable])

    ret_cfg = cfg["retrieval"]
    reranker = None
    if "hybrid_rerank" in ret_cfg["strategies"]:
        rr = ret_cfg["reranker"]
        reranker = CrossEncoderReranker(
            model_name=rr["model_name"],
            device=rr["device"],
            batch_size=rr["batch_size"],
            max_length=rr.get("max_length", 512),
        )

    retriever = PostgresRetriever(
        connection_url=settings.postgres_connection_url,
        reranker=reranker,
        rrf_k=ret_cfg["rrf_k"],
    )

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    rows: list[dict[str, object]] = []
    for strategy in ret_cfg["strategies"]:
        if strategy == "hybrid_rerank" and reranker is not None:
            print(
                f"[INFO] Cargando reranker {reranker.model_name} en {reranker.device} "
                f"(max_length={reranker.max_length})...",
                flush=True,
            )
            warmup_start = time.perf_counter()
            reranker.warmup()
            print(
                f"[INFO] Reranker listo en {time.perf_counter() - warmup_start:.2f}s",
                flush=True,
            )

        print(f"[INFO] Evaluando estrategia: {strategy}", flush=True)
        recalls: list[float] = []
        rrs: list[float] = []
        latencies: list[float] = []

        for idx, (q, emb) in enumerate(zip(answerable, query_embeddings, strict=True), start=1):
            started = time.perf_counter()
            hits = retriever.retrieve(
                query=q["question"],
                query_embedding=emb,
                language=q["language"],
                strategy=strategy,
                top_k=ret_cfg["top_k"],
                candidate_k=ret_cfg["candidate_k"],
            )
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            if strategy == "hybrid_rerank":
                print(
                    f"  [{idx}/{len(answerable)}] {q['id']} -> {elapsed:.2f}s",
                    flush=True,
                )
            retrieved_docs = [h.doc_id for h in hits]
            recalls.append(recall_at_k(retrieved_docs, q["expected_doc_ids"], k=ret_cfg["top_k"]))
            rrs.append(reciprocal_rank(retrieved_docs, q["expected_doc_ids"]))

        summary = {
            "strategy": strategy,
            "questions": len(answerable),
            "recall_at_5": round(mean(recalls), 4),
            "mrr": round(mean(rrs), 4),
            "latency_mean_s": round(mean(latencies), 4),
            "latency_p95_s": round(latency_p95(latencies), 4),
        }
        rows.append(summary)

        with mlflow.start_run(run_name=f"retrieval_{strategy}"):
            mlflow.log_params(
                {
                    "phase": "phase-3",
                    "type": "retrieval",
                    "strategy": strategy,
                    "top_k": ret_cfg["top_k"],
                    "candidate_k": ret_cfg["candidate_k"],
                    "rrf_k": ret_cfg["rrf_k"],
                }
            )
            mlflow.log_metrics(
                {
                    "recall_at_5": summary["recall_at_5"],
                    "mrr": summary["mrr"],
                    "latency_mean_s": summary["latency_mean_s"],
                    "latency_p95_s": summary["latency_p95_s"],
                }
            )
        print(
            f"[OK] {strategy}: Recall@5={summary['recall_at_5']} "
            f"MRR={summary['mrr']} P95={summary['latency_p95_s']}s"
        )

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    JSON_OUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
