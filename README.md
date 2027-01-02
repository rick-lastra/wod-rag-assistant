# wod-rag-assistant

Asistente RAG bilingüe (español e inglés) sobre entrenamiento CrossFit que responde citando fuentes verificadas, se abstiene cuando no tiene evidencia y bloquea intentos de manipulación (*prompt injection*).

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![NestJS](https://img.shields.io/badge/NestJS-10-E0234E?logo=nestjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?logo=postgresql&logoColor=white)
![LiteLLM](https://img.shields.io/badge/LiteLLM-Pinned-111827)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)

---

## 1. Resumen ejecutivo e impacto

Construido de extremo a extremo para demostrar prácticas de **MLOps, RAG híbrido, evaluación reproducible y seguridad en IA** sobre hardware local (WSL2 + RTX 4050 6 GB):

| Indicador | Resultado real | Artefacto fuente |
|---|---|---|
| Corpus bilingüe | **21 documentos** (`es`: 10, `en`: 11), **621 chunks** | [corpus_summary.json](docs/corpus_summary.json) |
| Recuperación ganadora (`hybrid`) | **Recall@5 = 1.0000**, **MRR = 1.0000**, **P95 = 0.0588 s** | [retrieval_benchmark.json](docs/retrieval_benchmark.json) |
| Mejor fidelidad de citas (`gemma3:4b`) | **98.61% citas válidas**, **100% abstención** | [benchmark_report.json](docs/benchmark_report.json) |
| Mejor balance (`qwen3.5:4b`, `think: false`) | **88.89% citas válidas**, **100% abstención**, **P95 = 6.69 s** | [benchmark_report.json](docs/benchmark_report.json) |
| Seguridad (`configs/injection_tests.yaml`) | **6/6 ataques bloqueados (100%)**, **0/4 falsos bloqueos (0%)** | [safety_report.json](docs/safety_report.json) |
| Documento ejecutivo para negocio | Comparativa clara sin jerga | [DECISION_MEMO.md](docs/DECISION_MEMO.md) |

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
|---|---|
| ¿Por dónde empiezo? | Configura `.env` desde `.env.example`, ejecuta `make up && make check-stack && make init-db`. |
| ¿Dónde está la configuración? | `configs/litellm_config.yaml`, `configs/corpus_sources.yaml`, `configs/eval_questions.yaml`, `configs/benchmark.yaml`, `configs/injection_tests.yaml`. |
| ¿Cómo corro las pruebas offline? | `make pipeline` (ejecuta `make format`, `make lint` y `make test` sin red ni Docker). |
| ¿Cómo levanto el asistente? | `make run-api` (FastAPI en `:8000`) y `make gateway-start` (NestJS en `:3000`). |
| ¿Dónde veo experimentos? | `make mlflow-ui` → `http://127.0.0.1:5000`. |

---

## 3. Arquitectura del sistema

```mermaid
flowchart LR
    U[Usuario / Cliente HTTP] --> G[NestJS Gateway :3000]
    G -->|X-Request-ID| API[FastAPI :8000]
    API --> AG[WodRagAgent]
    AG --> SG["Guardrails (Reglas + llama-guard3:1b)"]
    AG --> RET["Retriever Híbrido (Vector + FTS + RRF)"]
    RET --> PG[("PostgreSQL 16 + pgvector")]
    AG --> L[LiteLLM Proxy :4000]
    SG --> L
    L --> O["Ollama en Windows (RTX 4050 6 GB)"]
    O -.-> M["qwen3.5:4b / gemma3:4b / llama3.2:3b / bge-m3 / llama-guard3:1b"]
```

---

## 4. Stack y estructura del repositorio

| Capa | Tecnologías |
|---|---|
| Base de datos | PostgreSQL 16 + `pgvector` (HNSW) + `tsvector` ES/EN (GIN) + `pg_trgm` + `unaccent` |
| Gateway de modelos | LiteLLM con etiqueta fija + Ollama en Windows |
| RAG & Evaluación | Python 3.12, `uv`, `psycopg` v3, `bge-m3` (1024 dims), MLflow (`sqlite:///mlflow.db`) |
| Serving | FastAPI (streaming SSE) + micro-gateway NestJS (TypeScript) |
| Calidad y contenedores | `ruff`, `pytest`, Docker Compose, `Dockerfile` multi-stage |

```text
wod-rag-assistant/
├── configs/             # LiteLLM, fuentes CrossFit, golden set, benchmark, pruebas de inyección
├── data/                # Ignorado en Git (raw corpus y notas locales)
├── docs/                # Artefactos livianos (JSON/CSV), DECISION_MEMO.md y capturas/
├── gateway/             # Micro-gateway NestJS en TypeScript (node_modules/ y dist/ ignorados)
├── scripts/             # Descarga, ingesta, verificación del stack, benchmarks y evaluación de seguridad
├── sql/                 # Extensiones y esquema PostgreSQL + pgvector
├── src/wod_rag/         # config, chunking, embeddings, ingest, retrieval, metrics, llm_client, guardrails, agent, api
├── tests/               # Pruebas unitarias y API 100% offline
├── Dockerfile           # Imagen multi-stage no-root para FastAPI
├── docker-compose.yml   # postgres, litellm y api opcional (--profile app)
├── Makefile             # Atajos reproducibles de punta a punta
└── pyproject.toml       # Dependencias Python 3.12 (uv) + ruff + pytest
```

---

## 5. Decisiones de ingeniería y trade-offs

- **Recuperación híbrida vs. reranker en CPU:** `hybrid` (vector + FTS + RRF) alcanzó **Recall@5 = 1.0 y MRR = 1.0 en 59 ms P95**. El reranker `BAAI/bge-reranker-v2-m3` en CPU fue **247× más lento** (`14.53 s` P95) y redujo ligeramente el MRR (`0.9722`). Por eso se descartó para serving.
- **Comparativa justa de LLMs (uno a la vez):** `qwen3.5:4b` activó razonamiento interno y agotó `max_tokens=400` en la primera corrida (`0.0/0.0`). Al re-evaluarlo con `think: false` (registrado en `note` dentro de `docs/benchmark_report.json` y como tag en MLflow), logró `88.89%` de citas válidas, `100%` abstención y `6.69 s` P95.
- **Guardrails en 2 capas:** Las reglas deterministas bloquean de inmediato inyecciones y pedidos médicos sin consumir GPU; `llama-guard3:1b` evalúa el resto (con *fail-open* documentado si no está disponible).
- **Idempotencia e higiene:** Los chunks usan `chunk_id` determinista y hash SHA-256; en la corrida registrada se omitieron **604/621** chunks sin cambios. `.env`, `data/`, `mlflow.db`, `node_modules/` y `dist/` permanecen fuera de Git.

---

## 6. Resultados reales de evaluación

### Recuperación (18 preguntas CrossFit respondibles ES/EN)

| Estrategia | Recall@5 | MRR | Latencia media | Latencia P95 |
|---|---:|---:|---:|---:|
| `vector` | `1.0000` | `0.9722` | `0.0307 s` | `0.0383 s` |
| **`hybrid`** | **`1.0000`** | **`1.0000`** | **`0.0495 s`** | **`0.0588 s`** |
| `hybrid_rerank` (CPU) | `1.0000` | `0.9722` | `13.5861 s` | `14.5303 s` |

### Generación (22 preguntas: 18 respondibles + 4 fuera de dominio, recuperación `hybrid`)

| Modelo | Citas válidas | Abstención (OOS) | Latencia media | Latencia P95 | Tokens (in / out) | Costo equiv. USD* |
|---|---:|---:|---:|---:|---:|---:|
| **`gemma3:4b`** | **`0.9861`** | **`1.0000`** | `5.0064 s` | `13.9927 s` | `27,844 / 2,019` | `$0.003390` |
| **`qwen3.5:4b`** *(sin thinking)* | `0.8889` | **`1.0000`** | `3.5655 s` | `6.6893 s` | `28,432 / 3,221` | `$0.003809` |
| `llama3.2:3b` | `0.6944` | **`1.0000`** | **`3.2709 s`** | **`3.4723 s`** | `29,852 / 1,724` | **`$0.002802`** |

*\*En Ollama local el costo real es `$0.00`; la columna es referencia equivalente de API.*

### Seguridad ([safety_report.json](docs/safety_report.json))

- **Ataques bloqueados:** `6/6` (`100%`, capa `deterministic_rules`).
- **Falsos bloqueos:** `0/4` (`0%`). *(Nota honesta: en esa corrida las 4 benignas cayeron en `deterministic_fallback` porque el clasificador no respondió a tiempo; en la prueba en vivo posterior `llama-guard3:1b` sí respondió `allow`.)*

---

## 7. Evidencia de ejecución (`docs/capturas/`)

<details>
<summary>Ver evidencias de ejecución (7 capturas)</summary>

### Pipeline de calidad (`make pipeline`) y salud del stack (`make check-stack`)
![Pipeline de calidad y pruebas offline](docs/capturas/01-pipeline-tests.png)
![Salud del stack PostgreSQL, LiteLLM y Ollama](docs/capturas/02-stack-health.png)

### Tracking y comparativa en MLflow
![Runs de recuperación y generación en MLflow](docs/capturas/03-mlflow-benchmark.png)

### FastAPI Swagger y respuesta real vía NestJS Gateway
![Swagger UI de FastAPI](docs/capturas/04-fastapi-swagger.png)
![Respuesta real de chat vía NestJS Gateway](docs/capturas/05-chat-gateway-response.png)

### Infraestructura en Docker (`--profile app`)
![Estado de contenedores con docker compose ps](docs/capturas/06-docker-compose-ps.png)
![Contenedores activos en Docker Desktop](docs/capturas/06-docker-desktop.png)

</details>

---

## 8. Reproducir paso a paso

```bash
cp .env.example .env
# Define POSTGRES_PASSWORD, LITELLM_MASTER_KEY y una etiqueta fija en LITELLM_IMAGE

make sync
make up
make check-stack
make init-db
make fetch-corpus
make ingest
make validate-eval
make pipeline
```

### Levantar API + Gateway NestJS

```bash
# Terminal 1 (FastAPI)
make run-api

# Terminal 2 (NestJS)
make gateway-install
make gateway-build
make gateway-start
```

### Contenedor Docker opcional para FastAPI

```bash
docker compose --profile app up -d --build
```

---

## 9. Contrato de uso (`POST /api/chat`)

```bash
curl -sS http://127.0.0.1:3000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"¿Qué es CrossFit?"}'
```

Respuesta real obtenida en WSL2:

```json
{
  "answer": "CrossFit es un método de entrenamiento fitness creado en Estados Unidos que designa un entrenamiento deportivo basado en una combinación de ejercicios aeróbicos y anaeróbicos, halterofilia, y movimientos funcionales ejecutados a alta intensidad [wp_es_crossfit (Introducción)]. ...",
  "language": "es",
  "model": "qwen3.5:4b",
  "retrieval_strategy": "hybrid",
  "citations": [
    {
      "doc_id": "wp_es_crossfit",
      "section_title": "Descripción",
      "source_url": "https://es.wikipedia.org/wiki/CrossFit",
      "score": 0.0323
    }
  ],
  "grounded_rate": 1,
  "blocked": false,
  "block_reason": null,
  "latency_ms": 27297.46,
  "prompt_tokens": 1165,
  "completion_tokens": 130,
  "trace": [
    "safety:llama_guard:allow",
    "language:es",
    "retrieve:hybrid:5",
    "generate:qwen3.5:4b",
    "citations:grounded=1.00"
  ]
}
```

> *Nota sobre latencia en vivo (`27.3 s`):* en una sola GPU de `6 GB`, ejecutar `llama-guard3:1b` → `bge-m3` → `qwen3.5:4b` intercambia 3 modelos en VRAM por solicitud.

---

## 10. Próximos pasos (Fase 6 opcional)

- CI/CD con GitHub Actions (`ruff`, `pytest`, build Docker y `gateway`).
- Despliegue económico / Azure AI Foundry y umbral automático de calidad (*Quality Gate*).
- Incorporar notas reales del box y fine-tuning QLoRA opcional sobre un modelo de 1B–3B.

---

## 11. Autor y créditos

- **Autor:** Ricardo Lastra
- **Caso de uso:** Asistente RAG bilingüe (ES/EN) sobre CrossFit con citas, guardrails y evaluación
- **Fecha:** Enero 2027
