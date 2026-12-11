---
title: Electronic Products Search
emoji: 🐠
colorFrom: gray
colorTo: red
sdk: docker
app_port: 8000
pinned: false
short_description: Electronic Products AI Assistant
---

# CatalogSearch

An ML-routed e-commerce search and shopping assistant for electronic devices (**phones, laptops, PCs, headphones, chargers, power banks**).

An **ML intent classifier** sits at the center of the platform and decides how to serve every query:

- **`search`** (e.g. `sony wh-1000xm5`) → routed to **Classical & Hybrid IR** (TF-IDF, BM25, Dense, Weighted + RRF Fusion) returning ranked products.
- **`info`** (e.g. `which laptop is best for programming?`) → routed to a **Grounded RAG Chatbot** (constraint-aware retrieval + LLM + grounding verification) returning cited recommendations.

> The ML classifier is the central contribution of the project. Product data is already scraped in `data/raw/products.jsonl`—do not write new scrapers.

---

## Architecture

```
                         ┌──────────────────────────────┐
                         │         User Query           │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                      ┌───────────────────────────────────┐
                      │  Shared Preprocessing Pipeline    │
                      │  (normalize, tokenize, stopwords) │
                      └─────────────────┬─────────────────┘
                                        │
                                        ▼
                      ┌───────────────────────────────────┐
                      │     ML Intent Classifier (Core)   │
                      │   TF-IDF + Linguistic Features    │
                      │  (LogReg / SVM / Random Forest)   │
                      └────────┬─────────────────┬────────┘
                               │                 │
                   intent = "search"         intent = "info"
                               │                 │
                               ▼                 ▼
              ┌─────────────────────────┐  ┌──────────────────────────┐
              │   Classical & Hybrid IR │  │      RAG Chatbot         │
              │ TF-IDF · BM25 · Dense · │  │  Dense Retrieval + LLM   │
              │   Hybrid (Weighted+RRF) │  │  + Grounding Verification│
              └────────────┬────────────┘  └────────────┬─────────────┘
                           │                            │
                           └─────────────┬──────────────┘
                                         ▼
                      ┌───────────────────────────────────┐
                      │  FastAPI (/api/v1) + Monitoring   │
                      │ (query logs, confidence & drift)  │
                      └───────────────────────────────────┘
```

**Pipeline flow**: `data/raw/products.jsonl` → `clean-products` → `build-indices` → `train` (versioned model in `models/`) → `evaluate` → `serve` (FastAPI router + drift monitoring).

New contributors should start with [`notebooks/02_data_analysis.ipynb`](notebooks/02_data_analysis.ipynb) (or [`notebooks/01_data_collection.ipynb`](notebooks/01_data_collection.ipynb) for the raw schema), then walk sequentially through `03` → `06`.

---

## Improvement Roadmap & Team Tasks

The `v0.2.0` improvement plan and **5-member task division** (file ownership, action items, acceptance criteria, and sprint schedule) are documented separately in:

- [`docs/TEAM_TASKS.md`](docs/TEAM_TASKS.md)

---

## ML Workflow & Project Structure

The project follows seven modular steps, each mapped to a folder under `src/catalogsearch/` and a companion notebook:

| # | Step | Code | Notebook | Responsibility |
|---|---|---|---|---|
| 1 | Data collection | `data_collection/` | `01_data_collection` | Load scraped products (`data/raw/products.jsonl`) into Postgres; manage labeled queries. |
| 2 | Data analysis | `data_analysis/` | `02_data_analysis` | Explore catalog quality, category skew, missing values, and query distributions. |
| 3 | Data preprocessing | `preprocessing/` | `03_data_preprocessing` | Clean products, normalize text/model codes, and extract classifier features. |
| 4 | Model training | `training/` | `04_model_training` | Train/compare/tune intent classifiers (LogReg, SVM, RF) and build search indices. |
| 5 | Evaluation | `evaluation/` | `05_evaluation` | Classifier metrics (F1, confusion matrix, ROC-AUC) and IR metrics (nDCG, MAP, MRR). |
| 6 | Deployment | `deployment/` | — | Intent router, hybrid IR retriever, grounded RAG chatbot, and FastAPI backend. |
| 7 | Monitoring | `monitoring/` | `06_monitoring` | Query logging, low-confidence flagging, feedback loop, and drift detection. |

```
catalogsearch-ml/
├── data/
│   ├── raw/products.jsonl            # 4,207 scraped electronics products
│   ├── processed/                    # cleaned catalog, indices, evaluation_report.json
│   └── labeled/
│       ├── intent_queries.csv        # query,label (search | info)
│       ├── relevance_judgments.csv   # query_id,query,product_id,relevance (0-3)
│       └── benchmark_queries.json    # held-out evaluation queries
├── db/schema.sql                     # PostgreSQL schema (products, query_logs)
├── docs/
│   ├── API.md                        # REST API contract & TypeScript examples
│   └── TEAM_TASKS.md                 # Improvement roadmap & 5-member task division
├── models/                           # timestamped versioned classifiers + latest.json
├── notebooks/                        # 01–06, one per ML step
├── src/catalogsearch/
│   ├── config.py                     # central paths, thresholds, taxonomy, hyperparameters
│   ├── data_collection/              # 1
│   ├── data_analysis/                # 2
│   ├── preprocessing/                # 3
│   ├── training/                     # 4
│   ├── evaluation/                   # 5
│   ├── deployment/                   # 6
│   └── monitoring/                   # 7
├── tests/                            # pytest unit & integration tests
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt                  # full dev + notebooks + ML deps
├── requirements.prod.txt             # slim production backend deps
└── pyproject.toml
```

---

## Dataset Summary

`data/raw/products.jsonl` contains **4,207 unique products** across 8 sources with 12 fields (`product_id, title, description, brand, category, price, specs, features, image_url, source_url, rating, source`):

| Source | Products |
|---|---:|
| `ptc_computer` | 1,247 |
| `angkor_meas` | 1,085 |
| `amazon` | 981 |
| `kaggle_amazon_in` | 263 |
| `alibaba` | 258 |
| `notebookcheck` | 205 |
| `amazon_web` | 121 |
| `sunsimexco` | 47 |

**Key catalog notes**:
- 29 raw categories normalized into canonical categories (`1,966` in the 6 core target categories; `2,241` outside, led by `1,224` accessories).
- Missing values: `rating` (`2,497`), `brand` (`356` remaining `Unknown` after title inference), `price` (`106`).

---

## Setup & Running Each Stage

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Run the full pipeline stage by stage:

```bash
# 1. Validate / load raw products into PostgreSQL (use --dry-run without a DB)
python -m catalogsearch.data_collection.load_products --dry-run

# 2. Clean & normalize products into data/processed/
python -m catalogsearch.preprocessing.clean_products

# 3. Build TF-IDF, BM25, and dense search indices
python -m catalogsearch.training.build_indices

# 4. Train, compare (LogReg / SVM / RF), tune, and save versioned classifier to models/
python -m catalogsearch.training.train_classifier

# 5. Evaluate classifier (F1, confusion matrix) and IR methods (nDCG, MAP, MRR)
python -m catalogsearch.evaluation.evaluate

# 6. Serve FastAPI ML Backend
python -m catalogsearch.deployment.api --host 0.0.0.0 --port 8000 --reload
# Or with Docker Compose:
docker compose up --build

# 7. Run tests
pytest -v
```

Console script shortcuts (available after `pip install -e .`): `load-data`, `clean-products`, `build-indices`, `label-queries`, `train`, `evaluate`, `serve`.

---

## Connecting a Separate Frontend Repo

This repository serves a standalone, CORS-enabled REST API under `/api/v1` with interactive OpenAPI docs at `http://127.0.0.1:8000/docs` and schema export at `/openapi.json`:

- API contract & TypeScript examples: [`docs/API.md`](docs/API.md)
- Frontend build prompt & design system: [`FRONTEND_CONTEXT.md`](FRONTEND_CONTEXT.md)

## Adding Training Data

Append verified queries to `data/labeled/intent_queries.csv` via CLI and retrain:

```bash
python -m catalogsearch.data_collection.label_queries --query "best usb-c hub for macbook?" --label info
python -m catalogsearch.training.train_classifier
```
