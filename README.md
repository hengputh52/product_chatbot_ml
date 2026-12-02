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

E-commerce search for electronics (phones, laptops, PCs, headphones, chargers, power banks).
An **ML classifier** decides what each user query needs:

- **search**, e.g. `sony wh-1000xm5`, goes to classical IR (TF-IDF, BM25, hybrid) and returns ranked products.
- **info**, e.g. `which laptop is best for programming?`, goes to a RAG chatbot (dense retrieval + LLM) and returns an answer.

The classifier is the main contribution of the project. The product data is already scraped, so do not write a scraper.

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
                      │  FastAPI (/query) + Monitoring    │
                      │ (query logs, confidence & drift)  │
                      └───────────────────────────────────┘
```

**Pipeline flow**: `data/raw/products.jsonl` → `clean-products` → `build-indices` → `train` (versioned model in `models/`) → `evaluate` → `serve` (FastAPI router + drift monitoring).

New contributors should start with [`notebooks/02_data_analysis.ipynb`](notebooks/02_data_analysis.ipynb) (or `01_data_collection.ipynb` to see the raw schema), then walk sequentially through `03` → `06`.

## ML workflow

The project follows seven steps. Each step has a folder in `src/catalogsearch/`, and most have a notebook.

| # | Step | Code | Notebook | Task |
|---|---|---|---|---|
| 1 | Data collection | `data_collection/` | `01_data_collection` | Products are already scraped (see [Data](#data)). The notebook is a sample scraper for one store (ptc-computer.com.kh) that outputs the same format. |
| 2 | Data analysis | `data_analysis/` | `02_data_analysis` | Explore the catalog and the labelled queries. Find data quality problems. |
| 3 | Data preprocessing | `preprocessing/` | `03_data_preprocessing` | Clean products. Build the text pipeline. Extract classifier features. |
| 4 | Model training | `training/` | `04_model_training` | Train the classifier (Logistic Regression first, then SVM and Random Forest). Build the search indices. |
| 5 | Evaluation | `evaluation/` | `05_evaluation` | Classifier metrics (F1, confusion matrix). IR metrics (nDCG, MAP, MRR). |
| 6 | Deployment | `deployment/` | — | Route each query to search or the chatbot and serve it through a FastAPI API. |
| 7 | Monitoring | `monitoring/` | `06_monitoring` | Log queries. Track intent and confidence over time. Decide when to retrain. |

## Project structure

```
catalogsearch-ml/
├── data/
│   ├── raw/products.jsonl        # 4,207 scraped products (see Data)
│   ├── processed/                # cleaned data and indices
│   └── labeled/
│       ├── intent_queries.csv        # query,label   (search | info)
│       ├── relevance_judgments.csv   # query_id,query,product_id,relevance (0-3)
│       └── benchmark_queries.json    # held-out test queries
├── db/schema.sql                 # products table
├── models/                       # saved classifiers, one file per training run, named with a timestamp
├── notebooks/                    # 01–06, one per step
├── src/catalogsearch/
│   ├── config.py                 # all paths, thresholds, hyperparameters
│   ├── data_collection/          # 1
│   ├── data_analysis/            # 2
│   ├── preprocessing/            # 3
│   ├── training/                 # 4
│   ├── evaluation/               # 5
│   ├── deployment/               # 6
│   └── monitoring/               # 7
├── tests/
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

## Data

`data/raw/products.jsonl` holds 4,207 products scraped in the earlier `product_search_and_analysis` project.
Every record has the same 12 fields: `product_id, title, description, brand, category, price, specs,
features, image_url, source_url, rating, source`. No `product_id` appears twice.

| Source | Products |
|---|---|
| ptc_computer | 1,247 |
| angkor_meas | 1,085 |
| amazon | 981 |
| kaggle_amazon_in | 263 |
| alibaba | 258 |
| notebookcheck | 205 |
| amazon_web | 121 |
| sunsimexco | 47 |

Things to look at in steps 2–3:

- There are 29 raw categories (e.g. `smartphone`, `powerbank`, `tv`, `printer`), more than the six the project targets. Decide how to map or filter them.
- `rating` is missing in 2,497 records, `brand` in 437 and `price` in 105.

## Files to complete

| File | What it should do |
|---|---|
| `config.py` | Holds every path, threshold and hyperparameter. Nothing is hardcoded elsewhere. |
| `data_collection/load_products.py` | Reads `data/raw/products.jsonl` and saves the products to Postgres. |
| `data_collection/label_queries.py` | Adds labelled queries to `intent_queries.csv`. |
| `data_analysis/eda.py` | Reusable plots and summary tables for notebook 02. |
| `preprocessing/text_pipeline.py` | `preprocess_text(raw: str) -> str`: normalize, tokenize, remove stopwords. Used by both the classifier and search. |
| `preprocessing/clean_products.py` | Maps raw records onto the products schema. Parses prices. Normalizes categories. |
| `preprocessing/features.py` | Turns queries into classifier features (TF-IDF, embeddings). |
| `training/train_classifier.py` | Trains the classifier and saves a timestamped model to `models/`. |
| `training/build_indices.py` | Builds the TF-IDF, BM25 and dense indices over the products. |
| `evaluation/classifier_metrics.py` | Accuracy, precision, recall, F1, confusion matrix. |
| `evaluation/ir_metrics.py` | nDCG@k, MAP, P@k, R@k, MRR. |
| `evaluation/evaluate.py` | Runs every evaluation and writes a report. |
| `deployment/predict.py` | `classify_intent(query: str) -> dict`, returns `{'label': 'search'\|'info', 'confidence': float}`. |
| `deployment/retrieval.py` | `retrieve(query: str, method: str = 'hybrid', top_k: int = 10) -> list[dict]`. `method` is one of `tfidf`, `bm25`, `dense`, `hybrid`. |
| `deployment/rag.py` | `async generate_answer(query: str, history: list = None, top_k: int = 5) -> dict`, returns `{'answer', 'retrieved_products', 'grounded'}`. |
| `deployment/router.py` | `async route_query(query: str, session_id: str) -> dict`: classify, then call `retrieve` or `generate_answer`. Returns `{'intent', 'confidence', 'result'}`. |
| `deployment/api.py` | FastAPI app exposing `POST /query`. |
| `monitoring/query_logger.py` | Logs every query with its intent, confidence and latency. |
| `monitoring/drift.py` | Detects changes in intent mix or confidence and flags queries to relabel. |
| `db/schema.sql` | `CREATE TABLE products (...)`, using the schema in `context.md`. |
| `tests/test_*.py` | One test file per step. Use pytest. |

## Setup & Running Each Stage

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Run the full pipeline stage by stage (via installed console scripts or `python -m`):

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

# 6. Serve FastAPI ML Backend (for your separate frontend repo)
python -m catalogsearch.deployment.api --host 0.0.0.0 --port 8000 --reload
# Or with Docker Compose:
docker compose up --build

# 7. Run unit tests
pytest -v
```

Console script equivalents (available after `pip install -e .`): `load-data`, `clean-products`, `build-indices`, `label-queries`, `train`, `evaluate`, `serve`.

## Connecting a Separate Frontend Repo

This repository serves a standalone, CORS-enabled REST API under `/api/v1` with interactive OpenAPI docs at `http://127.0.0.1:8000/docs` and schema export at `/openapi.json`.
- API contract & TypeScript examples: [`docs/API.md`](docs/API.md)
- Frontend build prompt, structure & design system (*Rogue One* minimalist electronics theme): [`FRONTEND_CONTEXT.md`](FRONTEND_CONTEXT.md)

## Adding training data

Append new rows to `data/labeled/intent_queries.csv` (`query,label`, with label `search` or `info`) — or use the CLI helper — then retrain:

```bash
python -m catalogsearch.data_collection.label_queries --query "best usb-c hub for macbook?" --label info
python -m catalogsearch.training.train_classifier
```
