# CatalogSearch — Improvement Roadmap & 5-Member Task Division

This document outlines the `v0.2.0` improvement roadmap for **CatalogSearch** and divides all tasks across **5 team members** with clear file ownership, measurable acceptance criteria, and a 3-phase integration schedule to minimize Git merge conflicts.

---

## Current Baseline & Known Gaps (`v0.1.0` Audit)

| Area | Current Baseline | Identified Issue | Target Goal |
|---|---|---|---|
| **Intent Classifier** | `1.00` F1 on 100 rows / 10-row benchmark | **45.8% error rate (11/24)** on realistic short/ambiguous queries due to length & `?` shortcut learning; 2/10 benchmark queries leak from `intent_queries.csv` | 500–1,000+ diverse queries, disjoint benchmark, calibrated probabilities, **<15% error** on hard queries |
| **Search & IR** | Hybrid `nDCG@10 = 0.5823`, Dense `nDCG@10 = 0.2465` | `"iphone 15 pro max"` returns 3 silicon cases; `"dense"` uses TF-IDF+SVD; `TfidfVectorizer` strips hyphens (`wh-1000xm5`, `usb-c`); price filters ignored in search; zero typo tolerance | Real semantic embeddings (`fastembed`/ONNX), fixed tokenization, accessory demotion, active price filters, hybrid **`nDCG@10 ≥ 0.75`** |
| **RAG Chatbot** | Extractive/LLM answer over 220-char descriptions | `specs` and `features` omitted from LLM context; multi-turn `history` ignored during retrieval; 2-word grounding check misses hallucinations; 2.6–4.4s unstreamed latency | Full specs/features in context, history-aware query rewriting, strict product/price grounding, SSE streaming |
| **Evaluation** | 6 IR queries (32 rows), 10 benchmark queries | Statistically noisy IR evaluation; `roc_auc` is `null` on benchmark; zero automated RAG evaluation; no CI checks | 30–50 judged IR queries, 50–100 disjoint benchmark queries, automated RAG + routing evaluation in GitHub Actions CI |
| **Backend & Monitoring** | Local JSONL/CSV files, sync handlers in `async def` | Container restarts wipe logs & `/feedback` labels (Postgres unused at runtime); blocking event loop; O(N) 4,207-item dict copies per request; full-history drift diluted by demo logs | Neon Postgres persistence, non-blocking O(1) endpoints, secured `/feedback` & `/analytics`, sliding-window statistical drift |

---

## Overview Matrix

| Member | Role | Primary Focus | Main Files Owned |
|---|---|---|---|
| **Member 1** | **Data & Intent Classifier Lead** | Fix shortcut learning, expand dataset, calibrate classifier & low-confidence routing | `data/labeled/intent_queries.csv`, `preprocessing/features.py`, `training/train_classifier.py`, `deployment/predict.py`, `deployment/router.py` |
| **Member 2** | **Catalog Cleaning & Search / IR Lead** | Fix tokenization, accessory ranking, price constraints, real dense embeddings & typo tolerance | `preprocessing/text_pipeline.py`, `preprocessing/clean_products.py`, `training/build_indices.py`, `deployment/retrieval.py` |
| **Member 3** | **RAG Chatbot & Grounding Lead** | Add specs/features to prompts, multi-turn retrieval, strict grounding & SSE streaming | `deployment/rag.py`, `docs/API.md` (chat contract), `tests/test_deployment.py` (RAG tests) |
| **Member 4** | **Evaluation, Benchmarking & QA Lead** | Fix benchmark leakage, expand qrels, add RAG & routing evaluation + CI pipeline | `data/labeled/benchmark_queries.json`, `data/labeled/relevance_judgments.csv`, `evaluation/*`, `.github/workflows/ci.yml` |
| **Member 5** | **Backend API, DB & Monitoring Lead** | Wire Postgres persistence, fix async/O(N) API bottlenecks, add auth & windowed drift detection | `deployment/api.py`, `monitoring/*`, `data_collection/load_products.py`, `db/schema.sql`, `Dockerfile`, `render.yaml`, `context.md` |

---

## Detailed Member Assignments

### Member 1 — Data & Intent Classifier Lead (Core ML) - Elite

**Goal**: Eliminate the "100% F1 illusion" so the classifier generalizes to real, messy, short, and ambiguous user queries.

**Owned files & notebooks**:
- `data/labeled/intent_queries.csv`
- `src/catalogsearch/preprocessing/features.py`
- `src/catalogsearch/training/train_classifier.py`
- `src/catalogsearch/deployment/predict.py`
- `src/catalogsearch/deployment/router.py`
- `notebooks/03_data_preprocessing.ipynb`, `notebooks/04_model_training.ipynb`
- `tests/test_training.py`

**Action Items**:
1. **Expand & harden `intent_queries.csv` (100 → 500–1,000+ rows)**:
   - Add short, punctuation-free `info` queries (`"iphone vs samsung"`, `"laptop for coding"`, `"usb-c pd meaning"`, `"gan charger worth it"`, `"phone battery tips"`).
   - Add conversational / question-phrased `search` queries (`"do you have iphone 15 pro max?"`, `"show me macbook pro m3"`, `"cheap usb-c charger under $20"`).
   - Add broad 1–2 word searches (`"laptop"`, `"headphones"`, `"power bank"`) and common typos.
2. **Fix classifier feature extraction (`preprocessing/features.py`)**:
   - Pass `token_pattern=r"(?u)[a-z0-9]+(?:-[a-z0-9]+)*"` to `TfidfVectorizer` so hyphenated model codes (`wh-1000xm5`, `usb-c`, `3-in-1`) are preserved.
   - Add `__getstate__` / `__setstate__` to `SentenceEmbeddingTransformer` so `joblib.dump` does not serialize PyTorch model weights.
   - Perform an ablation study on `QueryMetaFeatureExtractor` (`has_question_mark`, `word_count`, `char_len`) so length/punctuation shortcuts don't overpower semantics.
3. **Upgrade model representations & calibration (`training/train_classifier.py`, `deployment/predict.py`)**:
   - Evaluate lightweight semantic embeddings (e.g., `fastembed` / ONNX `all-MiniLM-L6-v2` or `bge-small-en-v1.5`) alongside TF-IDF.
   - Calibrate output probabilities (`CalibratedClassifierCV`) and return full class probabilities from `predict()` so evaluation can compute ROC-AUC and Brier score/ECE.
4. **Activate `CONFIDENCE_THRESHOLD` in routing (`deployment/router.py`)**:
   - Use `config.CONFIDENCE_THRESHOLD` (`0.60`, currently unused): when confidence falls below threshold on ambiguous queries (e.g. `"best budget earbuds under $50"`), return a hybrid response (top ranked products + concise RAG advice) or a clear low-confidence fallback.
5. **Add hard-query regression tests** in `tests/test_training.py` and save the newly trained versioned artifact in `models/`.

**Definition of Done**:
- [ ] Hard-query error rate reduced from **45.8% → <15%**.
- [ ] Zero overlap between `intent_queries.csv` and `benchmark_queries.json`.
- [ ] Calibrated probabilities (no >90% confident errors on common boundary queries).
- [ ] `CONFIDENCE_THRESHOLD` actively used in `router.py` with unit tests.

---

### Member 2 — Catalog Cleaning & Search / IR Lead - Phivath

**Goal**: Fix critical product ranking bugs (cases beating phones, ignored price limits, broken hyphen tokens, weak SVD dense search, typo failures).

**Owned files & notebooks**:
- `src/catalogsearch/preprocessing/text_pipeline.py`
- `src/catalogsearch/preprocessing/clean_products.py`
- `src/catalogsearch/training/build_indices.py`
- `src/catalogsearch/deployment/retrieval.py`
- `notebooks/02_data_analysis.ipynb`
- `tests/test_preprocessing.py`

**Action Items**:
1. **Clean catalog noise & accessory bias (`preprocessing/clean_products.py`)**:
   - Filter or flag non-consumer-electronics outliers (e.g. `$4,834` EV charging stations under `charger`, Cisco VPN routers under `accessories`).
   - Build product `search_text` with `keep_intent_words=False` so words like `"for"` in `"Silicon Case for iPhone 15 Pro Max"` stop inflating accessory matches.
   - Implement **fielded weighting** (e.g. BM25F / weighted fields giving `title`, `brand`, and `category` stronger weight than `description`) and demote `accessories` unless the query asks for an accessory (`case`, `cable`, `cover`, `stand`, `strap`).
2. **Preserve model codes & specs in indices (`preprocessing/text_pipeline.py`, `training/build_indices.py`)**:
   - Fix `TfidfVectorizer` `token_pattern=r"(?u)[a-z0-9]+(?:-[a-z0-9]+)*"` so `wh-1000xm5`, `usb-c`, and `3-in-1` stay intact in the TF-IDF vocabulary.
   - Index normalized unhyphenated variants (`wh1000xm5`, `usbc`) so users omitting hyphens still match.
   - Include `features` and untruncated (or longer, e.g. 800-char) `description` in `catalog_records.json` (coordinated with Member 3).
3. **Replace TF-IDF+SVD with real semantic dense embeddings (`training/build_indices.py`, `deployment/retrieval.py`)**:
   - Upgrade `dense_backend` from `svd` (`nDCG@10 = 0.2465`) to lightweight ONNX embeddings (`fastembed` with `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`) so synonyms (`notebook` ↔ `laptop`, `earphones` ↔ `headphones`) work reliably in Docker without heavy PyTorch dependencies.
   - Optionally add a top-20 cross-encoder reranker toggle for hybrid mode.
4. **Apply extracted query constraints & typo tolerance in search (`deployment/retrieval.py`)**:
   - Apply `max_price`, `min_price` (support `"between $X and $Y"`, `"under $X"`), `brand`, `category` (add missing `"pc"` pattern), and `budget_oriented` inside `ProductRetriever.retrieve()`, with progressive filter relaxation if zero items match.
   - Add character n-gram TF-IDF or `rapidfuzz` fuzzy fallback so misspelled queries (e.g. `"ifone 15 pro"`, `"soni wh1000xm5"`) return relevant electronics instead of random zero-overlap products.

**Definition of Done**:
- [x] `"iphone 15 pro max"` returns actual iPhones in top 3 (0 phone cases).
- [x] `"best laptop under $1000"` and `"laptop under 500"` strictly respect price and category constraints.
- [x] `'wh-1000xm5'` and `'usb-c'` exist in the TF-IDF index vocabulary.
- [x] Dense `nDCG@10` improves from **0.2465 → ≥0.55** and Hybrid `nDCG@10` improves from **0.5823 → ≥0.75**.
- [x] Typo queries (`"soni wh1000xm5"`, `"ifone 15 pro"`) return relevant top-3 matches.
Verified on the 40 judged queries in `data/labeled/relevance_judgments.csv`. Dense nDCG@10 was **0.5605** and hybrid nDCG@10 was **0.7550** with top-20 reranking enabled. All 4,207 catalog IDs remain available for evaluation. Search indexes 4,177 products after excluding 30 flagged outliers. The [catalog analysis notebook](../notebooks/02_data_analysis.ipynb) contains the acceptance queries and results.

---

### Member 3 — RAG Chatbot & Grounding Lead - Chhun Hour

**Goal**: Make informational answers genuinely accurate, spec-grounded, multi-turn aware, and fast-feeling via streaming.

**Owned files & notebooks**:
- `src/catalogsearch/deployment/rag.py`
- `docs/API.md` (chat & streaming response schema)
- `tests/test_deployment.py` (RAG & grounding tests)

**Action Items**:
1. **Enrich LLM prompt context with specs & features (`format_product_context`)**:
   - Include structured `specs` (RAM, CPU, battery, wattage, screen type) and `features` alongside title, brand, price, rating, and a fuller description snippet instead of truncating to 220 characters.
   - Ensure prompt instructions clearly distinguish missing specs ("not listed in catalog") from invented specs.
2. **Add history-aware retrieval for multi-turn conversations (`_retrieve_for_rag`)**:
   - When `history` is provided, condense/rewrite follow-up queries (e.g. Turn 1: `"best laptop for programming"` → Turn 2: `"what about under $800?"` → rewritten retrieval query: `"laptop for programming under $800"`) before calling the retriever so follow-ups don't lose product context.
3. **Strengthen hallucination & grounding checks (`check_grounding`)**:
   - Replace the current 2-word title overlap heuristic with structured grounding checks:
     - Verify referenced product titles / product IDs actually belong to `retrieved_products`.
     - Verify any cited dollar prices (`$XXX`) match (within small tolerance) the corresponding retrieved product's price.
     - Return a structured grounding detail payload (e.g., `grounded: bool`, `cited_product_ids: list[str]`).
4. **Improve LLM client efficiency, observability & streaming**:
   - Reuse a shared `httpx.AsyncClient` connection pool instead of opening a new client per request.
   - Return `used_fallback: bool` and `provider: str` in `generate_answer()` so silent fallback to `GroundedFallbackClient` is observable in logs and the UI.
   - Implement an async token-streaming method (`generate_answer_stream`) for Server-Sent Events (SSE) so Member 5 can expose `POST /api/v1/chat/stream`.

**Definition of Done**:
- [ ] `format_product_context()` includes product `specs` and `features`.
- [ ] Multi-turn follow-up test (`"what about cheaper under $800?"`) retrieves products from the prior topic's category.
- [ ] `check_grounding()` rejects hallucinated product names and fabricated prices (verified with unit tests).
- [ ] `used_fallback` and streaming generator work cleanly with unit tests and updated `docs/API.md`.

---

### Member 4 — Evaluation, Benchmarking & Quality Assurance Lead - King Vich

**Goal**: Build trustworthy, leak-free, statistically meaningful evaluation across Classifier, IR, and RAG—and enforce quality automatically in CI.

**Owned files & notebooks**:
- `data/labeled/benchmark_queries.json`
- `data/labeled/relevance_judgments.csv`
- `src/catalogsearch/evaluation/classifier_metrics.py`
- `src/catalogsearch/evaluation/ir_metrics.py`
- `src/catalogsearch/evaluation/evaluate.py`
- `notebooks/05_evaluation.ipynb`
- `tests/test_evaluation.py`
- `.github/workflows/ci.yml` *(new)*

**Action Items**:
1. **Eliminate leakage & expand `benchmark_queries.json` (10 → 50–100 queries)**:
   - Remove exact overlaps with `intent_queries.csv` (`"iPhone 15 Pro Max"`, `"sony wh-1000xm5"`).
   - Add balanced `search` and `info` queries spanning all 6 categories, short info queries, conversational search queries, price-constrained queries, and typos.
   - Add an automated test asserting **zero normalized overlap** between `intent_queries.csv` and `benchmark_queries.json`.
2. **Fix classifier evaluation metrics (`evaluation/evaluate.py`, `classifier_metrics.py`)**:
   - Pass predicted probabilities (`y_proba`) into `compute_classifier_metrics()` in `evaluate_benchmark_intent()` so `roc_auc` is computed instead of `null`.
   - Add calibration metrics (**Brier score**, **Expected Calibration Error (ECE)**) and per-slice error breakdowns (short queries, no-`?` info queries, price queries).
3. **Expand `relevance_judgments.csv` (6 queries / 32 rows → 30–50 queries / 450+ rows)**:
   - Pool top-10 candidates from BM25, TF-IDF, and Dense across 30–50 realistic queries covering all 6 target categories, price limits, and synonyms, and assign graded relevance labels (`0–3`).
   - Add statistical significance testing (paired bootstrap / t-test) when comparing retrieval methods in `05_evaluation.ipynb`.
4. **Add RAG & End-to-End Routing Evaluation (`evaluation/evaluate.py`)**:
   - Evaluate RAG retrieval Recall@5 using `expected_product_ids` from `benchmark_queries.json` (currently unused).
   - Track RAG grounding pass rate, fallback rate, citation accuracy, p50/p95 latency, and end-to-end routing error cost.
5. **Add GitHub Actions CI (`.github/workflows/ci.yml`)**:
   - Run `pytest -v`, `ruff check`, dataset validation (schema + zero train/benchmark leakage), and minimum quality gates on every Pull Request.

**Definition of Done**:
- [ ] `benchmark_queries.json` has ≥50 strictly disjoint queries; automated leakage test passes.
- [ ] `relevance_judgments.csv` has ≥30 queries with graded `0–3` judgments across all 6 target categories.
- [ ] `evaluation_report.json` includes non-null `roc_auc`, calibration metrics, IR metrics, and a new `rag_metrics` section.
- [ ] GitHub Actions CI workflow runs and passes on push / PR.

---

### Member 5 — Backend API, PostgreSQL Persistence & Drift Monitoring Lead - Mengheng

**Goal**: Make the FastAPI service fast, secure, persistent across cloud restarts, and backed by statistically sound sliding-window drift monitoring.

**Owned files & notebooks**:
- `src/catalogsearch/deployment/api.py`
- `src/catalogsearch/monitoring/query_logger.py`
- `src/catalogsearch/monitoring/drift.py`
- `src/catalogsearch/data_collection/load_products.py`
- `db/schema.sql`
- `notebooks/06_monitoring.ipynb`
- `tests/test_monitoring.py`, `tests/test_deployment.py` (API tests)
- `Dockerfile`, `render.yaml`, `context.md`

**Action Items**:
1. **Wire Neon PostgreSQL persistence (`db/schema.sql`, `monitoring/query_logger.py`, `deployment/api.py`)**:
   - Connect `query_logger.py` to write/read the existing `query_logs` table when `DATABASE_URL` is configured (falling back to `logs/query_logs.jsonl` locally).
   - Add a `feedback_labels` table in `db/schema.sql` and persist `POST /api/v1/feedback` submissions to Postgres (with file locking on local CSV fallback) so Render / Hugging Face Spaces restarts never wipe active-learning data or analytics.
2. **Fix FastAPI concurrency & O(N) performance bugs (`deployment/api.py`)**:
   - Move blocking synchronous CPU/file endpoints (`/classify`, `/search`, `/products`, `/analytics`, `/feedback`) to sync `def` (or `asyncio.to_thread()`) so they don't stall the async event loop.
   - Pre-sanitize all 4,207 products once at startup and cache a `dict[str, dict]` by `product_id` so `/health`, `/products/{product_id}`, and `/categories` stop copying 4,207 dicts on every request.
   - Expose `POST /api/v1/chat/stream` (SSE `StreamingResponse`) using Member 3's streaming generator.
3. **Harden API security & error handling (`deployment/api.py`)**:
   - Protect `POST /api/v1/feedback` and `GET /api/v1/analytics` with an optional `ADMIN_API_KEY` header check and basic rate limiting.
   - Replace `detail=str(exc)` in 500 error handlers with generic client-safe messages while logging full tracebacks server-side.
4. **Upgrade drift monitoring (`monitoring/drift.py`, `notebooks/06_monitoring.ipynb`)**:
   - Evaluate drift over a **sliding window** (e.g. last 7 days or last 200 queries, filtering out `demo-session-*` seed rows) instead of all-time logs.
   - Read baseline metrics dynamically from `models/latest.json` instead of hardcoded constants (`0.50` / `0.85`).
   - Add statistical drift tests (**KS test / PSI** on confidence distribution, **chi-squared / binomial test** on intent proportions) and an automated retrain-gating CLI check.
5. **Repo & deployment hygiene**:
   - Clean up `context.md` (currently duplicated twice with outdated folder structure) and verify `Dockerfile`, `requirements.prod.txt`, and `render.yaml` build cleanly with the new lightweight embedding dependencies.

**Definition of Done**:
- [ ] `query_logs` and `feedback_labels` persist in PostgreSQL when `DATABASE_URL` is set (and fall back cleanly when unset).
- [ ] `/products/{product_id}` is O(1); no blocking sync pandas/ML calls inside `async def` routes.
- [ ] Protected admin endpoints reject unauthorized requests; 500 errors do not leak internal exceptions.
- [ ] `detect_drift()` uses sliding windows + statistical tests + baseline from `models/latest.json`.
- [ ] Docker image builds and passes `/api/v1/health` + `pytest -v`.

---

## Coordination & Integration Plan

### Shared Files (Coordinate Before Editing)
- `src/catalogsearch/config.py`: Agree on new config constants up front (`ADMIN_API_KEY`, `DRIFT_WINDOW_DAYS`, `DENSE_EMBEDDING_MODEL`, `ACCESSORY_DEMOTION_PENALTY`).
- `requirements.txt` & `requirements.prod.txt`: Members 1 & 2 coordinate on a single lightweight embedding package (`fastembed` / `onnxruntime`) and Member 5 verifies Docker image build size.
- `src/catalogsearch/training/build_indices.py`: Member 2 keeps `features` and fuller `description` in `catalog_records.json` for Member 3's RAG context.

### Suggested 2-Week Sprint Schedule

| Phase | Timing | Activities |
|---|---|---|
| **Phase 1 — Data & Foundations** | Days 1–4 | **M1** expands `intent_queries.csv` · **M2** cleans catalog & fixes tokenization · **M4** builds disjoint `benchmark_queries.json` & starts qrels · **M5** adds Postgres tables & API perf/security fixes · **M3** adds `specs`/`features` & stronger grounding |
| **Phase 2 — Core Upgrades** | Days 5–9 | **M1** trains/calibrates classifier & low-confidence router · **M2** swaps in ONNX dense embeddings, price filters & typo fallback · **M3** implements history-aware retrieval & SSE streaming · **M4** adds RAG evaluation & CI workflow · **M5** implements windowed statistical drift & `/chat/stream` |
| **Phase 3 — Integration & Release** | Days 10–14 | Re-run full pipeline (`clean-products` → `build-indices` → `train` → `evaluate`), verify all acceptance criteria, update notebooks `02–06`, run Docker & end-to-end smoke tests, tag `v0.2.0` |

### Git Branch Convention
- `feat/m1-intent-classifier`
- `feat/m2-ir-retrieval`
- `feat/m3-rag-grounding`
- `feat/m4-eval-ci`
- `feat/m5-api-db-monitoring`
