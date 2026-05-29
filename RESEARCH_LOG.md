# TemporalRAG Research Log

## 2026-05-27 — System scaffold complete

### What was built
- Full project structure under `~/IEEE Edge/temporal_rag/`
- `build_corpus.py`: fetches Federal Register regulations, Wikipedia revisions, and generates synthetic policy docs via phi3:mini
- `core/document_store.py`: SQLite-backed versioned document store with point-in-time query support
- `core/temporal_embedder.py`: nomic-embed-text + temporal metadata header injection, full caching
- `core/temporal_retriever.py`: four retrieval strategies (current, at-time, cross-version, changed-chunks)
- `core/change_analyzer.py`: embedding-space semantic diff with LLM-generated summaries
- `core/query_parser.py`: regex + LLM intent classification for five temporal intents
- `core/temporal_generator.py`: specialized prompt templates per intent type
- `evaluation/metrics.py`: ROUGE-1, ROUGE-2, entity overlap, temporal accuracy — all from scratch
- `evaluation/query_dataset.py`: synthetic 200-query evaluation dataset builder
- `evaluation/evaluator.py`: full evaluation suite with baseline comparison
- `experiments/exp1_pointintime.py`: point-in-time retrieval experiment
- `experiments/exp2_change_detection.py`: semantic diff experiment
- `experiments/exp3_currency_check.py`: currency/supersession experiment
- `experiments/exp4_trend_query.py`: trend analysis experiment
- `experiments/benchmark_runner.py`: orchestrates all experiments
- `paper_notes/TemporalRAG_draft.md`: full paper outline with section stubs

### Build sequence
1. Run `build_corpus.py` to fetch and generate the document corpus (~35 docs, ~105 versions)
2. Run `python core/document_store.py --ingest` to load corpus into SQLite
3. Run `python core/temporal_embedder.py` to embed all chunks (one-time, cached)
4. Run `python evaluation/query_dataset.py` to generate evaluation queries
5. Run `python experiments/benchmark_runner.py` to execute all four experiments

### Known hardware constraints
- GPU: 2× Quadro K4200 (4GB GDDR5 each, Vulkan only, no tensor cores)
- llama.cpp server: `~/IEEE Edge/build/bin/llama-server` with `-ngl 99` for Vulkan
- Embedding via Ollama (nomic-embed-text, localhost:11434)
- phi3:mini generation: ~0.95 tok/s on this hardware

### Next steps
- [ ] Run build_corpus.py and verify corpus statistics
- [ ] Ingest corpus into DocumentStore
- [ ] Run embedding pass (will take ~10–20 minutes for full corpus)
- [ ] Generate evaluation query dataset
- [ ] Run all four experiments
- [ ] Fill in paper results tables

---

## 2026-05-27 — Corpus build + initial embed complete (partial)

### Corpus statistics (14 docs complete, 20 synthetic generating)

| Source | Docs | Versions | Chunks |
|--------|------|----------|--------|
| Federal Register | 5 | 15 | ~185 |
| Wikipedia | 9 | 45 | ~559 |
| Synthetic | 0 (generating) | — | — |
| **Current total** | **14** | **60** | **744** |

**Embedding:** 744/744 chunks embedded in 8.6 min (1.44 chunks/s via Ollama nomic-embed-text)

**What worked:**
- DocumentStore ingest: 14 docs, 60 versions, 744 chunks → SQLite in <5s
- Temporal embedding: metadata header injection confirmed — query for 1994 doc correctly scores v1 highest
- All 3 retrieval strategies smoke-tested successfully:
  - `retrieve_current`: returns latest version chunks only
  - `retrieve_at_time("1994-06-01")`: returns doc_002/v1 (1994-01-05) with superseded=True ✓
  - `retrieve_across_versions`: returns one chunk per version with correct supersession flags ✓
- QueryParser: 5/5 intent classification tests pass without LLM fallback

**What didn't work / limitations:**
- Wikipedia API returned recent revisions (days apart in 2026) for popular articles — AI, COVID, GDPR have low temporal diversity. Climate change policy (2010–2025) and Autonomous vehicles (2012–2025) are better.
- Cryptocurrency_regulation returned 0 revisions from Wikipedia API → skipped (empty dir_015 created)
- Federal Register API oldest query returned 1994 docs — date range 1994–1998 (v2/v3 LLM-generated)

**Pending:**
- [ ] Synthetic docs generating (20 docs × 3 versions, phi3:mini ~2.5h)
- [ ] Query dataset generation (running in parallel, ~112 LLM calls)
- [ ] Top-up ingest + embed for synthetic docs
- [ ] Run all 4 experiments

---

## 2026-05-28 — All 4 experiments complete

### Pipeline summary
- Query gen: 144 queries from 18 docs (query_dataset.json)
  - Intent distribution: current=36, point_in_time=36, change=36, currency=18, trend=18
- Exp 1: 9.8 s (no LLM — pure retrieval)
- Exp 2: 2403 s / 40 min (62 phi3 summaries)
- Exp 3: 1828 s / 30 min (44 currency checks)
- Exp 4: 1757 s / 29 min (36 generation calls)
- Total pipeline wall time: ~5 hours (most of that query gen, which stalled 18h overnight before recovering)

### Experiment 1: Point-in-Time Retrieval

**What worked:**
- Temporal accuracy 66.7% vs 0% baseline — clean, unambiguous headline result
- No LLM needed — timestamp filter + cosine sim is sufficient, runs in 9.8 s
- ROUGE-2 improvement +165%, entity overlap +162%

**What didn't work:**
- 33% miss rate: Wikipedia articles with close timestamps (days apart) make the point-in-time filter ambiguous

**Raw numbers:**

| Metric | TemporalRAG | Baseline |
|--------|-------------|----------|
| Temporal accuracy | 0.667 | 0.000 |
| Version precision@1 | 0.667 | 0.000 |
| Version precision@3 | 0.750 | — |
| ROUGE-1 | 0.406 | 0.341 |
| ROUGE-2 | 0.151 | 0.057 |
| Entity overlap | 0.110 | 0.042 |

---

### Experiment 2: Change Detection

**What worked:**
- 100% success rate (62/62 pairs) — robust to all version types
- Bimodal distribution finding (42% high-change, 58% low-change, 0% medium) is a genuine empirical result
- Mean semantic similarity 0.918 validates that regulatory amendments preserve most text

**What didn't work:**
- Zero "added" chunks — all new content classified as modified/removed, not added. This is a threshold artifact (MODIFIED_THRESH=0.50 is too high to classify genuinely new content as "added" when it has any partial overlap)

**Raw numbers:**
- Pairs: 62/62, elapsed: 2403 s
- Mean sim: 0.918 (std=0.077), mean magnitude: 0.467 (std=0.577)
- Chunks added: 0.00, removed: 1.37, modified: 2.21
- High change: 26, medium: 0, low: 36

---

### Experiment 3: Currency Checking

**What worked:**
- Zero false positives (FPR=0, precision=1.0) — system never wrongly flags current content
- This conservative behavior is appropriate for compliance use cases

**What didn't work:**
- Recall 0.091 — misses 20/22 superseded chunks at threshold=0.80
- Root cause: incremental amendments preserve original language, so old content scores ≥0.80 against latest version
- Lowering threshold would improve recall but hurt precision — cosine similarity alone is the wrong signal

**Raw numbers:**
- TP=2, FP=0, TN=22, FN=20
- TPR=0.091, FPR=0.000, precision=1.000, F1=0.167, accuracy=0.545

---

### Experiment 4: Trend Analysis

**What worked:**
- Largest gains of any experiment: ROUGE-1 +70%, ROUGE-2 +109%, entity overlap +137%
- Validates the core TemporalRAG hypothesis: cross-version retrieval is necessary for trend queries

**What didn't work:**
- Nothing failed — clean run, 18/18 queries answered

**Raw numbers:**

| Metric | TemporalRAG | Baseline |
|--------|-------------|----------|
| ROUGE-1 | 0.530 (±0.111) | 0.311 (±0.081) |
| ROUGE-2 | 0.113 (±0.074) | 0.054 (±0.043) |
| Entity overlap | 0.223 (±0.145) | 0.094 (±0.134) |
