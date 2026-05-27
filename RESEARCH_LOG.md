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

## [Fill after corpus build]

### Corpus statistics

| Source | Docs | Versions | Total chars |
|--------|------|----------|-------------|
| Federal Register | | | |
| Wikipedia | | | |
| Synthetic | | | |
| **Total** | | | |

---

## [Fill after Exp 1]

### Experiment 1: Point-in-Time Retrieval

**What worked:**

**What didn't work:**

**Raw numbers:**

**Next steps:**

---

## [Fill after Exp 2]

### Experiment 2: Change Detection

**What worked:**

**What didn't work:**

**Raw numbers:**

---

## [Fill after Exp 3]

### Experiment 3: Currency Checking

**What worked:**

**What didn't work:**

**Raw numbers:**

---

## [Fill after Exp 4]

### Experiment 4: Trend Analysis

**What worked:**

**What didn't work:**

**Raw numbers:**
