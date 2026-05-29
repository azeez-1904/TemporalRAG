![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)

# TemporalRAG

**Version-aware retrieval-augmented generation for versioned institutional documents.**

---

## What It Does

Standard RAG systems retrieve exclusively from the latest document version, making them structurally unable to answer point-in-time historical queries or detect version-level changes. This failure mode is systematic: when all versions of a document are embedded into a shared vector space and ranked by similarity alone, the most recent version dominates retrieval because it is typically the longest and most topically dense. Earlier versions are effectively unreachable.

TemporalRAG extends RAG with a versioned document store, temporal metadata injection, and four intent-aware retrieval strategies:

- Every chunk in the store carries a `valid_from` / `valid_until` timestamp pair.
- Queries carry a `target_date` (parsed from natural language like *"as of January 1994"*).
- The retriever **filters to the temporally valid window first**, then ranks by similarity.
- A change analyzer computes embedding-space semantic diffs between version pairs, producing structured change summaries across any two dates.
- A trend analyzer assembles multi-version context to support longitudinal queries over the full document history.

The system is evaluated on four query types — point-in-time retrieval, change detection, currency checking, and trend analysis — each of which is structurally unanswerable by a vanilla RAG pipeline that lacks temporal metadata.

---

## Pipeline Architecture

```
  Documents (multiple versions)
        |
        v
  ┌─────────────────────┐
  │   build_corpus.py   │  Federal Register API, Wikipedia API, phi3:mini synthesis
  └──────────┬──────────┘
             |
             v
  ┌─────────────────────┐
  │ ingest_and_embed.py │  SQLite DocumentStore + nomic-embed-text (Ollama)
  └──────────┬──────────┘
             |
             v
  ┌──────────────────────────────────────────────────────────┐
  │                     QUERY PIPELINE                       │
  │                                                          │
  │  User Query  ──>  QueryParser  ──>  Intent + Target Date │
  │                       |                                  │
  │             ┌─────────┴─────────┐                        │
  │             |                   |                        │
  │        (temporal)          (change/trend)                │
  │             |                   |                        │
  │             v                   v                        │
  │   TemporalRetriever      ChangeAnalyzer                  │
  │   (filter by date,       (semantic diff                  │
  │    then rank by sim)      across versions)               │
  │             |                   |                        │
  │             └─────────┬─────────┘                        │
  │                       v                                  │
  │              TemporalGenerator                           │
  │         (intent-specific prompts, phi3:mini)             │
  │                       |                                  │
  │                       v                                  │
  │              Answer + Version Citations                  │
  └──────────────────────────────────────────────────────────┘
```

### Retrieval Strategies

```
  Query intent
  ├── current          ──>  retrieve_current()       (latest version only)
  ├── point_in_time    ──>  retrieve_at_time(date)   (chunks valid at target date)
  ├── change           ──>  retrieve_changed_chunks() (diff between two versions)
  ├── currency         ──>  supersession check        (is this chunk still valid?)
  └── trend            ──>  retrieve_across_versions() (all versions, sorted by date)
```

---

## Key Features

- **Point-in-time retrieval** — temporal filter applied before similarity ranking; baseline accuracy rises from 0% to 66.7% on historical queries.
- **Semantic change detection** — embedding-space cosine diff identifies modified, removed, and added chunks across any two document versions, with LLM-generated plain-language change summaries.
- **Currency checking** — detects whether a retrieved chunk has been superseded by a later version; zero false positives in evaluation.
- **Trend analysis** — multi-version context assembly enables questions like "how has this policy evolved since 2010?"; ROUGE-1 improves +70% vs single-version baseline.
- **Intent classification** — regex + phi3:mini cascade parses five temporal intent types and extracts target dates from natural language.
- **VRAM-aware design** — runs entirely on 2× 4GB Quadro K4200 GPUs (Vulkan, no tensor cores) via Ollama + llama.cpp.
- **Full result reproducibility** — all experiment outputs saved as JSON in `results/`; query dataset in `evaluation/query_dataset.json`.

---

## Novel Contributions

1. **Point-in-time retrieval** — timestamp-filtered retrieval achieves 66.7% temporal accuracy vs 0% for standard RAG on historical queries; baseline is structurally unable to return non-latest versions.
2. **Embedding-space semantic change detection** — pairwise cosine similarity matrix across version chunks identifies modified, removed, and added content; LLM-generated plain-language summaries for each pair.
3. **Currency checking with zero false positives** — supersession detection achieves precision 1.0 and FPR 0.0; conservative by design, appropriate for compliance use cases where false alarms are costly.
4. **Multi-version trend synthesis** — cross-version context assembly yields +70% ROUGE-1 and +137% entity overlap on evolution queries vs latest-only baseline.
5. **Temporal metadata injection** — prepending `[Document: {title} | Version: {version_id} | Date: {timestamp}]` to each chunk before embedding encodes temporal provenance directly into vector representations without model fine-tuning.

---

## Hardware

| Component | Spec |
|-----------|------|
| GPU 0 | NVIDIA Quadro K4200, 4 GB GDDR5, Maxwell (2014), Vulkan only |
| GPU 1 | NVIDIA Quadro K4200, 4 GB GDDR5, Maxwell (2014), Vulkan only |
| CPU | Intel Xeon E5-1620 v3 |
| RAM | 7.7 GB |
| Embedding model | nomic-embed-text via Ollama (localhost:11434) |
| Generation model | phi3:mini via Ollama (~3.5–4.4 tok/s on this hardware) |
| Inference backend | Ollama + llama.cpp with `-ngl 99` for Vulkan offload |

All inference runs under Vulkan via Ollama + llama.cpp; CUDA and tensor cores are not available on this hardware.

---

## Corpus

| Source | Docs | Versions | Date Range | Chunks |
|--------|------|----------|------------|--------|
| Federal Register | 5 | 15 | 1994–1998 | ~185 |
| Wikipedia | 9 | 45 | 2010–2026 | ~559 |
| Synthetic (phi3:mini) | 8 | 24 | 2010–2023 | ~189 |
| **Total** | **22** | **84** | **1994–2026** | **933** |

**Document topics covered:** NTIS information transfer regulations, NRC fitness-for-duty programs, FDA Freedom of Information regulations, Corporation for National Service grantmaking, Federal Maritime Commission organization, climate change policy (Wikipedia revisions), COVID-19 pandemic response, GDPR, net neutrality, facial recognition policy, carbon tax, autonomous vehicles, electronic health records, student financial aid, remote work policy, data retention, travel reimbursement.

**Query dataset:** 144 queries across 5 intent types:

| Intent | Count | Description |
|--------|-------|-------------|
| current | 36 | What does the policy say today? |
| point_in_time | 36 | What did it say as of [date]? |
| change | 36 | What changed between two versions? |
| currency | 18 | Is this chunk still current / superseded? |
| trend | 18 | How has this evolved over time? |

---

## Benchmark Results

### Experiment 1 — Point-in-Time Retrieval

![Point-in-Time Retrieval](results/fig1_pointintime.png)

**36 queries | 9.8 seconds (no LLM generation)**

*Temporal accuracy: the fraction of queries where the top-retrieved chunk comes from the document version that was actually valid at the queried date. Baseline always returns the latest version, so it scores 0.000 on every historical query.*

| Metric | TemporalRAG | Baseline | Delta |
|--------|-------------|----------|-------|
| Temporal Accuracy | **0.667** | 0.000 | +inf |
| Version Precision@1 | **0.667** | 0.000 | +inf |
| Version Precision@3 | **0.750** | — | — |
| ROUGE-1 | **0.406** | 0.341 | +19% |
| ROUGE-2 | **0.151** | 0.057 | +165% |
| Entity Overlap | **0.110** | 0.042 | +162% |

```
Temporal Accuracy
  TemporalRAG  |████████████████████████████████▌        |  0.667
  Baseline     |                                         |  0.000

Version Precision@1
  TemporalRAG  |████████████████████████████████▌        |  0.667
  Baseline     |                                         |  0.000

ROUGE-1
  TemporalRAG  |████████████████████▍                    |  0.406
  Baseline     |█████████████████▏                       |  0.341

ROUGE-2
  TemporalRAG  |███████▋                                 |  0.151
  Baseline     |██▊                                      |  0.057

Entity Overlap
  TemporalRAG  |█████▌                                   |  0.110
  Baseline     |██▏                                      |  0.042
```

---

### Experiment 2 — Change Detection

![Change Magnitude Distribution](results/fig3_change_dist.png)

**62 version pairs | 40 minutes (62 phi3:mini summaries)**

| Metric | Value |
|--------|-------|
| Pairs evaluated | 62 / 62 (100% success) |
| Mean semantic similarity | 0.918 (std=0.077) |
| Mean change magnitude | 0.467 (std=0.577) |
| Chunks modified per pair | 2.21 |
| Chunks removed per pair | 1.37 |
| Chunks added per pair | 0.00 |

**Change distribution** (62 pairs):

```
Change magnitude distribution across 62 version pairs

  High change  (> 0.50)  |█████████████████████████████████████████▊|  26 pairs  (42%)
  Medium change (0.20-0.50)|                                         |   0 pairs   (0%)
  Low change   (≤ 0.20)  |█████████████████████████████████████████████████████████▏|  36 pairs  (58%)
```

The bimodal distribution (no medium-change pairs) reflects the nature of regulatory amendment: a version either preserves nearly all original text (cosmetic or reference updates) or substantially rewrites a section.

Mean semantic similarity of 0.918 confirms that regulatory amendments are largely additive — most language is preserved across versions — which is why naive RAG without temporal filtering returns the wrong version so confidently.

---

### Experiment 3 — Currency Checking

**44 currency checks | 30 minutes**

*Currency check: given a text chunk, determine whether it has been superseded by a later version of the same document.*

| Metric | Value |
|--------|-------|
| True Positives (correctly flagged as outdated) | 2 |
| False Positives (incorrectly flagged as outdated) | 0 |
| True Negatives (correctly confirmed as current) | 22 |
| False Negatives (missed outdated chunks) | 20 |
| Precision | **1.000** |
| Recall | 0.091 |
| F1 | 0.167 |
| Accuracy | 0.545 |

The system never cries wolf (precision=1.000), but misses most superseded chunks (recall=0.091). Root cause: incremental regulatory amendments preserve much of the original language, so old chunks score ≥0.80 cosine similarity against the latest version. Cosine similarity alone is an insufficient signal for supersession detection — a future version will incorporate structural diff features.

---

### Experiment 4 — Trend Analysis

![Trend Analysis](results/fig2_trend.png)

**18 queries | 29 minutes (36 phi3:mini generation calls)**

*Trend queries ask how a document has evolved over time — e.g., "How has net neutrality policy changed since 2015?" The baseline retrieves a single version; TemporalRAG assembles multi-version context spanning the full document history.*

| Metric | TemporalRAG | Baseline | Delta |
|--------|-------------|----------|-------|
| ROUGE-1 | **0.530** (±0.111) | 0.311 (±0.081) | **+70%** |
| ROUGE-2 | **0.113** (±0.074) | 0.054 (±0.043) | **+109%** |
| Entity Overlap | **0.223** (±0.145) | 0.094 (±0.134) | **+137%** |

```
Trend Analysis — TemporalRAG vs Baseline

  ROUGE-1
    TemporalRAG  |██████████████████████████▌              |  0.530
    Baseline     |███████████████▌                         |  0.311

  ROUGE-2
    TemporalRAG  |█████▋                                   |  0.113
    Baseline     |██▋                                      |  0.054

  Entity Overlap
    TemporalRAG  |███████████▏                             |  0.223
    Baseline     |████▋                                    |  0.094
```

Trend queries produce the largest relative improvement, as single-version retrieval provides no cross-temporal signal. TemporalRAG retrieves one representative chunk per version, assembles these in chronological order, and constructs a prompt that asks the generator to synthesize change trajectories across the full document history.

---

## Setup

### Prerequisites

- Python 3.12
- [Ollama](https://ollama.ai) running locally on port 11434
- `nomic-embed-text` and `phi3:mini` pulled in Ollama:

```bash
ollama pull nomic-embed-text
ollama pull phi3:mini
```

### Install

```bash
git clone https://github.com/azeez-1904/TemporalRAG.git
cd TemporalRAG
pip install -r requirements.txt   # or pip install sentence-transformers rouge-score requests
```

### Run

```bash
# Step 1: Build corpus (Federal Register, Wikipedia, synthetic docs)
python3 build_corpus.py

# Step 2: Ingest documents into SQLite and embed all chunks
python3 ingest_and_embed.py

# Step 3: Run all four experiments end-to-end
bash run_pipeline.sh
```

Alternatively, run experiments individually:

```bash
python3 experiments/exp1_pointintime.py
python3 experiments/exp2_change_detection.py
python3 experiments/exp3_currency_check.py
python3 experiments/exp4_trend_query.py
```

Results are written to `results/exp{1..4}_*.json`.

**Expected runtimes on the K4200 hardware:**
- Corpus build: ~2.5 h (limited by phi3:mini synthetic doc generation)
- Embedding pass: ~9 min (744+ chunks via nomic-embed-text)
- Exp 1: ~10 s
- Exp 2: ~40 min
- Exp 3: ~30 min
- Exp 4: ~29 min
- Total pipeline: ~5 h

---

## File Tree

```
TemporalRAG/
├── build_corpus.py              # Fetch Federal Register + Wikipedia + synthesize docs
├── ingest_and_embed.py          # Ingest corpus into DocumentStore, embed all chunks
├── run_pipeline.sh              # Run all four experiments end-to-end
│
├── core/
│   ├── document_store.py        # SQLite versioned doc store with point-in-time query
│   ├── temporal_embedder.py     # nomic-embed-text + temporal metadata header injection
│   ├── temporal_retriever.py    # 4 retrieval strategies (current/at-time/cross-version/changed)
│   ├── change_analyzer.py       # Embedding-space semantic diff + LLM summaries
│   ├── query_parser.py          # Regex + phi3:mini intent classification (5 intents)
│   └── temporal_generator.py   # Specialized prompt templates per intent type
│
├── evaluation/
│   ├── metrics.py               # ROUGE-1, ROUGE-2, entity overlap, temporal accuracy
│   ├── query_dataset.py         # Evaluation query generator (200 queries)
│   ├── query_dataset.json       # Pre-generated 144-query evaluation dataset
│   └── evaluator.py             # Full evaluation suite with baseline comparison
│
├── experiments/
│   ├── exp1_pointintime.py      # Point-in-time retrieval experiment
│   ├── exp2_change_detection.py # Semantic diff experiment
│   ├── exp3_currency_check.py   # Currency/supersession experiment
│   ├── exp4_trend_query.py      # Trend analysis experiment
│   └── benchmark_runner.py     # Orchestrates all experiments
│
├── data/
│   ├── corpus/                  # Raw document versions (doc_001/ … doc_022/)
│   │   └── doc_NNN/
│   │       ├── metadata.json    # Source, date range, version list
│   │       └── vK_YYYY-MM-DD.txt  # Version K effective from that date
│   └── vector_store/
│       └── temporal.db          # SQLite: documents, chunks, embeddings
│
├── results/
│   ├── exp1_pointintime.json    # Full per-query results + summary statistics
│   ├── exp2_change_detection.json
│   ├── exp3_currency.json
│   └── exp4_trend.json
│
└── paper_notes/
    └── TemporalRAG_draft.md     # Paper outline and section stubs
```

---

## Core Modules

### `core/document_store.py`

SQLite-backed store where every chunk carries `(doc_id, version_id, valid_from, valid_until, embedding)`. The key query is `get_chunks_at_time(date)` — a SQL filter that returns only chunks whose `valid_from <= date < valid_until`, then applies cosine similarity ranking on the filtered set.

### `core/temporal_embedder.py`

Before calling nomic-embed-text, each chunk is prepended with a metadata header:

```
[Document: {title} | Version: {version_id} | Date: {valid_from}]
{chunk_text}
```

This injects temporal signal into the embedding space itself, so that date-bearing queries find chronologically relevant chunks even before the hard timestamp filter is applied.

### `core/temporal_retriever.py`

Four strategies dispatched by query intent:

| Strategy | Trigger | Behavior |
|----------|---------|----------|
| `retrieve_current` | intent=current | Returns latest-version chunks only |
| `retrieve_at_time` | intent=point_in_time | SQL filter to valid window, then rank |
| `retrieve_across_versions` | intent=trend | One top chunk per version, sorted by date |
| `retrieve_changed_chunks` | intent=change | Chunks whose cosine diff exceeds threshold |

### `core/change_analyzer.py`

Computes pairwise cosine similarity between chunk embeddings in adjacent versions. Chunks are classified as:
- **Removed**: in v_n, no counterpart in v_{n+1} above threshold
- **Modified**: closest match in v_{n+1} has similarity between thresholds
- **Added**: in v_{n+1}, no counterpart in v_n above threshold

Change magnitude = 1 - mean(similarity of matched pairs).

### `core/query_parser.py`

Two-stage intent classification:
1. Regex patterns for common phrasings (*"as of [date]"*, *"what changed between"*, *"how has ... evolved"*)
2. phi3:mini LLM fallback for ambiguous queries

Extracts `(intent, target_date, doc_hint)` from free-text queries.

### `core/temporal_generator.py`

Separate prompt templates per intent. Point-in-time prompts instruct the model to answer *only from the retrieved version* and cite the version date. Trend prompts provide a chronologically sorted list of version summaries and ask for a narrative synthesis.

---

## Research Context

The following repositories document the full progression of this work:

### Research Series

| Repo | Focus |
|------|-------|
| [LegacyRAG v1](https://github.com/azeez-1904/LegacyRAG) | Original VRAM-aware RAG pipeline; ROUGE-L, BM25+dense hybrid |
| [LegacyRAG v2](https://github.com/azeez-1904/LegacyRAG-v2-experiments) | Speculative decoding and INT4/INT8 quantization benchmarks on legacy GPUs |
| [PhaseRAG v3](https://github.com/azeez-1904/PhaseRAG-LegacyRAG-v3) | CPU-GPU phase splitting for memory-constrained inference |
| **TemporalRAG** (this repo) | Version-aware retrieval for evolving institutional documents |

All four systems operate under the same hardware constraint: 2× 4 GB Quadro K4200 GPUs with Vulkan-only inference, no CUDA, no tensor cores. This constraint directly shapes architectural decisions across the series. See sibling repositories for details on how memory pressure informs each system's design.

---

## Citation

If you use TemporalRAG in your research, please cite:

```bibtex
@misc{temporalrag2027,
  title   = {TemporalRAG: Version-Aware Document Intelligence for Evolving Institutional Knowledge},
  author  = {Ahmad, Azeez},
  year    = {2027},
  url     = {https://github.com/azeez-1904/TemporalRAG}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---


