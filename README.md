# event-verifier

A hybrid streaming event detection and cross-channel verification system for unstructured Telegram news feeds.

The system groups incoming messages in a sliding time window using dense multilingual embeddings (`intfloat/multilingual-e5-base`), named entity/location extraction, and geographic conflict penalties, then computes a cross-channel confirmation index $V(C) \in [0, 1]$ to distinguish verified events from single-source rumors, advertisements, and coordinated seeding.

---

## Architecture & Project Structure

```text
event-verifier/
├── compose.yaml                # PostgreSQL + pgvector container setup
├── loader.py                   # Raw dataset downloader
├── pyproject.toml              # Project metadata and uv dependencies
├── sql/
│   └── schema.sql              # Tables (messages, events, event_messages) & HNSW indexes
└── src/
    ├── settings/               # Pydantic settings & centralized logging
    ├── preprocessing/          # JSONL validation, Markdown/URL cleaning, Parquet export
    ├── models/                 # Domain dataclasses (MessageItem, EventCluster, VerificationResult)
    ├── nlp/                    # E5 embedder, normalization dictionaries & feature extractor
    ├── storage/                # PostgreSQL repositories & binary COPY bulk ingestion
    ├── verification/           # Sliding-window hybrid clusterer & V(C) verifier
    ├── analysis/               # Ground-truth benchmark evaluation & Seaborn visualizations
    └── main.py                 # Interactive CLI (list, show, search, simulate)

```

---

## Methodology Overview

### 1. Hybrid Incremental Clustering

Messages are processed chronologically within a sliding window ($\Delta t = \pm 1\text{ day}$). Candidate clusters with cosine similarity $S_{\text{emb}} \ge 0.89$ are scored via:

$$S_{\text{hybrid}}(C, m) = 0.75 \cdot S_{\text{emb}} + 0.15 \cdot S_{\text{ent}} + 0.10 \cdot S_{\text{lex}} - P_{\text{loc}}$$

* **$S_{\text{emb}}$**: Cosine similarity of L2-normalized 768-d `multilingual-e5-base` embeddings.
* **$S_{\text{ent}}$**: Overlap of normalized locations, named entities, objects, and numeric tokens.
* **$S_{\text{lex}}$**: Jaccard similarity over 5-character word stems.
* **$P_{\text{loc}} = 0.12$**: Penalty applied when both texts specify disjoint geographic locations (preventing false merging of distinct local incidents).

### 2. Cross-Channel Confirmation Index $V(C)$

Media channels belonging to the same holding are collapsed into independent sources. For multi-source clusters ($N_{\text{src}} \ge 2$), the verification index is computed as:

$$V(C) = \text{clip}_{[0, 1]}\Big(0.50 \cdot S_{\text{src}} + 0.30 \cdot S_{\text{sem}} + 0.20 \cdot S_{\text{comm}} - 0.50 \cdot P_{\text{ad}}\Big)$$

* **$S_{\text{src}}$**: Exponential saturation over independent source count ($1 - e^{-0.50(N_{\text{src}} - 1)}$).
* **$S_{\text{sem}}$**: Mean hybrid cluster coherence minus a synchronization penalty for near-identical copy-pasted seeding.
* **$S_{\text{comm}}$**: Log-normalized count of unique commenters across cluster posts.
* **$P_{\text{ad}}$**: Penalty for promotional/giveaway markers.

Events with $V(C) \ge 0.50$ are marked as **`confirmed`**.

---

## Benchmark Results

Evaluated on 256,827 filtered Telegram posts (yielding 30,652 multi-post candidate clusters and 21,194 confirmed events) and benchmarked against 4,785 ground-truth events (32,155 matched posts):

| Method | Pairwise Precision | Pairwise Recall | Pairwise F1 | ARI | NMI |
| --- | --- | --- | --- | --- | --- |
| Baseline (Pure E5 $\ge 0.93$) | 0.289 | 0.640 | 0.398 | 0.398 | 0.929 |
| **Hybrid (E5 + Entities + Locations)** | **0.536** | **0.665** | **0.593** | **0.593** | **0.938** |

* **99.3%** (`4,751 / 4,785`) of ground-truth events were successfully confirmed (`is_verified = True`).

---

## Quickstart

### 1. Start PostgreSQL with `pgvector`

```bash
docker compose up -d
uv sync

```

### 2. Run the Full Pipeline

```bash
# 1. Clean raw JSONL files into Parquet
uv run -m src.preprocessing.run

# 2. Generate E5 embeddings and load into PostgreSQL via COPY
uv run -m src.storage.ingest

# 3. Cluster stream and compute V(C) verification scores
uv run -m src.verification.run

# 4. Run ground-truth benchmark & generate figures
uv run -m src.analysis.benchmark
uv run -m src.analysis.visualize

```

### 3. Interactive CLI Usage

```bash
# List top confirmed events in a specific location
uv run -m src.main list --status confirmed --location київ --limit 5

# Inspect event chronology and origin source
uv run -m src.main show 25386

# Semantic vector search via pgvector HNSW
uv run -m src.main search "обшуки НАБУ у генпрокурора"

# Simulate real-time processing of a new incoming post
uv run -m src.main simulate "У Києві оголосили повітряну тривогу через загрозу балістики"
```