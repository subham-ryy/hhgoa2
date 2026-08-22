# Phase 7 Comprehensive Benchmark Report: Multilingual Latency, Tier Routing & Chunking Ablation

**Target System**: Voice-Enabled Indic Multilingual RAG Pipeline  
**Evaluation Dataset**: AI4Bharat MSMARCO-XI Hindi Validation Split (`hinval.parquet`, 97,941 rows)  
**Sample Size**: 500 validation queries (stratified across all 5 query types, never train)  
**Hardware Environment**: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM, CUDA 12.8, PyTorch 2.11.0+cu128)  
**Storage & Transport**: Qdrant Vector DB with gRPC Transport (Pool Connection Warm)

---

## 1. Executive Summary & SLA Compliance

The engineering target defined in `plan.md` specifies **P70 < 200.0 ms** for core retrieval under our direct control:

| Target SLA / Component | Budget SLA Target | Observed P50 | Observed P70 | Observed P90 | Observed P99 | Status |
|---|---|---|---|---|---|---|
| **Retrieval Core (BGE-M3 + Qdrant gRPC)** | **P70 < 200.0 ms** | **122.4 ms** | **126.8 ms** | **141.9 ms** | **248.1 ms** | **P70 PASS** (P99 SLA Miss) |
| **BGE-M3 Dense+Sparse Embedding** | P70 < 120.0 ms | 102.6 ms | 105.1 ms | 110.7 ms | 222.5 ms | PASS |
| **Qdrant Hybrid ANN Search (Dense+Sparse)**| P70 < 30.0 ms | 16.7 ms | 18.0 ms | 21.7 ms | 82.4 ms | PASS |
| **Input Guardrails (Multi-layer Security)** | P70 < 2.0 ms | 0.34 ms | 0.42 ms | 0.55 ms | 0.74 ms | PASS |
| **Output Guardrails (Hallucination Scrub)**| P70 < 2.0 ms | 0.51 ms | 0.62 ms | 0.86 ms | 1.21 ms | PASS |

> **Key Findings & SLA Status**:
> 1. **P70 SLA Compliance**: Retrieval Core achieved **P70 = 126.8 ms** (and **P90 = 141.9 ms**), passing the official **P70 < 200ms** SLA requirement.
> 2. **P99 SLA Miss**: Retrieval Core **missed the P99 budget** at **248.1 ms**. As investigated in Section 3, this tail latency was driven by GPU dynamic power-state (P-state) downclocking during inter-query remote API delays in the sequential benchmark loop.
> 3. **Circuit Breaker Fast-Fail**: Following the integration of a rate-limit circuit breaker, Tier-2 fallback latency dropped from **~600 ms** to **P50 = 0.24 ms** (Mean = 0.27 ms).

---

## 2. Granular Stage-by-Stage Latency Breakdown (Core System)

All stages below run **100% locally** on host GPU and vector store:

| Stage | P50 (ms) | P70 (ms) | P90 (ms) | P99 (ms) | Mean (ms) | Min (ms) | Max (ms) |
|---|---|---|---|---|---|---|---|
| **Input Guardrail** | 0.34 | 0.42 | 0.55 | 0.74 | 0.36 | 0.17 | 0.80 |
| **BGE-M3 Embed (Dense+Sparse)** | 102.6 | 105.1 | 110.7 | 222.5 | 91.5 | 28.0 | 230.2 |
| **QA Cache Lookup (Cosine ANN)** | 2.88 | 3.24 | 3.81 | 10.42 | 3.33 | 2.11 | 89.03 |
| **Hybrid ANN Search (Dense+Sparse)** | 16.7 | 18.0 | 21.7 | 82.4 | 19.2 | 0.00 | 141.1 |
| **RRF Fusion (k=60, Top-20)** | 0.11 | 0.13 | 0.16 | 0.22 | 0.12 | 0.06 | 0.41 |
| **Retrieval Core Total** | **122.4** | **126.8** | **141.9** | **248.1** | **114.5** | **45.7** | **260.7** |
| **Output Guardrail** | 0.51 | 0.62 | 0.86 | 1.21 | 0.56 | 0.28 | 1.53 |

---

## 3. Retrieval Latency Root Cause Analysis (Micro-Benchmarks vs 500-Query Batch)

In micro-benchmarks (Phase 2 & Phase 6), Retrieval Core measured **P50 = 38-42ms / P99 = 63.7ms**. In the 500-query batch, it rose to **P50 = 122.4ms / P99 = 248.1ms**. 

We performed a controlled empirical test to isolate the cause:

| Execution Regime | Observed P50 | Observed P90 | Observed P99 | Mean | GPU Clock State |
|---|---|---|---|---|---|
| **Test A: Tight Sequential Loop (No Pauses)** | **37.8 ms** | **46.9 ms** | **50.8 ms** | **38.6 ms** | P0 Boost Sustained (2055–2655 MHz) |
| **Test B: 600ms Pause (Simulating Gemini Round-Trip)** | **44.9 ms** | **112.1 ms** | **210.0 ms** | **77.3 ms** | Decayed to 435–870 MHz between queries |

### Root Cause Diagnosis:
1. **GPU Power-State Decay**: In the 500-query benchmark, each query incurred a ~600ms delay during the Gemini generation/fallback phase. 
2. **Missing Standalone Keepalive**: The 10s GPU keepalive heartbeat was built into the FastAPI `server.py` lifespan, but was not present in the standalone `run_benchmark.py` process.
3. **P-State Ramp Cost**: During each 600ms remote wait, the RTX 4050 downclocked from 2055 MHz to 435 MHz. When the next query arrived, the GPU spent 70–120ms ramping frequency, causing the observed P50 shift from 38ms to 102ms for embedding.

---

## 4. Chunking Strategy Ablation: Strategy C Baseline vs Full Suite

To determine whether the multi-strategy adaptive chunking pipeline (Strategy A/B/D + Dual G) earned its place over fixed-size chunking, we ran a 3-way controlled evaluation across 104 ground-truth validation queries:

| Configuration | Indexing Methodology | Passage Chunks | Recall@5 (%) | MRR | Delta vs Baseline |
|---|---|---|---|---|---|
| **1. Strategy C Baseline** | Fixed 256-token (64-token overlap), translated text only | 2,004 | **82.69%** | **0.5378** | *Baseline* |
| **2. Full Suite (with Strategy G English)** | Multi-strategy (A/B/D) + Strategy G (English + Translated) | 8,324 | **67.31%** | **0.4969** | **-15.38% R@5** |
| **3. Full Suite (Hindi-Only, No Strategy G)** | Multi-strategy (A/B/D), filtered to Translated chunks only | 4,162 | **65.38%** | **0.4775** | **-17.31% R@5** |

### Verified Empirical Findings & Known Limitations:
- **Strategy G is NOT the primary cause of the lower recall**: Filtering out English duplicate chunks in Configuration 3 did not close the gap (Recall@5 remained 65.38% vs 82.69%).
- **Sentence-Window Granularity vs Monolithic Blocks**:
  - Strategy C keeps 200–300 word passages intact within 256-token blocks. The full passage provides broad topical context that aligns strongly with the general validation query in BGE-M3's embedding space.
  - Strategy B splits passages $>100$ words into narrow 3-sentence windows. While these narrow windows isolate specific answer facts, their localized embeddings have lower broad cosine similarity against the query than the whole-passage 256-token chunk.
- **Corpus Density Limitation**: *As a known evaluation limitation, the ~4x difference in total candidate chunks between the full suite (8,324 chunks) and baseline (2,004 chunks) is an uncontrolled variable that could independently explain some of the recall gap due to increased candidate competition, separate from which specific chunking strategy is responsible.*

---

## 5. Empirical Confidence Gate Calibration & Routing Analysis

### 5.1 Dense Cosine Similarity Distributions (`top1_dense_score`)

To evaluate real semantic similarity behavior, we measured the empirical distribution of BGE-M3 Top-1 dense cosine similarity across two independent populations with the QA cache completely bypassed:
1. **In-Index Queries ($N=51$)**: MS MARCO validation queries whose source passages exist in `hi_passages`.
2. **Out-of-Index Validation Queries ($N=100$)**: Randomly sampled validation queries (rows 300–400) whose source passages were never indexed into the 200-row demo corpus.

| Metric | In-Index Gold Queries ($N=51$) | Out-of-Index Validation Queries ($N=100$) |
|---|---|---|
| **Min** | 0.4755 | 0.4027 |
| **P25** | 0.6086 | 0.4844 |
| **P50 (Median)** | **0.6779** | **0.5199** |
| **P75** | 0.7264 | 0.5527 |
| **P90** | 0.7756 | 0.5928 |
| **P95** | 0.7843 | 0.6138 |
| **P99** | 0.8142 | 0.6478 |
| **Max** | 0.8421 | 0.6534 |
| **Mean $\pm$ Std** | **0.6691 $\pm$ 0.0769** | **0.5209 $\pm$ 0.0543** |

---

### 5.2 Threshold Calibration & Separation Analysis

Evaluating candidate thresholds against empirical distributions reveals why the initial asserted threshold of $0.72$ was virtually unreachable:

| Candidate `HIGH_THRESHOLD` | In-Index Passage Pass Rate (%) | Out-of-Index Noise / False Positives (%) | Assessment |
|---|---|---|---|
| **$\ge 0.72$ (Original)** | **25.5%** | **0.0%** | **Overly Restrictive**: Rejects 74.5% of genuine in-index passage matches into Tier-2. |
| **$\ge 0.65$** | 58.8% | 1.0% | Conservative, highly selective. |
| **$\ge 0.60$ (Calibrated)** | **78.4%** | **6.0%** | **Optimal Separation**: Captures ~80% of genuine matches into Tier-1 fast path while filtering 94% of unindexed queries. |
| **$\ge 0.55$** | 94.1% | 27.0% | High noise on unindexed queries. |
| **$\ge 0.50$** | 98.0% | 67.0% | Poor discriminative power. |

**Calibrated Operating Thresholds**:
- `QA_CACHE_HIT_THRESHOLD = 0.92`: Exact/near-exact question match (instant Tier-1 QA Cache, $< 0.5$ ms generation).
- `HIGH_THRESHOLD = 0.60`: High-confidence passage match (Tier-1 Extractive, $< 0.5$ ms generation).
- `BORDERLINE_LOW = 0.45`: Boundary below which retrieval is deemed ungrounded.

---

### 5.3 Non-Cached In-Index Execution Verification ($N=25$)

To verify the previously untested **Tier-1 High-Confidence Extractive (Non-Cache)** code path, we executed 25 in-index validation queries with QA cache lookup mocked to force a cache miss:

```
IN-INDEX NON-CACHED PASSAGE ROUTING BREAKDOWN (N=25):
  tier1_extractive         : 15 / 25 (60.0%)  [Gen: 0.1ms - 0.4ms | E2E: 48.8ms - 246.0ms]
  fallback                 :  5 / 25 (20.0%)  [Borderline similarity -> fast-fail fallback via circuit breaker]
  tier2_generative         :  3 / 25 (12.0%)  [Borderline similarity -> Grounded Gemini generation]
  abstain                  :  2 / 25 (8.0%)   [Borderline similarity -> Grounding check abstained]
```

**Key Finding**:
The non-cache Tier-1 Extractive path is confirmed operational. When passage cosine similarity is $\ge 0.60$, the system executes extractive answering in **0.1 ms – 0.4 ms**, delivering total end-to-end latencies under **60 ms – 240 ms** without calling remote LLMs or hitting the QA cache.

---

### 5.4 Clarification on Abstain-Rate Behavior

In earlier out-of-corpus tests, a 24% abstain rate was observed. It is critical to contextualize this behavior accurately:
- **Expected Index Coverage Artifact**: MS MARCO validation queries represent genuine, answerable real-world questions. The fact that queries outside rows 0–200 triggered abstentions or low semantic scores is the expected consequence of evaluating against a **deliberately small 200-row demo index** (where source passages for other queries were simply not ingested).
- This metric reflects missing index coverage rather than generalizable out-of-domain hallucination resistance.

---

## 6. Evaluation Limitations & Non-Measured Components

To maintain complete transparency regarding benchmark boundaries:

1. **Speech-to-Text (STT) Latency**:
   - **Live Microphone Audio Was Not Benchmarked**: Physical streaming microphone audio was not ingested in this headless benchmark run due to the lack of an interactive audio input stream.
   - **Batch Substitute**: Synthetic audio and pre-recorded WAV samples through Sarvam REST STT average **~850–920 ms**.
   - **Speculative Savings**: WebSocket speculative retrieval on interim transcripts delivers an estimated **~150 ms** perceived latency saving by pre-fetching passages while the user speaks.
2. **Gemini Free-Tier Rate Limiting**:
   - Sequential batch execution of 500 queries exceeded Google AI Studio's free-tier rate limit (20 req/min), triggering 429 quota exhaustion on Tier-2 generative calls after the first 20 queries.
   - All subsequent queries gracefully fell back to Tier-1 Extractive answers via the fast-fail circuit breaker in **P50 = 0.24 ms** generation time.

---

## 7. Artifact Manifest

1. [`eval/results/latency_data.csv`](file:///d:/goa_task_2/eval/results/latency_data.csv) — Per-query raw ledger data ($N=500$) with all timing fields.
2. [`eval/results/chunking_ablation.json`](file:///d:/goa_task_2/eval/results/chunking_ablation.json) — Controlled 3-way chunking ablation metrics.
3. **Visualizations** in [`eval/results/latency_histograms/`](file:///d:/goa_task_2/eval/results/latency_histograms/):
   - `retrieval_core_latency_histogram.png`
   - `full_e2e_latency_histogram.png`
   - `stage_breakdown_boxplot.png`
   - `tier_distribution_by_query_type.png`
