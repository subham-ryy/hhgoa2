# Voice-Enabled RAG System — Build Plan
### Dataset: `ai4bharat/MSMARCO-XI` · STT: Sarvam AI · Target: <200ms retrieval core

---

## 0. Reading the brief correctly (assumptions stated up front)

Before designing anything, one ambiguity had to be resolved honestly rather than gamed:

> "The full process — chunking + vector DB retrieval + everything through to final output — should complete in under 200ms."

Speech-to-text and LLM-based generation are **external, network-bound API calls**. Sarvam's own published numbers are ~150–250ms *just for transcription*, and any hosted LLM call (Claude, GPT, Groq-hosted open models) has its own time-to-first-token floor of 300ms–1.5s. No honest engineering plan can put those inside a 200ms budget end-to-end and still call it a real measurement.

**Interpretation used in this plan:** the 200ms budget applies to the part of the system that is actually ours to engineer — **query embedding → chunking-aware hybrid vector retrieval → answer assembly for the fast path**. STT and LLM-generation latency are measured and reported *separately and transparently* as their own stages, with their own SLAs, in the latency report (Section 8). This is called out explicitly rather than buried, and the architecture is specifically designed (Section 5, "Two-Tier Answering") so that the majority of real queries never need to touch the slow LLM path at all — which is both the honest solution and the more interesting engineering one.

---

## 1. Dataset analysis — what we're actually building on

Researched directly from the HF dataset card (`ai4bharat/MSMARCO-XI`, part of AI4Bharat's IndicRAGSuite, arXiv:2506.01615):

| Property | Value |
|---|---|
| Rows | 11,451,314 |
| Total size | 55.6 GB (parquet) |
| Languages | 14: Assamese, Bengali, Gujarati, **Hindi**, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Sanskrit, **Tamil**, **Telugu**, Urdu |
| Splits | train (10.1M), validation (1.37M) |
| Structure per row | `query`, `Answer`, `query_id`, `query_type` (DESCRIPTION/NUMERIC/PERSON/…), `passages{is_selected, English_passages, Translated_passages}`, `Eng_Query`, `Eng_Answer`, translation `meta` |

Key observations that directly shape the design:

1. **This is already a QA dataset, not raw documents.** Each query ships with ~10 candidate passages and an `is_selected` gold flag *and* a pre-written gold `Answer`. That gold answer is the seed for the fast-path design in Section 5.
2. **It's bilingual by construction.** Every passage exists in both `English_passages` and `Translated_passages`. This is a gift for cross-lingual retrieval (Section 3, Strategy G).
3. **All 14 languages are first-class from the start — this is a corpus-prep cost, not a runtime one.** It's worth being precise about where the "difficulty" of multi-language support actually lives, because it's not where it looks like it lives:
   - **At query time, language support is free.** Sarvam auto-detects the spoken language from the audio — there's no per-language routing, no separate API integration, no separate code path. One streaming call handles all 14 languages.
   - **The actual cost is offline, one-time, and embarrassingly parallel:** downloading each language's parquet (some hundreds of MB to a few GB each, 55.6GB total), running it through Strategies A–I (Section 3), embedding via BGE-M3 (already multilingual, no per-language model needed), and writing into per-language Qdrant collections. This is a batch job, not an architectural constraint.
   - **Indexing order (not a scope cut):** Hindi, Tamil, Telugu, Bengali ship first since they're the most-downloaded/highest-resource subsets and let us validate the pipeline fastest; the remaining 10 languages are queued right behind them using the identical, already-proven pipeline. By the time the demo is live, all 14 collections exist — the "3-language subset" some plans reach for here is unnecessary once you realize the STT layer doesn't care and the indexing pipeline is per-language-parallelizable.
   - **Per-language collection sharding in Qdrant** also means adding a 15th language later (if the dataset grows) is a config change, not a re-architecture.

---

## 2. Component decisions (with justification)

| Layer | Choice | Why |
|---|---|---|
| **Speech-to-Text** | **Sarvam AI — Saaras v3/v4, streaming WebSocket as the default mode** (batch REST kept only as a fallback) | Purpose-built for exactly the 14 languages in this dataset (all 14 fall inside Sarvam's 22 scheduled-language coverage), with **automatic language detection built in** — one integration covers all 14 languages, no per-language routing. Sub-150ms time-to-first-token, ~250ms median full-utterance latency, native code-mixed/Hinglish handling, word timestamps, diarization. Running it in **streaming mode by default** (not just as an option) is what enables the speculative-retrieval design in Section 4a — the interim partial transcripts are the whole point, not a bonus feature. ElevenLabs Scribe v2 Realtime is a strong general alternative (~150ms, 90+ languages, also streaming-capable) but is not Indic-specialized; noted as a documented fallback provider in the harness (Section 6), not the primary. |
| **Embedding model** | **BGE-M3** (BAAI, self-hosted) | Only embedding model in this comparison set that natively supports **dense + sparse + multi-vector (ColBERT-style)** retrieval from a single forward pass, covers 100+ languages including all 14 target languages, MIT-licensed, 8192-token context, self-hostable (no per-call network hop → critical for the 200ms budget). This single choice is what makes "hybrid retrieval" cheap instead of requiring two separate models. |
| **Vector DB** | **Qdrant** (embedded/local mode for dev, Docker for demo) | Rust core gives the lowest measured p99 among open vector DBs (~2–12ms at 1–10M vectors in published benchmarks); has **native sparse-vector support**, which pairs directly with BGE-M3's sparse output for true hybrid search instead of hand-rolled fusion; supports rich payload/metadata filtering needed for Section 3's metadata-aware retrieval; can run **in-process** (no network hop) for the latency-critical path. |
| **Reranker (optional, adaptive)** | **bge-reranker-v2-m3** | Only invoked when fusion-stage confidence is borderline (Section 4) — keeps it off the hot path for clearly-resolved queries, preserving the latency budget while still giving a precision boost when needed. |
| **Tier-2 generation model** | **Claude (tool-augmented, structured output)**, with Groq-hosted open models flagged as a lower-latency alternative | Needed for genuinely open-ended queries where extraction from a single passage isn't enough. Given a `search_passages` tool and a strict citation-schema, satisfying the "harness your model" requirement with real tool calls rather than a single prompt-in/text-out call. |
| **Orchestration** | Custom async Python state machine (Pydantic-typed stage I/O) | A full agent framework (LangGraph etc.) adds overhead we don't need; a typed, retryable pipeline gets us structured I/O, retries, and error recovery without paying framework tax inside the latency budget. |

---

## 3. Chunking & indexing — the "vast" strategy (build-time, not query-time)

**Important framing:** all of this runs **offline, once, at index-build time**. It has zero impact on the live 200ms query budget — that budget only covers the query-time path in Section 4. Doing the hard work here is exactly what buys us a fast, precise query-time path later.

MS MARCO passages are already short (40–200 words), so naive fixed-size chunking would genuinely be the "single naive" approach the brief tells us to avoid. Instead, nine strategies work together:

| # | Strategy | What it does | Why it earns its place |
|---|---|---|---|
| **A** | Native passage-level chunking | Each MS MARCO passage = one atomic chunk (baseline, zero information loss) | Ground truth baseline to A/B everything else against |
| **B** | Sentence-window semantic chunking | For long/merged passages: 3-sentence windows, stride 2 (33% overlap), never cuts mid-sentence | Prevents severed semantic units in longer passages |
| **C** | Fixed-size token chunking w/ overlap | 256-token chunks, 64-token (25%) overlap — uniform fallback | Normalizes embedding batch shapes; used as the "naive" control arm in evaluation, not the production default |
| **D** | Semantic (embedding-drift) chunking | Walks sentence-by-sentence; cuts a new chunk when consecutive-sentence cosine similarity drops below ~0.55 | Topic-aware splitting instead of blind token counting, for the minority of long multi-topic passages |
| **E** | Parent–child hierarchical chunking | Parent = full passage set per `query_id`; child = individual passage | Retrieval matches at precise child granularity, but can expand to sibling passages for fuller context on ambiguous queries |
| **F** | Metadata-aware chunking | Every chunk tagged: `{chunk_id, parent_query_id, language, query_type, is_selected, source_variant, token_count, chunk_strategy}` | Enables metadata **pre-filtering** before vector search (e.g., restrict to detected language before ANN) — faster *and* more precise |
| **G** | Cross-lingual dual indexing | Both `English_passages` and `Translated_passages` indexed under the same `parent_id` | Because BGE-M3 is language-agnostic, a Hindi voice query can retrieve the (often higher-fidelity) English source passage directly — avoids compounding translation error |
| **H** | Deduplication / canonicalization | MinHash near-dup detection collapses passages repeated across many queries into one canonical chunk + a provenance map back to originating `query_id`s | Same web passage is cited by dozens of MS MARCO queries — dedup shrinks corpus, speeds ANN, and cleans recall metrics |
| **I** | **QA semantic cache** (dataset-specific) | Separately indexes the gold `query` text (not the passages) mapped straight to its pre-verified gold `Answer` | This is the backbone of the sub-200ms fast path in Section 4 — a near-duplicate/paraphrased incoming query resolves via query-to-query nearest neighbor with near-zero hallucination risk |

A lightweight **chunking-strategy router** decides B vs. C vs. D per passage at build time based on length/topic-drift heuristics; the resulting corpus is embedded once (dense + sparse via BGE-M3) and written into two Qdrant collections per language: `qa_cache` (Strategy I) and `passages` (Strategies A/B/D/E/F/G merged, disambiguated by the `chunk_strategy` metadata field).

---

## 4. Query-time retrieval pipeline (the part that must hit <200ms)

```
query text (from STT)
      │
      ▼
[1] BGE-M3 encode → dense vector + sparse vector          (~15–25ms, self-hosted, batch=1)
      │
      ▼
[2] QA-cache lookup (Strategy I collection)                (~2–5ms, small collection)
      │  cosine ≥ 0.92 ──────────────► TIER-1: return gold Answer directly (done, <60ms total)
      │  else continue
      ▼
[3] Metadata pre-filter (language, optional query_type)    (built into Qdrant payload filter, ~free)
      ▼
[4] Hybrid ANN: dense HNSW top-50  +  sparse top-50         (~10–15ms combined, Qdrant native hybrid)
      ▼
[5] Reciprocal Rank Fusion → top-20                         (~1–2ms, in-process)
      ▼
[6] Confidence gate on fused top-1 score
      │  high confidence ─────────────► TIER-1: extractive answer from top passage/gold Answer field
      │  borderline ──► [7] adaptive rerank (bge-reranker-v2-m3, top-20→top-5)   (~10–20ms)
      │  low confidence ─► ABSTAIN or hand off to Tier-2 generation (Section 5/8, separate SLA)
      ▼
[8] Output guardrail check (Section 7) → final response assembly
```

**Realistic budget for steps 1–8 (Tier-1 path):** ~45–90ms on modest self-hosted CPU/GPU hardware, well inside the 200ms target, with headroom for guardrail checks. This is the number the latency report in Section 8 will validate empirically, not just estimate.

---

## 4a. Streaming ASR + speculative retrieval — starting before the user finishes talking

This is a core architectural decision, not a stretch goal, because it directly attacks the part of the pipeline we *can't* get under 200ms on its own: STT. If retrieval only starts after the full utterance is transcribed, the user waits for STT latency *and then* retrieval latency, serially. Running them in parallel, using the fact that ASR streams interim results while the user is still speaking, removes STT from the critical path almost entirely.

**How it works:**

```
User speaking: "what is the capital of ... maharashtra"
                │
    t=0ms       │ WebSocket opens to Sarvam streaming endpoint, audio frames sent as captured
    t=180ms      "what is the"                     ← interim transcript #1 (below firing threshold, ignored)
    t=420ms      "what is the capital of"           ← interim transcript #2 (≥4 words, entity-shaped) → FIRE
                                                        speculative embed + retrieval starts NOW, in parallel
                                                        with the user still talking
    t=650ms      "what is the capital of maha-"      ← interim transcript #3 → debounced (150ms window, no re-fire yet)
    t=900ms      "what is the capital of maharashtra" + end-of-utterance (VAD) signal
                                                        → final transcript locked in
                                                        → if it matches the speculative query closely enough,
                                                          reuse the in-flight/completed retrieval result
                                                        → if it diverged, cancel + re-fire retrieval on final text
    t=910–950ms  Tier-1 answer already assembled → returned essentially the instant the user stops talking
```

**Design rules for when to fire speculatively:**

- **Trigger condition:** fire the first speculative retrieval once the interim transcript has ≥4 words *or* contains a recognizable entity/noun phrase — whichever comes first. Firing on 1–2 words wastes a retrieval call on noise.
- **Debounce:** interim transcripts can flicker as Sarvam corrects earlier words. A 150ms debounce window prevents re-firing retrieval on every minor correction — only a *meaningfully changed* interim transcript triggers a new speculative pass.
- **Cancellation:** each speculative retrieval is an `asyncio` task with a cancellation token. If the next interim transcript diverges enough from the one that triggered it (e.g., cosine similarity between old and new partial-query embeddings drops below a threshold), the in-flight retrieval is cancelled and a new one fires — this is standard speculative-execution hygiene, not a special case.
- **Commit on end-of-utterance:** Sarvam's streaming API emits a VAD-based "speech ended" event. That's the trigger to lock in the final transcript, compare it against whatever speculative result is in flight/completed, and either reuse it (near-instant response) or run one final, cheap retrieval pass on the true final text (still fast, since embedding + retrieval is already sub-100ms per Section 4).

**Effect on perceived latency:** the pipeline's actual compute increasingly overlaps with the user's own speaking time. For a typical 1–2 second question, this can make the answer feel like it arrives the *instant* the user stops talking, rather than 300–800ms after — even though the underlying per-stage numbers in Section 8 haven't changed. This is why Section 8 reports both the raw stage latencies *and* a separate "perceived latency" metric (time from end-of-utterance to final answer) which is the number that actually matters for a voice UX.

**Harness implications (ties into Section 6):** the orchestrator's state machine needs a `SPECULATIVE_RETRIEVAL` state that can be entered multiple times per request, cancelled, and reconciled against a final `COMMITTED` state — this is exactly the kind of structured control flow the "harness, not raw prompt-in/text-out" requirement is asking for, and it's a genuinely necessary piece of engineering here, not decoration.

---

## 5. Two-tier answering — why this is the real unlock

**Tier 1 — Extractive / semantic-cache path (fast, deterministic, ~sub-200ms core):**
Used when the QA-cache hit is strong, or the top fused passage carries the `is_selected` gold flag with high similarity. Returns the dataset's own verified answer (or a lightly templated extraction from the top passage) with zero LLM call. This is the majority path for a well-populated corpus, because MS MARCO queries cluster heavily around common question phrasings.

**Tier 2 — Grounded generative path (slower, measured separately):**
Used only when retrieval confidence is genuinely low or the query doesn't match anything in the QA cache — i.e., queries that need real synthesis across multiple passages. This is where the LLM is **harnessed**, not called raw:

- The model is given a `search_passages` tool it can invoke *again* with a refined query if the first retrieval set looks insufficient (real tool-calling, not prompt-in/text-out).
- Output is forced into a strict schema: `{answer, citations: [chunk_id...], confidence, abstain: bool}`.
- If schema validation fails, the harness retries once with a corrective instruction before falling back to Tier-1's best-effort extractive answer.
- Every Tier-2 answer runs through the grounding check in Section 7 before being returned.

This tiering is what lets the system be simultaneously fast (for the common case) *and* capable of real synthesis (for the hard case) — and it lets us report latency honestly instead of hiding a 1-second LLM call inside a "200ms" number.

---

## 6. Harness design (structured orchestration, not a single call)

| Requirement | How it's satisfied |
|---|---|
| **Structured I/O** | Every stage exchanges Pydantic-typed objects: `AudioInput → TranscriptionResult{text, lang, confidence, latency_ms} → GuardrailVerdict → RetrievalResult{chunks, scores, strategy_used, latency_ms} → AnswerResult{text, tier, grounded, citations, confidence, latency_ms}`. Nothing crosses a stage boundary as an unvalidated string. |
| **Tool calls** | Tier-2 generation exposes `search_passages` (refine retrieval) and a structured `submit_answer` tool with a strict citation schema — the model must call tools rather than free-write. |
| **Retries** | STT: 2 retries with exponential backoff (100ms → 300ms), degrading to Sarvam's "Fast" mode on second failure. LLM generation: 2 retries with jittered backoff; schema-validation failures trigger one corrective re-prompt. Vector DB: circuit-breaker wrapped even though local calls rarely fail. |
| **Error recovery / fallback chain** | Tier-2 LLM failure → fall back to best-effort Tier-1 extractive answer flagged as lower-confidence → total failure → graceful "unable to answer" response with a logged `trace_id`, never a raw exception to the user. |
| **Timeouts** | Per-stage soft budgets (retrieval core: 200ms, STT: 2s, Tier-2 generation: 4s) enforced via `asyncio.wait_for`, with a global request-level hard timeout returning a partial/degraded response instead of hanging. |
| **Speculative execution control** | A `SPECULATIVE_RETRIEVAL` state (Section 4a) that can be entered multiple times per request as interim ASR transcripts arrive, each instance cancellable via a token, reconciled against the final `COMMITTED` transcript on end-of-utterance. This is real concurrent state management, not just sequential retries. |
| **Observability** | Every stage timestamped with `time.perf_counter()`, correlated by `trace_id`, written to a structured latency ledger — this ledger is exactly what feeds Section 8's P50/P70/P100 report. |

---

## 7. Guardrails — knowing when *not* to answer

| Layer | Check | Behavior on failure |
|---|---|---|
| **Input — ASR quality gate** | STT confidence below threshold or empty transcript | Ask the user to repeat; never pass a low-confidence transcript downstream |
| **Input — safety filter** | Lightweight classifier / keyword + moderation pass on the transcribed text | Politely refuse, skip retrieval entirely, log the refusal |
| **Input — domain gate** | Max similarity between query embedding and corpus below an "in-domain" threshold | Respond "outside what I have information on" instead of forcing a weak retrieval |
| **Retrieval — minimum score threshold** | Fused/reranked top score below a floor | Do not pass low-relevance chunks into generation — the #1 cause of RAG hallucination |
| **Retrieval — redundancy suppression** | Near-duplicate chunks in the candidate set | Collapse before context assembly so the LLM isn't anchored on repeated text |
| **Generation — grounding / hallucination check** | Fast entailment/overlap check between each generated sentence and its cited chunk | If not entailed: one regeneration attempt with a stricter "only from context" instruction, else fall back to Tier-1 or abstain |
| **Generation — explicit abstention** | Confidence gates fail at any stage | Model must say "I don't have grounded information for that" rather than guess — this behavior is specifically tested (below) |
| **Output — final scrub** | Profanity / PII pass on the final answer text | Redact/decline before returning |

**Guardrail evaluation set (built alongside the pipeline, not an afterthought):** a labeled held-out set covering (a) in-domain answerable queries, (b) off-topic queries, (c) unsafe/inappropriate queries, (d) adversarial or prompt-injection-style voice inputs, (e) deliberately ambiguous/low-confidence queries. We report abstention precision/recall and false-answer rate on this set — this is the concrete evidence that "the system knows when not to answer," not just a claim.

---

## 8. Latency analytics — methodology for P50/P70/P100

**Sample:** ≥500 queries, stratified across **all 14 languages** (weighted toward Hindi/Tamil/Telugu/Bengali as the highest-volume indexed collections, with at least ~20 queries per remaining language for coverage) and the dataset's `query_type` categories, drawn from the validation split (never train, to avoid any accidental index leakage). A separate smaller batch (~50) uses real live-microphone recordings rather than pre-recorded audio, specifically to capture genuine Sarvam network variance.

**Perceived latency (Section 4a):** in addition to the per-stage breakdown below, we separately report **time from end-of-utterance (VAD signal) to final answer** — this is the number that reflects what the speculative-retrieval design actually buys the user, and it's expected to be meaningfully lower than "STT total + retrieval total" summed naively, since the two increasingly overlap.

**What gets measured, and reported separately (per Section 0's honesty principle):**

| Stage | Reported percentiles | Notes |
|---|---|---|
| STT (Sarvam) | P50 / P70 / P100 | External network call; reported honestly, not folded into the "under 200ms" claim |
| Query embedding (BGE-M3) | P50 / P70 / P100 | Self-hosted, in-budget |
| Vector retrieval (hybrid ANN + fusion + optional rerank) | P50 / P70 / P100 | **This is the stage the 200ms target governs** |
| Guardrail checks (input + output) | P50 / P70 / P100 | In-budget, sub-5ms typically |
| Tier-1 answer assembly | P50 / P70 / P100 | Included in the <200ms core number |
| Tier-2 LLM generation (when invoked) | P50 / P70 / P100 | External call, reported separately, with the % of queries that actually needed Tier-2 also reported |
| **Retrieval-core end-to-end** (embed→retrieve→Tier-1 assemble) | P50 / P70 / P100 | This is the number validated against the <200ms requirement |
| **Full voice-to-answer end-to-end** (STT→…→final output, both tiers) | P50 / P70 / P100 | Reported for completeness, honestly labeled as bounded by external API latency |

Note: P100 is the observed maximum in the sample rather than a formal statistical percentile — stated explicitly in the report so the number isn't misread.

Output: a markdown/CSV latency report plus a simple histogram per stage, generated by the benchmark harness itself (Phase 7 below) — not hand-picked best-case runs.

---

## 9. Evaluation beyond latency

Since retrieval quality and latency trade off against each other, we also track, on the validation split:

- **Recall@5 / Recall@10** and **MRR** for the hybrid retriever against MS MARCO's `is_selected` gold passages
- **Chunking strategy ablation** — A/B the fixed-size (Strategy C) baseline against the semantic/hierarchical strategies to *show*, not just assert, that "vast" chunking earns its complexity
- **Cross-lingual retrieval check** — Hindi query → English passage retrieval hit rate (validates Strategy G)
- **Tier-1 vs Tier-2 usage split** — what fraction of real queries resolve via the fast path, which is itself evidence the two-tier design is doing its job

---

## 10. Build phases

| Phase | Deliverable |
|---|---|
| 0 | Environment setup; download + dedup Hindi/Tamil/Telugu/Bengali first (fastest path to a working pipeline), remaining 10 languages queued behind on the same pipeline; EDA on query types & passage lengths |
| 1 | Indexing pipeline: implement Strategies A–I, embed via BGE-M3, write dense+sparse+metadata into per-language Qdrant collections (`qa_cache` + `passages`); run across all 14 languages once validated on the first 4 |
| 2 | Retrieval service: hybrid ANN + RRF fusion + adaptive rerank + QA-cache lookup; Recall@k/MRR eval harness |
| 3 | Sarvam STT integration — **streaming WebSocket as the default path**, batch REST as fallback only; implement the speculative-retrieval trigger/debounce/cancellation logic from Section 4a |
| 4 | Answer generation: Tier-1 extractive assembly + Tier-2 tool-augmented LLM path with structured citations |
| 5 | Guardrail layer: input/output filters, grounding check, abstention logic + labeled eval set |
| 6 | Orchestration/API: FastAPI endpoint(s), async pipeline with typed stages, timeouts, circuit breakers |
| 7 | Latency benchmark harness: run ≥500 queries, produce P50/P70/P100 report + histograms |
| 8 | Minimal front-end demo: mic capture, live transcript, answer + citations + latency badge |
| 9 | Documentation & submission packaging |

---

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| 11.5M-row / 55.6GB corpus is a lot to index in one pass | Not a scope cut — it's a scheduling detail. Index Hindi/Tamil/Telugu/Bengali first to get the pipeline validated fast, then run the identical per-language job on the remaining 10 languages in parallel; per-language Qdrant collections mean partial progress is always fully usable |
| Translation quality varies across the 14 languages | Cross-lingual dual indexing (Strategy G) hedges directly against weak translations by also indexing the English source passages under the same `parent_id` |
| STT latency variance on live networks | Benchmark both pre-recorded and live-mic batches separately; report variance, don't hide it. Streaming mode (Section 4a) also reduces *perceived* variance since retrieval overlaps with speaking time |
| Speculative retrieval fires on a transcript that later changes significantly | Cancellation-token design (Section 4a) plus a similarity check against the final committed transcript before reusing a speculative result — worst case, it's a normal (non-speculative) retrieval pass, no correctness risk |
| Tier-2 LLM rate limits / outages | Circuit breaker + automatic fallback to Tier-1 best-effort answer |
| Cold-start latency on first query (model/index warm-up) | Warm up embedding model and all 14 Qdrant collections on service boot, before accepting traffic |
| Indic text normalization issues (matras, Unicode variants) | Normalize with `indic-nlp-library` before embedding, at both index-build and query time |

---

## 12. Stretch goals (not required, noted for completeness)

- Spoken answer output via Sarvam's Bulbul TTS (pipeline as specified stops at answer generation, so this is optional)
- Multi-turn conversational memory (follow-up questions referencing prior turns)
- Streaming *partial-answer* output on the Tier-2 generation side too (tokens streamed back as the LLM writes them, on top of the already-streaming ASR side) — masks perceived latency further for the minority of queries that do need Tier-2
- Barge-in handling: letting the user interrupt/correct mid-utterance and having the speculative-retrieval cancellation logic (Section 4a) absorb it gracefully
