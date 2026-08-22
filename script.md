# ⏱️ Video Presentation & Code Walkthrough Script
**Project:** Voice-Enabled Multilingual Indic RAG System  
**Target Duration:** **~45 to 50 Seconds** (With 1-liners for all `src/retrieval/` files)  
**Featured Folder:** `src/retrieval/`

---

## 🎬 Second-by-Second Video Plan

| Seconds | Screen Action | Talking Topic |
|:---:|---|---|
| **0:00 - 0:10** | **VS Code:** Show `src/retrieval/` folder in sidebar | Folder overview: High-performance retrieval core |
| **0:10 - 0:22** | **Open `pipeline.py`:** Highlight `run_async()` (L140-165) | Main async orchestrator (Normalization + GPU BGE-M3 Embed + QA Cache) |
| **0:22 - 0:38** | **One-Liners on other files:** Highlight `retriever.py`, `rrf.py`, `reranker.py` | Quick 1-liners on the remaining 3 files in the folder |
| **0:38 - 0:50** | **Switch to Browser UI:** `http://localhost:8000` | Live demo: Multilingual answer in **38ms** |

---

## 🎙️ Spoken Script (Read Word-for-Word)

> *"Here in `src/retrieval/`, I built our core hybrid retrieval engine across four key files:*
>
> 1. *`pipeline.py` is the main async orchestrator — in `run_async()`, it handles Indic normalization, BGE-M3 GPU embeddings in 30 milliseconds, and instant Tier-1 QA cache routing.*
> 2. *`retriever.py` manages parallel dense HNSW and sparse SPLADE searches over non-blocking gRPC.*
> 3. *`rrf.py` implements Reciprocal Rank Fusion to blend semantic vectors and lexical keywords without score distortion.*
> 4. *`reranker.py` applies our BGE cross-encoder to fine-rank top candidate passages.*
>
> *On our live UI, this delivers 100% grounded answers in Hindi, Bengali, Tamil, and English with a blazing-fast 38-millisecond RAG core latency!"*

---

## 📌 Quick Summary of the 4 Files in `src/retrieval/`

- **`pipeline.py`**: The master async orchestrator coordinating the entire retrieval flow from query normalization to confidence tier assignment.
- **`retriever.py`**: Executes parallel dense vector search (HNSW) and sparse lexical search (SPLADE) via persistent gRPC channels (`port 6334`).
- **`rrf.py`**: Reciprocal Rank Fusion ($k=60$) combining dense semantic rankings with sparse keyword rankings.
- **`reranker.py`**: Cross-encoder re-ranking using `bge-reranker-v2-m3` to finalize passage ranking.
