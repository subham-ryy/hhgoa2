"""
scripts/investigate_tier2_latency.py

Instrumented investigation of Tier-2 Gemini latency anomalies.
Breaks down:
  (a) Prompt construction time
  (b) Client setup / thread pool dispatch time
  (c) API request time (time to network response, raw HTTP round-trip)
  (d) JSON parsing & Pydantic schema validation time
  (e) Citation validation time
  (f) Retry loop checks (tracking attempt count & individual attempt durations)

Runs the exact same query 3 consecutive times and prints full breakdown.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("tier2_investigation")

import google.genai as genai
from google.genai import types
from src.config import settings
from src.generation.tier2 import build_grounded_prompt
from src.models.answer import AnswerResult, AnswerTier, GroundedAnswerSchema
from src.retrieval.pipeline import ConfidenceTier, RetrievalResult

# Exact query and context from Phase 4 test
TEST_QUERY = "चंद्रयान-3 कब लॉन्च हुआ और कब लैंड हुआ?"
MOCK_RETRIEVAL = RetrievalResult(
    tier=ConfidenceTier.BORDERLINE,
    fused_top1_score=0.55,
    language="hi",
    top_passages=[
        {
            "chunk_id": "doc-901",
            "text": "चंद्रयान-3 मिशन 14 जुलाई 2023 को श्रीहरिकोटा से सतीश धवन अंतरिक्ष केंद्र द्वारा लॉन्च किया गया था।",
            "chunk_strategy": "G",
            "rrf_score": 0.55,
        },
        {
            "chunk_id": "doc-902",
            "text": "चंद्रयान-3 ने 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव के पास सफल सॉफ्ट लैंडिंग की।",
            "chunk_strategy": "B",
            "rrf_score": 0.51,
        },
    ],
)


async def instrumented_tier2_call(run_idx: int, client: genai.Client, model_name: str = "gemini-3.6-flash") -> dict:
    logger.info(f"\n==================== RUN #{run_idx} ====================")
    t_global_start = time.perf_counter()
    timings = {}

    # Stage 1: Prompt Construction
    t_prompt_start = time.perf_counter()
    passages = MOCK_RETRIEVAL.top_passages or []
    prompt = build_grounded_prompt(TEST_QUERY, "hi", passages)
    prompt_len_chars = len(prompt)
    timings["prompt_build_ms"] = (time.perf_counter() - t_prompt_start) * 1000

    # Stage 2: Config Construction
    t_cfg_start = time.perf_counter()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GroundedAnswerSchema,
        temperature=0.0,
    )
    timings["config_build_ms"] = (time.perf_counter() - t_cfg_start) * 1000

    # Stage 3: API Execution (with attempt timing & retry detection)
    attempt_timings = []
    max_retries = 2
    parsed_result = None
    last_error = None

    t_api_all_start = time.perf_counter()
    for attempt in range(1, max_retries + 1):
        t_att_start = time.perf_counter()
        logger.info(f"  [Run #{run_idx}] Starting API Attempt {attempt} ...")

        def _sync_api_call():
            t_call_start = time.perf_counter()
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            raw_text = resp.text
            call_ms = (time.perf_counter() - t_call_start) * 1000
            return raw_text, call_ms

        try:
            raw_text, call_ms = await asyncio.to_thread(_sync_api_call)
            att_total_ms = (time.perf_counter() - t_att_start) * 1000
            attempt_timings.append({
                "attempt": attempt,
                "status": "success",
                "api_call_ms": round(call_ms, 2),
                "attempt_total_ms": round(att_total_ms, 2),
                "raw_text_len": len(raw_text),
            })
            logger.info(f"  [Run #{run_idx}] Attempt {attempt} finished in {call_ms:.2f}ms (total {att_total_ms:.2f}ms)")
            parsed_result = json.loads(raw_text)
            break
        except Exception as e:
            att_total_ms = (time.perf_counter() - t_att_start) * 1000
            attempt_timings.append({
                "attempt": attempt,
                "status": "error",
                "error": str(e),
                "attempt_total_ms": round(att_total_ms, 2),
            })
            logger.warning(f"  [Run #{run_idx}] Attempt {attempt} failed in {att_total_ms:.2f}ms: {e}")
            last_error = str(e)
            if attempt < max_retries:
                await asyncio.sleep(0.3)

    timings["api_total_ms"] = (time.perf_counter() - t_api_all_start) * 1000
    timings["attempts"] = attempt_timings

    # Stage 4: Citation Validation & Post-processing
    t_post_start = time.perf_counter()
    if parsed_result:
        valid_chunk_ids = {p.get("chunk_id") for p in passages}
        citations = parsed_result.get("citations", [])
        valid_citations = [c for c in citations if c in valid_chunk_ids]
        answer = parsed_result.get("answer", "")
    else:
        valid_citations = []
        answer = ""
    timings["post_process_ms"] = (time.perf_counter() - t_post_start) * 1000

    timings["total_e2e_ms"] = (time.perf_counter() - t_global_start) * 1000
    timings["prompt_char_length"] = prompt_len_chars
    timings["answer"] = answer
    timings["citations"] = valid_citations

    logger.info(f"  [Run #{run_idx}] Summary: Total={timings['total_e2e_ms']:.2f}ms | API={timings['api_total_ms']:.2f}ms | Answer: {answer}")
    return timings


async def main():
    logger.info("Initializing Google GenAI Client ...")
    t_init_start = time.perf_counter()
    client = genai.Client(api_key=settings.effective_google_api_key)
    client_init_ms = (time.perf_counter() - t_init_start) * 1000
    logger.info(f"Client initialized in {client_init_ms:.2f}ms")

    all_runs = []
    for i in range(1, 4):
        run_data = await instrumented_tier2_call(i, client)
        all_runs.append(run_data)
        if i < 3:
            await asyncio.sleep(1.0)  # Brief pause between runs

    # Write telemetry to artifact/eval
    report = {
        "client_init_ms": round(client_init_ms, 2),
        "model_used": "gemini-3.6-flash",
        "runs": all_runs,
    }
    out_path = Path("eval/results/investigation_tier2_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"\nDetailed report saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
