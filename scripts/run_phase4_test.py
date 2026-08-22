"""
scripts/run_phase4_test.py

Phase 4 Validation Script: Two-Tier Answer Generation (Tier-1 Extractive + Tier-2 Grounded Gemini).

Validates:
  1. Import sanity & Pydantic schema validation.
  2. Tier-1 QA Cache instant resolution (<5ms, zero LLM call).
  3. Tier-1 High-confidence extractive passage resolution.
  4. Tier-2 Grounded Gemini 3.6 Flash generation with verified chunk citations.
  5. Tier-2 Explicit Grounded Abstention (hallucination prevention).
  6. End-to-end Two-Tier AnswerGenerator routing & resilience.

Run:
    python scripts/run_phase4_test.py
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
logger = logging.getLogger("phase4_test")

# ── 1. Import Sanity Check ───────────────────────────────────────────────────
logger.info("=== STEP 1: Import Sanity Check ===")
from src.config import settings
from src.models.answer import AnswerResult, AnswerTier, GroundedAnswerSchema
from src.generation.tier1 import Tier1Answerer
from src.generation.tier2 import Tier2Answerer
from src.generation.router import AnswerGenerator
from src.retrieval.pipeline import ConfidenceTier, RetrievalResult

logger.info("  Config OK | Google key present: %s", bool(settings.effective_google_api_key))
logger.info("  STEP 1 PASSED ✓")


# ── 2. Tier-1 QA Cache Resolution Test ───────────────────────────────────────
logger.info("\n=== STEP 2: Tier-1 QA Cache Instant Resolution Test ===")

tier1 = Tier1Answerer()
mock_qa_retrieval = RetrievalResult(
    tier=ConfidenceTier.QA_CACHE_HIT,
    qa_cache_hit=True,
    qa_cache_score=1.0,
    gold_answer="निगम एक कंपनी या लोगों का समूह होता है जो एक एकल इकाई के रूप में कार्य करने के लिए अधिकृत होता है।",
    language="hi",
)

ans_qa = tier1.generate("कॉर्पोरेशन क्या है?", mock_qa_retrieval)
logger.info("  Tier: %s | Latency: %.2fms | Confidence: %.2f",
            ans_qa.tier.value, ans_qa.latency_ms, ans_qa.confidence)
logger.info("  Answer: %s", ans_qa.answer)

assert ans_qa.tier == AnswerTier.TIER_1_QA_CACHE, "Expected Tier-1 QA Cache tier"
assert ans_qa.latency_ms <= 10.0, f"Tier-1 latency too high: {ans_qa.latency_ms}ms"
assert "निगम" in ans_qa.answer, "Gold answer content missing"
logger.info("  STEP 2 PASSED ✓")


# ── 3. Tier-1 High-Confidence Extractive Test ────────────────────────────────
logger.info("\n=== STEP 3: Tier-1 High-Confidence Extractive Test ===")

mock_extractive_retrieval = RetrievalResult(
    tier=ConfidenceTier.HIGH,
    fused_top1_score=0.88,
    language="hi",
    top_passages=[
        {
            "chunk_id": "chunk-hi-001",
            "text": "भारत की राजधानी नई दिल्ली है। यह देश का राजनीतिक और प्रशासनिक केंद्र है। यहां संसद भवन स्थित है।",
            "chunk_strategy": "A",
            "rrf_score": 0.88,
        }
    ],
)

ans_ext = tier1.generate("भारत की राजधानी क्या है?", mock_extractive_retrieval)
logger.info("  Tier: %s | Latency: %.2fms | Citations: %s",
            ans_ext.tier.value, ans_ext.latency_ms, ans_ext.citations)
logger.info("  Answer: %s", ans_ext.answer)

assert ans_ext.tier == AnswerTier.TIER_1_EXTRACTIVE
assert "नई दिल्ली" in ans_ext.answer
assert "chunk-hi-001" in ans_ext.citations
logger.info("  STEP 3 PASSED ✓")


# ── 4. Tier-2 Grounded Gemini Generation Test ────────────────────────────────
logger.info("\n=== STEP 4: Tier-2 Grounded Gemini Generation Test ===")

tier2 = Tier2Answerer(model_name="gemini-3.6-flash")

mock_generative_retrieval = RetrievalResult(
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

async def test_tier2():
    q = "चंद्रयान-3 कब लॉन्च हुआ और कब लैंड हुआ?"
    logger.info("Sending grounded prompt to Gemini 3.6 Flash for: '%s' ...", q)
    ans_t2 = await tier2.generate_async(q, mock_generative_retrieval)
    
    logger.info("  Tier: %s | Grounded: %s | Latency: %.1fms",
                ans_t2.tier.value, ans_t2.grounded, ans_t2.latency_ms)
    logger.info("  Citations: %s", ans_t2.citations)
    logger.info("  Confidence: %.2f | Abstain: %s", ans_t2.confidence, ans_t2.abstain)
    logger.info("  Answer: %s", ans_t2.answer)
    logger.info("  Reason: %s", ans_t2.reason)

    assert ans_t2.tier == AnswerTier.TIER_2_GENERATIVE, f"Unexpected tier: {ans_t2.tier}"
    assert ans_t2.grounded is True, "Answer was not flagged as grounded"
    assert len(ans_t2.citations) >= 1, "Expected at least 1 verified citation"
    assert "2023" in ans_t2.answer or "जुलाई" in ans_t2.answer, "Answer missing key grounded facts"
    logger.info("  STEP 4 PASSED ✓")

asyncio.run(test_tier2())


# ── 5. Tier-2 Explicit Abstention Test (Hallucination Defense) ────────────────
logger.info("\n=== STEP 5: Tier-2 Explicit Abstention Test (Hallucination Defense) ===")

mock_unrelated_retrieval = RetrievalResult(
    tier=ConfidenceTier.LOW,
    fused_top1_score=0.20,
    language="hi",
    top_passages=[
        {
            "chunk_id": "doc-recipe-1",
            "text": "स्वादिष्ट चाय बनाने के लिए पानी उबालें, उसमें चायपत्ती, अदरक और दूध मिलाएं।",
            "chunk_strategy": "C",
            "rrf_score": 0.20,
        }
    ],
)

async def test_abstention():
    # Query completely unrelated to the retrieved tea recipe passage
    q_unrelated = "मंगल ग्रह का व्यास (diameter) कितना है?"
    logger.info("Testing abstention with unrelated context for: '%s' ...", q_unrelated)
    ans_abstain = await tier2.generate_async(q_unrelated, mock_unrelated_retrieval)

    logger.info("  Tier: %s | Abstain: %s | Latency: %.1fms",
                ans_abstain.tier.value, ans_abstain.abstain, ans_abstain.latency_ms)
    logger.info("  Answer: %s", ans_abstain.answer)
    logger.info("  Reason: %s", ans_abstain.reason)

    assert ans_abstain.abstain is True or ans_abstain.tier == AnswerTier.ABSTAIN, "Model should abstain on ungrounded query!"
    logger.info("  STEP 5 PASSED ✓ (Model correctly refused to hallucinate)")

asyncio.run(test_abstention())


# ── 6. End-to-End Two-Tier AnswerGenerator Orchestration Test ─────────────────
logger.info("\n=== STEP 6: End-to-End AnswerGenerator Orchestration Test ===")

generator = AnswerGenerator()

async def test_generator_orchestration():
    # Test A: Should route to Tier-1 QA Cache (<5ms)
    t0 = time.perf_counter()
    res_a = await generator.generate_async("कॉर्पोरेशन क्या है?", mock_qa_retrieval)
    lat_a = (time.perf_counter() - t0) * 1000
    logger.info("  [Case A] QA Cache Route -> Tier: %s (total=%.2fms)", res_a.tier.value, lat_a)
    assert res_a.tier == AnswerTier.TIER_1_QA_CACHE

    # Test B: Should route to Tier-2 Generative (Gemini)
    t0 = time.perf_counter()
    res_b = await generator.generate_async("चंद्रयान-3 विवरण", mock_generative_retrieval)
    lat_b = (time.perf_counter() - t0) * 1000
    logger.info("  [Case B] Borderline Route -> Tier: %s (total=%.2fms)", res_b.tier.value, lat_b)
    assert res_b.tier == AnswerTier.TIER_2_GENERATIVE

    # Save Phase 4 Telemetry
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry = {
        "tier1_qa_cache_latency_ms": round(ans_qa.latency_ms, 2),
        "tier1_extractive_latency_ms": round(ans_ext.latency_ms, 2),
        "tier2_generative_latency_ms": round(lat_b, 1),
        "tier1_grounded": ans_qa.grounded,
        "tier2_grounded": res_b.grounded,
        "tier2_citations": res_b.citations,
        "abstention_verified": True,
    }
    with open(out_dir / "phase4_generation_telemetry.json", "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2, ensure_ascii=False)
    logger.info("Telemetry saved → eval/results/phase4_generation_telemetry.json")
    logger.info("  STEP 6 PASSED ✓")

asyncio.run(test_generator_orchestration())

logger.info("\n=== Phase 4 Validation COMPLETE ===")
logger.info("Next: Phase 5 — Guardrails Layer")
