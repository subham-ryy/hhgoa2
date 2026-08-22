import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.pipeline import RetrievalPipeline
from src.indexing.embedder import BGEM3Embedder
from src.generation.router import AnswerGenerator
from src.guardrails.manager import GuardrailManager
from src.orchestrator.orchestrator import PipelineOrchestrator
from src.models.pipeline import TextQueryInput
from src.stt.client import SarvamSTTClient
from src.config import settings

logging.basicConfig(level=logging.DEBUG)

async def test():
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    pipeline = RetrievalPipeline(embedder, settings.qdrant_host, settings.qdrant_port, settings.qdrant_grpc_port)
    generator = AnswerGenerator(gemini_model="gemini-3.6-flash", gemini_api_key=settings.effective_google_api_key)
    guardrails = GuardrailManager()
    stt_client = SarvamSTTClient(api_key=settings.sarvam_api_key)
    orchestrator = PipelineOrchestrator(pipeline, generator, guardrails, stt_client)

    query = "भारत का राजधानी क्या है?"
    print(f"\n================ QUERY: {query} ================\n")
    
    # 1. Retrieval
    ret_res = await pipeline.run_async(query, "hi")
    print(f"Retrieval Tier: {ret_res.tier}")
    print(f"QA Cache Hit: {ret_res.qa_cache_hit} (score: {ret_res.qa_cache_score})")
    print(f"Fused Top 1 Score: {ret_res.fused_top1_score}")
    print(f"Top 3 Passages:")
    for i, p in enumerate(ret_res.top_passages[:3]):
        print(f"[{i}] dense={p.get('dense_score'):.4f}, sparse={p.get('sparse_score')}, id={p.get('chunk_id')}")
        print(f"    text: {p.get('text')}\n")

    # 2. Full Orchestrator
    inp = TextQueryInput(text=query, language="hi")
    out = await orchestrator.run_text_query(inp)
    print(f"\nOrchestrator Output:")
    print(f"Answer Tier: {out.answer_tier}")
    print(f"Answer: {out.answer}")
    print(f"Confidence: {out.confidence}")
    print(f"Citations: {out.citations}")
    print(f"Latencies: {out.latency}")

if __name__ == "__main__":
    asyncio.run(test())
