import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.pipeline import RetrievalPipeline, RetrievalResult, ConfidenceTier
from src.indexing.embedder import BGEM3Embedder
from src.generation.tier2 import Tier2Answerer
from src.config import settings

async def main():
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    pipeline = RetrievalPipeline(embedder, settings.qdrant_host, settings.qdrant_port, settings.qdrant_grpc_port)
    ret_res = await pipeline.run_async("भारत का राजधानी क्या है?", "hi")

    tier2 = Tier2Answerer(api_key=settings.effective_google_api_key)
    res = await tier2.generate_async("भारत का राजधानी क्या है?", ret_res)
    print("Tier2 Result:")
    print("  Tier:", res.tier)
    print("  Abstain:", res.abstain)
    print("  Answer:", res.answer)
    print("  Reason:", res.reason)
    print("  Citations:", res.citations)

if __name__ == "__main__":
    asyncio.run(main())
