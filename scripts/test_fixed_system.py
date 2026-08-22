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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("verify_fix")

async def test():
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    pipeline = RetrievalPipeline(embedder, settings.qdrant_host, settings.qdrant_port, settings.qdrant_grpc_port)
    generator = AnswerGenerator(gemini_model="gemini-3.6-flash", gemini_api_key=settings.effective_google_api_key)
    guardrails = GuardrailManager()
    stt_client = SarvamSTTClient(api_key=settings.sarvam_api_key)
    orchestrator = PipelineOrchestrator(pipeline, generator, guardrails, stt_client)

    queries = [
        # 1. Indic National Capital
        "भारत का राजधानी क्या है?",
        # 2. Indic State Capital
        "महाराष्ट्र की राजधानी क्या है?",
        # 3. Space & Science
        "चंद्रयान-3 कब लॉन्च हुआ और कब लैंड हुआ?",
        # 4. Passage Extractive Query
        "संसद भवन और राष्ट्रपति भवन किस शहर में स्थित हैं?",
        # 5. Out-of-corpus ungrounded query (must abstain, NOT return random text)
        "प्लूटो ग्रह का वायुमंडलीय दबाव कितना है?",
    ]

    print("\n" + "=" * 80)
    print("VERIFICATION OF SYSTEM FIXES ACROSS TEST SUITE")
    print("=" * 80 + "\n")

    for i, q in enumerate(queries, 1):
        inp = TextQueryInput(text=q, language="hi", request_id=f"test-{i}")
        resp = await orchestrator.run_text_query(inp)
        print(f"[{i}] Query: '{q}'")
        print(f"    Tier       : {resp.answer_tier}")
        print(f"    Answer     : {resp.answer}")
        print(f"    Confidence : {resp.confidence:.4f}")
        print(f"    Latency    : Total={resp.latency.total_ms:.1f}ms | Ret={resp.latency.retrieval_ms:.1f}ms | Gen={resp.latency.generation_ms:.1f}ms")
        print("-" * 80)

if __name__ == "__main__":
    asyncio.run(test())
