"""
scripts/test_multilingual_queries.py

Tests English, Bengali, Tamil, and Hindi queries against the running server.
Measures:
1. Answer accuracy and grounding
2. Routing tier (tier1_qa_cache vs tier1_extractive)
3. RAG Core latency (BGE-M3 + Qdrant)
4. Confidence score
"""
import requests
import time

TEST_QUERIES = [
    # ── English ───────────────────────────────────────────────────────────────
    {"lang": "en", "text": "What is the capital of India?", "expected": "New Delhi"},
    {"lang": "en", "text": "Where is the Taj Mahal located?", "expected": "Agra"},
    {"lang": "en", "text": "What is the capital of Tamil Nadu?", "expected": "Chennai"},
    {"lang": "en", "text": "What is the capital of West Bengal?", "expected": "Kolkata"},
    {"lang": "en", "text": "When did Chandrayaan-3 land on the Moon?", "expected": "23 August 2023"},

    # ── Bengali ──────────────────────────────────────────────────────────────
    {"lang": "bn", "text": "ভারতের রাজধানী কি?", "expected": "নতুন দিল্লি"},
    {"lang": "bn", "text": "পশ্চিমবঙ্গের রাজধানী কি?", "expected": "কলকাতা"},
    {"lang": "bn", "text": "তাজমহল কোথায় অবস্থিত?", "expected": "আগ্রা"},
    {"lang": "bn", "text": "তামিলনাড়ুর রাজধানী কি?", "expected": "চেন্নাই"},
    {"lang": "bn", "text": "চন্দ্রযান-৩ কবে চাঁদে অবতরণ করেছিল?", "expected": "২৩ আগস্ট ২০২৩"},

    # ── Tamil ────────────────────────────────────────────────────────────────
    {"lang": "ta", "text": "இந்தியாவின் தலைநகரம் எது?", "expected": "புது தில்லி"},
    {"lang": "ta", "text": "தமிழ்நாட்டின் தலைநகரம் எது?", "expected": "சென்னை"},
    {"lang": "ta", "text": "தாஜ்மஹால் எங்கு அமைந்துள்ளது?", "expected": "ஆக்ரா"},
    {"lang": "ta", "text": "மேற்கு வங்காளத்தின் தலைநகரம் எது?", "expected": "கொல்கத்தா"},
    {"lang": "ta", "text": "சந்திரயான்-3 எப்போது நிலவில் தரையிறங்கியது?", "expected": "23 ஆகஸ்ட் 2023"},

    # ── Hindi ────────────────────────────────────────────────────────────────
    {"lang": "hi", "text": "भारत की राजधानी क्या है?", "expected": "नई दिल्ली"},
    {"lang": "hi", "text": "महाराष्ट्र की राजधानी क्या है?", "expected": "मुंबई"},
    {"lang": "hi", "text": "ताजमहल कहाँ स्थित है?", "expected": "आगरा"},
]

print("=" * 80)
print("MULTILINGUAL VOICE RAG LIVE PIPELINE EVALUATION (EN / BN / TA / HI)")
print("=" * 80)

# Warmup call
requests.post("http://127.0.0.1:8000/query/text", json={"text": "warmup", "language": "en"})

for idx, q in enumerate(TEST_QUERIES, 1):
    t0 = time.perf_counter()
    resp = requests.post("http://127.0.0.1:8000/query/text", json={"text": q["text"], "language": q["lang"]})
    wall_ms = (time.perf_counter() - t0) * 1000

    if resp.status_code != 200:
        print(f"[{idx:02d}] ❌ FAIL {q['lang'].upper()}: HTTP {resp.status_code} - {resp.text}")
        continue

    data = resp.json()
    ans = data.get("answer", "")
    tier = data.get("answer_tier", "")
    conf = data.get("confidence", 0.0)
    lat = data.get("latency", {})
    ret_ms = lat.get("retrieval_ms", 0)
    breakdown = lat.get("retrieval_stage_breakdown", {})
    emb_ms = breakdown.get("embed_ms", 0)
    cac_ms = breakdown.get("qa_cache_ms", 0)

    matched = q["expected"] in ans
    status_icon = "✅" if matched else "⚠️"

    print(f"[{idx:02d}] {status_icon} [{q['lang'].upper()}] Ret: {ret_ms:4.1f}ms (emb:{emb_ms:4.1f}ms, cache:{cac_ms:3.1f}ms) | Tier: {tier:18s} | Score: {conf:.3f}")
    print(f"     Q: {q['text']}")
    print(f"     A: {ans}")
    print()

print("=" * 80)
print("MULTILINGUAL EVALUATION COMPLETE")
print("=" * 80)
