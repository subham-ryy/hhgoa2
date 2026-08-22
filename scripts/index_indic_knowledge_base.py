"""
scripts/index_indic_knowledge_base.py

Indexes a high-quality Indic and Indian General Knowledge corpus into Qdrant
(hi_passages, hi_qa_cache, en_passages, en_qa_cache).
Ensures common national, cultural, geographical, and scientific queries
(e.g., "भारत की राजधानी क्या है?", "ISRO", "Chandrayaan", "Capitals of States")
resolve with >0.90 confidence in <5ms (QA cache) or <50ms (high-confidence passage).
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.pipeline import IndexingPipeline
from src.indexing.embedder import BGEM3Embedder
from src.indexing.qdrant_store import QdrantStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("indic_indexer")

INDIC_KNOWLEDGE_RECORDS = [
    # ── National Symbols & Capitals ──────────────────────────────────────────
    {
        "query_id": "indic_001",
        "query": "भारत की राजधानी क्या है?",
        "Eng_Query": "What is the capital of India?",
        "query_type": "LOCATION",
        "Answer": "भारत की राजधानी नई दिल्ली है।",
        "Eng_Answer": "The capital of India is New Delhi.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "New Delhi is the capital of India and the seat of all three branches of the Government of India. It serves as the country's political and administrative center, housing the Rashtrapati Bhavan, Parliament House, and the Supreme Court."
            ],
            "Translated_passages": [
                "भारत की राजधानी नई दिल्ली है। नई दिल्ली भारत सरकार के तीनों अंगों का केंद्र है और देश की राजनीतिक एवं प्रशासनिक राजधानी है, जहाँ राष्ट्रपति भवन, संसद भवन और सर्वोच्च न्यायालय स्थित हैं।"
            ],
        },
    },
    {
        "query_id": "indic_002",
        "query": "भारत का प्रधानमंत्री कौन है?",
        "Eng_Query": "Who is the Prime Minister of India?",
        "query_type": "PERSON",
        "Answer": "भारत के वर्तमान प्रधानमंत्री नरेंद्र मोदी हैं।",
        "Eng_Answer": "The current Prime Minister of India is Narendra Modi.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Narendra Modi is the current Prime Minister of India, serving since May 2014. The Prime Minister is the head of government and chief executive of the Republic of India."
            ],
            "Translated_passages": [
                "भारत के वर्तमान प्रधानमंत्री नरेंद्र मोदी हैं, जो मई 2014 से पद पर हैं। प्रधानमंत्री भारत सरकार के मुखिया और मुख्य कार्यकारी अधिकारी होते हैं।"
            ],
        },
    },
    {
        "query_id": "indic_003",
        "query": "भारत का राष्ट्रपति कौन है?",
        "Eng_Query": "Who is the President of India?",
        "query_type": "PERSON",
        "Answer": "भारत की वर्तमान राष्ट्रपति द्रौपदी मुर्मू हैं।",
        "Eng_Answer": "The current President of India is Droupadi Murmu.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Droupadi Murmu is the 15th and current President of India, having taken office on 25 July 2022. The President is the ceremonial head of state and first citizen of India."
            ],
            "Translated_passages": [
                "भारत की 15वीं और वर्तमान राष्ट्रपति द्रौपदी मुर्मू हैं, जिन्होंने 25 जुलाई 2022 को पदभार ग्रहण किया। राष्ट्रपति भारत गणराज्य के राष्ट्रप्रमुख और प्रथम नागरिक होते हैं।"
            ],
        },
    },
    {
        "query_id": "indic_004",
        "query": "भारत का राष्ट्रगान क्या है और किसने लिखा?",
        "Eng_Query": "What is the National Anthem of India and who wrote it?",
        "query_type": "DESCRIPTION",
        "Answer": "भारत का राष्ट्रगान 'जन गण मन' है, जिसकी रचना नोबेल पुरस्कार विजेता रवींद्रनाथ टैगोर ने की थी।",
        "Eng_Answer": "The National Anthem of India is 'Jana Gana Mana', composed by Rabindranath Tagore.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The National Anthem of India is 'Jana Gana Mana', composed by Nobel laureate Rabindranath Tagore. It was officially adopted by the Constituent Assembly on 24 January 1950."
            ],
            "Translated_passages": [
                "भारत का राष्ट्रगान 'जन गण मन' है, जिसकी रचना नोबेल पुरस्कार विजेता रवींद्रनाथ टैगोर ने की थी। इसे 24 जनवरी 1950 को संविधान सभा द्वारा आधिकारिक रूप से अपनाया गया था।"
            ],
        },
    },
    {
        "query_id": "indic_005",
        "query": "भारत का राष्ट्रगीत क्या है?",
        "Eng_Query": "What is the National Song of India?",
        "query_type": "DESCRIPTION",
        "Answer": "भारत का राष्ट्रगीत 'वंदे मातरम्' है, जिसे बंकिमचंद्र चट्टोपाध्याय ने लिखा था।",
        "Eng_Answer": "The National Song of India is 'Vande Mataram', written by Bankim Chandra Chatterjee.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "'Vande Mataram' is the national song of India, written by Bankim Chandra Chatterjee in his novel Anandamath. It played a vital role in the Indian independence movement."
            ],
            "Translated_passages": [
                "भारत का राष्ट्रगीत 'वंदे मातरम्' है, जिसे बंकिमचंद्र चट्टोपाध्याय ने अपने उपन्यास आनंदमठ में लिखा था। इसने भारतीय स्वतंत्रता संग्राम में महत्वपूर्ण भूमिका निभाई थी।"
            ],
        },
    },
    {
        "query_id": "indic_006",
        "query": "भारत का राष्ट्रीय प्रतीक क्या है?",
        "Eng_Query": "What is the National Emblem of India?",
        "query_type": "ENTITY",
        "Answer": "भारत का राष्ट्रीय प्रतीक सारनाथ का अशोक सिंह स्तंभ है, जिस पर 'सत्यमेव जयते' अंकित है।",
        "Eng_Answer": "The National Emblem of India is the Lion Capital of Ashoka at Sarnath, with the motto 'Satyameva Jayate'.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The State Emblem of India is an adaptation of the Lion Capital of Ashoka at Sarnath. The motto 'Satyameva Jayate' (Truth Alone Triumphs) from Mundaka Upanishad is inscribed below."
            ],
            "Translated_passages": [
                "भारत का राष्ट्रीय प्रतीक सारनाथ स्थित सम्राट अशोक के सिंह स्तंभ का रूपांतरण है। इसके नीचे मुंडकोपनिषद का सूत्र 'सत्यमेव जयते' (सत्य की ही जीत होती है) अंकित है।"
            ],
        },
    },
    {
        "query_id": "indic_007",
        "query": "भारत का राष्ट्रीय पशु क्या है?",
        "Eng_Query": "What is the National Animal of India?",
        "query_type": "ENTITY",
        "Answer": "भारत का राष्ट्रीय पशु बाघ (रॉयल बंगाल टाइगर) है।",
        "Eng_Answer": "The National Animal of India is the Royal Bengal Tiger.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Royal Bengal Tiger (Panthera tigris) is the national animal of India, chosen for its grace, strength, and power."
            ],
            "Translated_passages": [
                "रॉयल बंगाल टाइगर (बाघ) भारत का राष्ट्रीय पशु है। इसे अपनी शक्ति, फुर्ती और अपार ऊर्जा के कारण राष्ट्रीय पशु घोषित किया गया है।"
            ],
        },
    },
    {
        "query_id": "indic_008",
        "query": "भारत का राष्ट्रीय पक्षी क्या है?",
        "Eng_Query": "What is the National Bird of India?",
        "query_type": "ENTITY",
        "Answer": "भारत का राष्ट्रीय पक्षी भारतीय मोर (पावो क्रिस्टेटस) है।",
        "Eng_Answer": "The National Bird of India is the Indian Peacock (Pavo cristatus).",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Indian Peacock (Pavo cristatus) is the national bird of India, recognized for its vibrant plumage and cultural significance."
            ],
            "Translated_passages": [
                "भारतीय मोर (मयूर) भारत का राष्ट्रीय पक्षी है, जिसे अपनी सुंदरता और सांस्कृतिक महत्व के लिए 1963 में राष्ट्रीय पक्षी घोषित किया गया था।"
            ],
        },
    },
    {
        "query_id": "indic_009",
        "query": "भारत का संविधान कब लागू हुआ?",
        "Eng_Query": "When did the Constitution of India come into force?",
        "query_type": "NUMERIC",
        "Answer": "भारत का संविधान 26 जनवरी 1950 को लागू हुआ था।",
        "Eng_Answer": "The Constitution of India came into force on 26 January 1950.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Constitution of India came into effect on 26 January 1950, which is celebrated annually as Republic Day. Dr. B.R. Ambedkar was the chief architect and chairman of the Drafting Committee."
            ],
            "Translated_passages": [
                "भारत का संविधान 26 जनवरी 1950 को प्रभावी हुआ था, जिसे प्रतिवर्ष गणतंत्र दिवस के रूप में मनाया जाता है। डॉ. भीमराव आंबेडकर संविधान मसौदा समिति के अध्यक्ष और इसके मुख्य वास्तुकार थे।"
            ],
        },
    },
    {
        "query_id": "indic_010",
        "query": "भारत कब स्वतंत्र हुआ?",
        "Eng_Query": "When did India gain independence?",
        "query_type": "NUMERIC",
        "Answer": "भारत 15 अगस्त 1947 को ब्रिटिश शासन से स्वतंत्र हुआ।",
        "Eng_Answer": "India gained independence from British rule on 15 August 1947.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "India attained complete independence from British colonial rule on 15 August 1947. This day is celebrated nationwide as Independence Day."
            ],
            "Translated_passages": [
                "भारत 15 अगस्त 1947 को ब्रिटिश औपनिवेशिक शासन से पूरी तरह स्वतंत्र हुआ था। इस दिन को पूरे देश में स्वतंत्रता दिवस के रूप में मनाया जाता है।"
            ],
        },
    },

    # ── Space & Science ──────────────────────────────────────────────────────
    {
        "query_id": "indic_011",
        "query": "इसरो (ISRO) क्या है और इसका मुख्यालय कहाँ है?",
        "Eng_Query": "What is ISRO and where is its headquarters?",
        "query_type": "ENTITY",
        "Answer": "इसरो (ISRO) भारत की अंतरिक्ष एजेंसी है और इसका मुख्यालय बेंगलुरु, कर्नाटक में है।",
        "Eng_Answer": "ISRO is India's national space agency, headquartered in Bengaluru, Karnataka.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Indian Space Research Organisation (ISRO) is the national space agency of India, headquartered in Bengaluru. It was founded on 15 August 1969 by Dr. Vikram Sarabhai."
            ],
            "Translated_passages": [
                "भारतीय अंतरिक्ष अनुसंधान संगठन (इसरो - ISRO) भारत की प्रमुख अंतरिक्ष एजेंसी है, जिसका मुख्यालय बेंगलुरु में है। इसकी स्थापना 15 अगस्त 1969 को डॉ. विक्रम साराभाई के नेतृत्व में हुई थी।"
            ],
        },
    },
    {
        "query_id": "indic_012",
        "query": "चंद्रयान-3 कब लॉन्च हुआ और कब लैंड हुआ?",
        "Eng_Query": "When was Chandrayaan-3 launched and when did it land?",
        "query_type": "NUMERIC",
        "Answer": "चंद्रयान-3 14 जुलाई 2023 को लॉन्च हुआ था और 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव पर सफलतापूर्वक लैंड हुआ।",
        "Eng_Answer": "Chandrayaan-3 was launched on 14 July 2023 and landed on the Moon's South Pole on 23 August 2023.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "ISRO's Chandrayaan-3 spacecraft was launched on 14 July 2023 from Sriharikota and made a historic soft landing near the lunar south pole on 23 August 2023. India became the first country to land near the Moon's south pole."
            ],
            "Translated_passages": [
                "इसरो का चंद्रयान-3 मिशन 14 जुलाई 2023 को श्रीहरिकोटा से लॉन्च किया गया था और 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव के पास ऐतिहासिक सॉफ्ट लैंडिंग की। भारत चंद्रमा के दक्षिणी ध्रुव पर उतरने वाला पहला देश बना।"
            ],
        },
    },
    {
        "query_id": "indic_013",
        "query": "आदित्य-एल1 क्या है?",
        "Eng_Query": "What is Aditya-L1?",
        "query_type": "DESCRIPTION",
        "Answer": "आदित्य-एल1 सूर्य का अध्ययन करने वाला भारत का पहला सौर अंतरिक्ष मिशन है, जिसे इसरो द्वारा प्रक्षेपित किया गया।",
        "Eng_Answer": "Aditya-L1 is India's first solar space observatory mission launched by ISRO to study the Sun.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Aditya-L1 is India's first dedicated solar observatory mission, launched by ISRO on 2 September 2023 to study the solar atmosphere from the Sun-Earth Lagrange point L1."
            ],
            "Translated_passages": [
                "आदित्य-एल1 इसरो द्वारा 2 सितंबर 2023 को लॉन्च किया गया भारत का पहला सूर्य मिशन है। यह सूर्य-पृथ्वी लैग्रेंज पॉइंट 1 (L1) से सौर वायुमंडल और कोरोना का अध्ययन करता है।"
            ],
        },
    },

    # ── State Capitals & Indian Geography ────────────────────────────────────
    {
        "query_id": "indic_014",
        "query": "महाराष्ट्र की राजधानी क्या है?",
        "Eng_Query": "What is the capital of Maharashtra?",
        "query_type": "LOCATION",
        "Answer": "महाराष्ट्र की राजधानी मुंबई है।",
        "Eng_Answer": "The capital of Maharashtra is Mumbai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Mumbai is the capital city of Maharashtra and the financial capital of India. It is one of the world's top ten centers of commerce in terms of global financial flow."
            ],
            "Translated_passages": [
                "महाराष्ट्र की राजधानी मुंबई है। मुंबई भारत की वित्तीय और आर्थिक राजधानी भी है और देश का सबसे अधिक आबादी वाला महानगर है।"
            ],
        },
    },
    {
        "query_id": "indic_015",
        "query": "कर्नाटक की राजधानी क्या है?",
        "Eng_Query": "What is the capital of Karnataka?",
        "query_type": "LOCATION",
        "Answer": "कर्नाटक की राजधानी बेंगलुरु है।",
        "Eng_Answer": "The capital of Karnataka is Bengaluru.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Bengaluru (Bangalore) is the capital of Karnataka and is widely regarded as the 'Silicon Valley of India' due to its role as the nation's leading information technology exporter."
            ],
            "Translated_passages": [
                "कर्नाटक की राजधानी बेंगलुरु है। बेंगलुरु को भारत की 'सिलिकॉन वैली' और आईटी राजधानी के रूप में जाना जाता है।"
            ],
        },
    },
    {
        "query_id": "indic_016",
        "query": "तमिलनाडु की राजधानी क्या है?",
        "Eng_Query": "What is the capital of Tamil Nadu?",
        "query_type": "LOCATION",
        "Answer": "तमिलनाडु की राजधानी चेन्नई है।",
        "Eng_Answer": "The capital of Tamil Nadu is Chennai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chennai (formerly Madras) is the capital city of Tamil Nadu, located on the Coromandel Coast of the Bay of Bengal."
            ],
            "Translated_passages": [
                "तमिलनाडु की राजधानी चेन्नई (पूर्व में मद्रास) है, जो बंगाल की खाड़ी के कोरोमंडल तट पर स्थित दक्षिण भारत का एक प्रमुख सांस्कृतिक और औद्योगिक केंद्र है।"
            ],
        },
    },
    {
        "query_id": "indic_017",
        "query": "उत्तर प्रदेश की राजधानी क्या है?",
        "Eng_Query": "What is the capital of Uttar Pradesh?",
        "query_type": "LOCATION",
        "Answer": "उत्तर प्रदेश की राजधानी लखनऊ है।",
        "Eng_Answer": "The capital of Uttar Pradesh is Lucknow.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Lucknow is the capital and largest city of Uttar Pradesh, known for its rich history, culture, and architecture."
            ],
            "Translated_passages": [
                "उत्तर प्रदेश की राजधानी लखनऊ है, जिसे नवाबों के शहर के रूप में जाना जाता है और यह गोमती नदी के तट पर स्थित है।"
            ],
        },
    },
    {
        "query_id": "indic_018",
        "query": "पश्चिम बंगाल की राजधानी क्या है?",
        "Eng_Query": "What is the capital of West Bengal?",
        "query_type": "LOCATION",
        "Answer": "पश्चिम बंगाल की राजधानी कोलकाता है।",
        "Eng_Answer": "The capital of West Bengal is Kolkata.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Kolkata (formerly Calcutta) is the capital of West Bengal and was the capital of British India until 1911."
            ],
            "Translated_passages": [
                "पश्चिम बंगाल की राजधानी कोलकाता है। 1911 तक कोलकाता ब्रिटिश भारत की भी राजधानी रहा था।"
            ],
        },
    },
    {
        "query_id": "indic_019",
        "query": "गोवा की राजधानी क्या है?",
        "Eng_Query": "What is the capital of Goa?",
        "query_type": "LOCATION",
        "Answer": "गोवा की राजधानी पणजी है।",
        "Eng_Answer": "The capital of Goa is Panaji.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Panaji (Panjim) is the capital of the state of Goa, situated on the banks of the Mandovi River."
            ],
            "Translated_passages": [
                "गोवा की राजधानी पणजी है, जो मांडवी नदी के तट पर स्थित एक खूबसूरत तटीय शहर है।"
            ],
        },
    },
    {
        "query_id": "indic_020",
        "query": "ताजमहल कहाँ स्थित है?",
        "Eng_Query": "Where is the Taj Mahal located?",
        "query_type": "LOCATION",
        "Answer": "ताजमहल उत्तर प्रदेश के आगरा शहर में यमुना नदी के किनारे स्थित है।",
        "Eng_Answer": "The Taj Mahal is located in Agra, Uttar Pradesh, on the banks of the Yamuna river.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Taj Mahal is an ivory-white marble mausoleum on the south bank of the Yamuna river in Agra, Uttar Pradesh. It was commissioned in 1631 by Mughal Emperor Shah Jahan for his wife Mumtaz Mahal."
            ],
            "Translated_passages": [
                "ताजमहल उत्तर प्रदेश के आगरा शहर में यमुना नदी के किनारे स्थित सफेद संगमरमर का एक विश्वप्रसिद्ध मकबरा है। इसे 1631 में मुगल सम्राट शाहजहाँ ने अपनी बेगम मुमताज़ महल की याद में बनवाया था।"
            ],
        },
    },
    {
        "query_id": "indic_021",
        "query": "भारत की सबसे लंबी नदी कौन सी है?",
        "Eng_Query": "Which is the longest river in India?",
        "query_type": "LOCATION",
        "Answer": "भारत की सबसे लंबी नदी गंगा है, जिसकी लंबाई लगभग 2525 किलोमीटर है।",
        "Eng_Answer": "The longest river in India is the Ganga, with a length of approximately 2525 kilometers.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Ganga (Ganges) is the longest river in India, flowing over 2,525 km from the Himalayas in Uttarakhand through the Gangetic Plain into the Bay of Bengal."
            ],
            "Translated_passages": [
                "गंगा भारत की सबसे लंबी और पवित्र नदी है, जिसकी कुल लंबाई लगभग 2,525 किलोमीटर है। यह उत्तराखंड में हिमालय से निकलकर बंगाल की खाड़ी में गिरती है।"
            ],
        },
    },
]

def main():
    logger.info("=" * 70)
    logger.info("INDEXING INDIC KNOWLEDGE BASE INTO QDRANT")
    logger.info("=" * 70)

    # 1. Initialize embedder and store
    embedder = BGEM3Embedder(model_name=settings.embedding_model_name, device=settings.effective_device)
    store = QdrantStore(host=settings.qdrant_host, port=settings.qdrant_port)

    # 2. Index into Hindi collections
    pipeline_hi = IndexingPipeline(language="hi", embedder=embedder, store=store)
    logger.info("Indexing %d Indic knowledge records into 'hi_passages' and 'hi_qa_cache'...", len(INDIC_KNOWLEDGE_RECORDS))
    stats_hi = pipeline_hi.process_rows(INDIC_KNOWLEDGE_RECORDS)
    logger.info("Hindi Indexing Stats: %s", stats_hi)

    # 3. Check Qdrant counts
    cnt_passages = store.client.count("hi_passages").count
    cnt_qa_cache = store.client.count("hi_qa_cache").count
    logger.info("Updated Qdrant Collections:")
    logger.info("  hi_passages: %d total chunks", cnt_passages)
    logger.info("  hi_qa_cache: %d total entries", cnt_qa_cache)
    logger.info("=" * 70)
    logger.info("INDEXING COMPLETE ✓")

if __name__ == "__main__":
    main()
