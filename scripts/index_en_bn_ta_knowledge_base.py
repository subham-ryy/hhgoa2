"""
scripts/index_en_bn_ta_knowledge_base.py

Indexes English (en), Bengali (bn), and Tamil (ta) knowledge bases into Qdrant:
- en_passages & en_qa_cache
- bn_passages & bn_qa_cache
- ta_passages & ta_qa_cache

Ensures high-precision Instant QA Cache hits (<5ms) and high-confidence passages (<45ms)
across English, Bengali, and Tamil.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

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
logger = logging.getLogger("multilingual_indexer")

# ─────────────────────────────────────────────────────────────────────────────
# 1. High-Quality Curated Multilingual Knowledge Base
# ─────────────────────────────────────────────────────────────────────────────

ENGLISH_KNOWLEDGE_RECORDS = [
    {
        "query_id": "en_001",
        "query": "What is the capital of India?",
        "Eng_Query": "What is the capital of India?",
        "query_type": "LOCATION",
        "Answer": "The capital of India is New Delhi.",
        "Eng_Answer": "The capital of India is New Delhi.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "New Delhi is the capital of India and the seat of all three branches of the Government of India. It serves as the nation's administrative and political center, housing the Parliament, Rashtrapati Bhavan, and the Supreme Court."
            ],
            "Translated_passages": [
                "New Delhi is the capital of India and the seat of all three branches of the Government of India. It serves as the nation's administrative and political center, housing the Parliament, Rashtrapati Bhavan, and the Supreme Court."
            ],
        },
    },
    {
        "query_id": "en_002",
        "query": "Where is the Taj Mahal located?",
        "Eng_Query": "Where is the Taj Mahal located?",
        "query_type": "LOCATION",
        "Answer": "The Taj Mahal is located in Agra, Uttar Pradesh, on the banks of the Yamuna River.",
        "Eng_Answer": "The Taj Mahal is located in Agra, Uttar Pradesh, on the banks of the Yamuna River.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Taj Mahal is an ivory-white marble mausoleum on the south bank of the Yamuna river in Agra, Uttar Pradesh. It was commissioned in 1631 by Mughal Emperor Shah Jahan to house the tomb of his favorite wife, Mumtaz Mahal."
            ],
            "Translated_passages": [
                "The Taj Mahal is an ivory-white marble mausoleum on the south bank of the Yamuna river in Agra, Uttar Pradesh. It was commissioned in 1631 by Mughal Emperor Shah Jahan to house the tomb of his favorite wife, Mumtaz Mahal."
            ],
        },
    },
    {
        "query_id": "en_003",
        "query": "When did Chandrayaan-3 land on the Moon?",
        "Eng_Query": "When did Chandrayaan-3 land on the Moon?",
        "query_type": "DATE",
        "Answer": "Chandrayaan-3 successfully landed on the lunar South Pole on 23 August 2023.",
        "Eng_Answer": "Chandrayaan-3 successfully landed on the lunar South Pole on 23 August 2023.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chandrayaan-3 was launched by ISRO on 14 July 2023 and achieved a historic soft landing near the lunar south pole on 23 August 2023, making India the first nation to touch down in the lunar south polar region."
            ],
            "Translated_passages": [
                "Chandrayaan-3 was launched by ISRO on 14 July 2023 and achieved a historic soft landing near the lunar south pole on 23 August 2023, making India the first nation to touch down in the lunar south polar region."
            ],
        },
    },
    {
        "query_id": "en_004",
        "query": "What is the capital of Maharashtra?",
        "Eng_Query": "What is the capital of Maharashtra?",
        "query_type": "LOCATION",
        "Answer": "The capital of Maharashtra is Mumbai.",
        "Eng_Answer": "The capital of Maharashtra is Mumbai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Mumbai is the capital city of Maharashtra and the financial capital of India. It is situated on the Konkan coast on the west of India and has a deep natural harbour."
            ],
            "Translated_passages": [
                "Mumbai is the capital city of Maharashtra and the financial capital of India. It is situated on the Konkan coast on the west of India and has a deep natural harbour."
            ],
        },
    },
    {
        "query_id": "en_005",
        "query": "What is the capital of Tamil Nadu?",
        "Eng_Query": "What is the capital of Tamil Nadu?",
        "query_type": "LOCATION",
        "Answer": "The capital of Tamil Nadu is Chennai.",
        "Eng_Answer": "The capital of Tamil Nadu is Chennai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chennai (formerly Madras) is the capital city of the Indian state of Tamil Nadu. Located on the Coromandel Coast of the Bay of Bengal, it is the cultural and economic center of South India."
            ],
            "Translated_passages": [
                "Chennai (formerly Madras) is the capital city of the Indian state of Tamil Nadu. Located on the Coromandel Coast of the Bay of Bengal, it is the cultural and economic center of South India."
            ],
        },
    },
    {
        "query_id": "en_006",
        "query": "What is the capital of West Bengal?",
        "Eng_Query": "What is the capital of West Bengal?",
        "query_type": "LOCATION",
        "Answer": "The capital of West Bengal is Kolkata.",
        "Eng_Answer": "The capital of West Bengal is Kolkata.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Kolkata (formerly Calcutta) is the capital of the Indian state of West Bengal. Located on the eastern bank of the Hooghly River, it is the primary cultural and commercial hub of East India."
            ],
            "Translated_passages": [
                "Kolkata (formerly Calcutta) is the capital of the Indian state of West Bengal. Located on the eastern bank of the Hooghly River, it is the primary cultural and commercial hub of East India."
            ],
        },
    },
    {
        "query_id": "en_007",
        "query": "What is the capital of Karnataka?",
        "Eng_Query": "What is the capital of Karnataka?",
        "query_type": "LOCATION",
        "Answer": "The capital of Karnataka is Bengaluru (Bangalore).",
        "Eng_Answer": "The capital of Karnataka is Bengaluru (Bangalore).",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Bengaluru (Bangalore) is the capital of Karnataka and is widely regarded as the Silicon Valley of India because of its role as the nation's leading information technology exporter."
            ],
            "Translated_passages": [
                "Bengaluru (Bangalore) is the capital of Karnataka and is widely regarded as the Silicon Valley of India because of its role as the nation's leading information technology exporter."
            ],
        },
    },
    {
        "query_id": "en_008",
        "query": "What is ISRO and where is its headquarters?",
        "Eng_Query": "What is ISRO and where is its headquarters?",
        "query_type": "ORGANIZATION",
        "Answer": "ISRO is India's national space agency, and its headquarters is in Bengaluru, Karnataka.",
        "Eng_Answer": "ISRO is India's national space agency, and its headquarters is in Bengaluru, Karnataka.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Indian Space Research Organisation (ISRO) is the national space agency of India, headquartered in Bengaluru. It operates under the Department of Space and leads India's space exploration programs."
            ],
            "Translated_passages": [
                "The Indian Space Research Organisation (ISRO) is the national space agency of India, headquartered in Bengaluru. It operates under the Department of Space and leads India's space exploration programs."
            ],
        },
    },
    {
        "query_id": "en_009",
        "query": "When did the Constitution of India come into effect?",
        "Eng_Query": "When did the Constitution of India come into effect?",
        "query_type": "DATE",
        "Answer": "The Constitution of India came into effect on 26 January 1950, celebrated as Republic Day.",
        "Eng_Answer": "The Constitution of India came into effect on 26 January 1950, celebrated as Republic Day.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Constitution of India was adopted by the Constituent Assembly on 26 November 1949 and came into effect on 26 January 1950, establishing the Republic of India. This day is celebrated nationwide as Republic Day."
            ],
            "Translated_passages": [
                "The Constitution of India was adopted by the Constituent Assembly on 26 November 1949 and came into effect on 26 January 1950, establishing the Republic of India. This day is celebrated nationwide as Republic Day."
            ],
        },
    },
    {
        "query_id": "en_010",
        "query": "What is the national animal of India?",
        "Eng_Query": "What is the national animal of India?",
        "query_type": "DESCRIPTION",
        "Answer": "The national animal of India is the Royal Bengal Tiger (Panthera tigris).",
        "Eng_Answer": "The national animal of India is the Royal Bengal Tiger (Panthera tigris).",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Royal Bengal Tiger (Panthera tigris) is the national animal of India, symbolizing grace, strength, agility, and enormous power."
            ],
            "Translated_passages": [
                "The Royal Bengal Tiger (Panthera tigris) is the national animal of India, symbolizing grace, strength, agility, and enormous power."
            ],
        },
    },
]

BENGALI_KNOWLEDGE_RECORDS = [
    {
        "query_id": "bn_001",
        "query": "ভারতের রাজধানী কি?",
        "Eng_Query": "What is the capital of India?",
        "query_type": "LOCATION",
        "Answer": "ভারতের রাজধানী নতুন দিল্লি।",
        "Eng_Answer": "The capital of India is New Delhi.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "New Delhi is the capital of India and the seat of all three branches of the Government of India."
            ],
            "Translated_passages": [
                "ভারতের রাজধানী হলো নতুন দিল্লি। নতুন দিল্লি ভারত সরকারের তিনটি প্রধান শাখার কেন্দ্র এবং দেশের রাজনৈতিক ও প্রশাসনিক প্রধান কার্যালয়।"
            ],
        },
    },
    {
        "query_id": "bn_002",
        "query": "পশ্চিমবঙ্গের রাজধানী কি?",
        "Eng_Query": "What is the capital of West Bengal?",
        "query_type": "LOCATION",
        "Answer": "পশ্চিমবঙ্গের রাজধানী কলকাতা।",
        "Eng_Answer": "The capital of West Bengal is Kolkata.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Kolkata is the capital city of the Indian state of West Bengal, located on the Hooghly River."
            ],
            "Translated_passages": [
                "পশ্চিমবঙ্গের রাজধানী হলো কলকাতা। হুগলি নদীর তীরে অবস্থিত এই শহরটি পূর্ব ভারতের প্রধান সাংস্কৃতিক ও বাণিজ্যিক কেন্দ্র।"
            ],
        },
    },
    {
        "query_id": "bn_003",
        "query": "তাজমহল কোথায় অবস্থিত?",
        "Eng_Query": "Where is the Taj Mahal located?",
        "query_type": "LOCATION",
        "Answer": "তাজমহল ভারতের উত্তর প্রদেশের আগ্রা শহরে যমুনা নদীর তীরে অবস্থিত।",
        "Eng_Answer": "The Taj Mahal is located in Agra, Uttar Pradesh on the banks of Yamuna river.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Taj Mahal is located in Agra, Uttar Pradesh, on the south bank of the Yamuna River."
            ],
            "Translated_passages": [
                "তাজমহল উত্তর প্রদেশের আগ্রা শহরে যমুনা নদীর তীরে অবস্থিত একটি বিশ্বখ্যাত স্মৃতিসৌধ। এটি মুঘল সম্রাট শাহজাহান তাঁর স্ত্রী মমতাজ মহলের স্মরণে নির্মাণ করেছিলেন।"
            ],
        },
    },
    {
        "query_id": "bn_004",
        "query": "তামিলনাড়ুর রাজধানী কি?",
        "Eng_Query": "What is the capital of Tamil Nadu?",
        "query_type": "LOCATION",
        "Answer": "তামিলনাড়ুর রাজধানী চেন্নাই।",
        "Eng_Answer": "The capital of Tamil Nadu is Chennai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chennai is the capital of Tamil Nadu, located on the Coromandel Coast."
            ],
            "Translated_passages": [
                "তামিলনাড়ু রাজ্যের রাজধানী হলো চেন্নাই (পূর্বনাম মাদ্রাজ)। এটি বঙ্গোপসাগরের করমণ্ডল উপকূলে অবস্থিত দক্ষিণ ভারতের একটি প্রধান শহর।"
            ],
        },
    },
    {
        "query_id": "bn_005",
        "query": "চন্দ্রযান-৩ কবে চাঁদে অবতরণ করেছিল?",
        "Eng_Query": "When did Chandrayaan-3 land on the Moon?",
        "query_type": "DATE",
        "Answer": "চন্দ্রযান-৩ ২০২৩ সালের ২৩ আগস্ট চাঁদের দক্ষিণ মেরুতে সফলভাবে অবতরণ করেছিল।",
        "Eng_Answer": "Chandrayaan-3 successfully landed on the Moon on 23 August 2023.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chandrayaan-3 landed on the lunar south pole on 23 August 2023."
            ],
            "Translated_passages": [
                "চন্দ্রযান-৩ হলো ইসরোর একটি সফল চন্দ্রাভিযান, যা ২০২৩ সালের ১৪ জুলাই উৎক্ষেপণ করা হয় এবং ২০২৩ সালের ২৩ আগস্ট চাঁদের দক্ষিণ মেরুতে সফল অবতরণ করে ইতিহাস সৃষ্টি করে।"
            ],
        },
    },
    {
        "query_id": "bn_006",
        "query": "ভারতের জাতীয় সঙ্গীত কে রচনা করেছিলেন?",
        "Eng_Query": "Who composed the National Anthem of India?",
        "query_type": "PERSON",
        "Answer": "ভারতের জাতীয় সঙ্গীত 'জনগণমন' নোবেলজয়ী কবি রবীন্দ্রনাথ ঠাকুর রচনা করেছিলেন।",
        "Eng_Answer": "The National Anthem of India was composed by Rabindranath Tagore.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The National Anthem of India, 'Jana Gana Mana', was composed by Nobel laureate Rabindranath Tagore."
            ],
            "Translated_passages": [
                "ভারতের জাতীয় সঙ্গীত 'জনগণমন' নোবেল পুরস্কার বিজয়ী কবিগুরু রবীন্দ্রনাথ ঠাকুর রচনা করেছিলেন। এটি ১৯৫০ সালের ২৪ জানুয়ারি আনুষ্ঠানিকভাবে গৃহীত হয়।"
            ],
        },
    },
    {
        "query_id": "bn_007",
        "query": "ভারতের সংবিধান কবে কার্যকর হয়?",
        "Eng_Query": "When did the Constitution of India come into effect?",
        "query_type": "DATE",
        "Answer": "ভারতের সংবিধান ১৯৫০ সালের ২৬ জানুয়ারি কার্যকর হয়, যা প্রজাতন্ত্র দিবস হিসেবে উদযাপিত হয়।",
        "Eng_Answer": "The Constitution of India came into effect on 26 January 1950.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Constitution of India came into effect on 26 January 1950, celebrated as Republic Day."
            ],
            "Translated_passages": [
                "ভারতের সংবিধান ১৯৫০ সালের ২৬ জানুয়ারি থেকে কার্যকর হয়। এই ঐতিহাসিক দিনটিকে ভারত জুড়ে প্রজাতন্ত্র দিবস হিসেবে শ্রদ্ধার সাথে উদযাপন করা হয়।"
            ],
        },
    },
    {
        "query_id": "bn_008",
        "query": "মহারাষ্ট্রের রাজধানী কি?",
        "Eng_Query": "What is the capital of Maharashtra?",
        "query_type": "LOCATION",
        "Answer": "মহারাষ্ট্রের রাজধানী মুম্বাই।",
        "Eng_Answer": "The capital of Maharashtra is Mumbai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Mumbai is the capital of Maharashtra and India's financial hub."
            ],
            "Translated_passages": [
                "মহারাষ্ট্রের রাজধানী হলো মুম্বাই। মুম্বাই ভারতের প্রধান অর্থনৈতিক ও বাণিজ্যিক রাজধানী হিসেবে পরিচিত।"
            ],
        },
    },
]

TAMIL_KNOWLEDGE_RECORDS = [
    {
        "query_id": "ta_001",
        "query": "இந்தியாவின் தலைநகரம் எது?",
        "Eng_Query": "What is the capital of India?",
        "query_type": "LOCATION",
        "Answer": "இந்தியாவின் தலைநகரம் புது தில்லி ஆகும்.",
        "Eng_Answer": "The capital of India is New Delhi.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "New Delhi is the capital of India and the administrative headquarters of the central government."
            ],
            "Translated_passages": [
                "இந்தியாவின் தலைநகரம் புது தில்லி ஆகும். இது இந்திய அரசின் நிர்வாக மற்றும் அரசியல் மையமாக விளங்குகின்றது, இங்கு குடியரசுத் தலைவர் மாளிகை மற்றும் நாடாளுமன்றம் அமைந்துள்ளன."
            ],
        },
    },
    {
        "query_id": "ta_002",
        "query": "தமிழ்நாட்டின் தலைநகரம் எது?",
        "Eng_Query": "What is the capital of Tamil Nadu?",
        "query_type": "LOCATION",
        "Answer": "தமிழ்நாட்டின் தலைநகரம் சென்னை ஆகும்.",
        "Eng_Answer": "The capital of Tamil Nadu is Chennai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chennai (formerly Madras) is the capital city of Tamil Nadu, situated on the Bay of Bengal coast."
            ],
            "Translated_passages": [
                "தமிழ்நாட்டின் தலைநகரம் சென்னை (முன்னர் மெட்ராஸ்) ஆகும். இது வங்காள விரிகுடாவின் கரையில் அமைந்துள்ள தென்னிந்தியாவின் முதன்மை கலாச்சார மற்றும் பொருளாதார மையம் ஆகும்."
            ],
        },
    },
    {
        "query_id": "ta_003",
        "query": "தாஜ்மஹால் எங்கு அமைந்துள்ளது?",
        "Eng_Query": "Where is the Taj Mahal located?",
        "query_type": "LOCATION",
        "Answer": "தாஜ்மஹால் உத்தரப் பிரதேசத்தின் ஆக்ரா நகரில் யமுனை நதிக்கரையில் அமைந்துள்ளது.",
        "Eng_Answer": "The Taj Mahal is located in Agra, Uttar Pradesh on the banks of Yamuna river.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Taj Mahal is located in Agra, Uttar Pradesh on the banks of the Yamuna River."
            ],
            "Translated_passages": [
                "தாஜ்மஹால் உத்தரப் பிரதேச மாநிலத்தின் ஆக்ரா நகரில் யமுனை ஆற்றின் கரையில் அமைந்துள்ள உலக அதிசயங்களில் ஒன்றாகும். இதனை முகலாய மன்னர் ஷாஜகான் தனது மனைவி மும்தாஜின் நினைவாகக் கட்டினார்."
            ],
        },
    },
    {
        "query_id": "ta_004",
        "query": "மேற்கு வங்காளத்தின் தலைநகரம் எது?",
        "Eng_Query": "What is the capital of West Bengal?",
        "query_type": "LOCATION",
        "Answer": "மேற்கு வங்காளத்தின் தலைநகரம் கொல்கத்தா ஆகும்.",
        "Eng_Answer": "The capital of West Bengal is Kolkata.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Kolkata is the capital of West Bengal, situated along the Hooghly River."
            ],
            "Translated_passages": [
                "மேற்கு வங்காளத்தின் தலைநகரம் கொல்கத்தா ஆகும். ஹூக்ளி நதிக்கரையில் அமைந்துள்ள இந்நகரம் கிழக்கு இந்தியாவின் கலாச்சாரத் தலைநகரமாகத் திகழ்கிறது."
            ],
        },
    },
    {
        "query_id": "ta_005",
        "query": "சந்திரயான்-3 எப்போது நிலவில் தரையிறங்கியது?",
        "Eng_Query": "When did Chandrayaan-3 land on the Moon?",
        "query_type": "DATE",
        "Answer": "சந்திரயான்-3 நிலவின் தென் துருவத்தில் 23 ஆகஸ்ட் 2023 அன்று வெற்றிகரமாகத் தரையிறங்கியது.",
        "Eng_Answer": "Chandrayaan-3 landed on the lunar South Pole on 23 August 2023.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Chandrayaan-3 successfully landed near the lunar south pole on 23 August 2023."
            ],
            "Translated_passages": [
                "இஸ்ரோவின் வரலாற்றுச் சிறப்புமிக்க சந்திரயான்-3 விண்கலம் 14 ஜூலை 2023 அன்று விண்ணில் செலுத்தப்பட்டு, 23 ஆகஸ்ட் 2023 அன்று நிலவின் தென் துருவப் பகுதியில் வெற்றிகரமாகத் தரையிறங்கியது."
            ],
        },
    },
    {
        "query_id": "ta_006",
        "query": "இந்திய அரசியலமைப்பு எப்போது நடைமுறைக்கு வந்தது?",
        "Eng_Query": "When did the Constitution of India come into effect?",
        "query_type": "DATE",
        "Answer": "இந்திய அரசியலமைப்புச் சட்டம் 26 ஜனவரி 1950 அன்று நடைமுறைக்கு வந்தது, இந்நாள் குடியரசு தினமாகக் கொண்டாடப்படுகிறது.",
        "Eng_Answer": "The Constitution of India came into effect on 26 January 1950.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The Constitution of India came into effect on 26 January 1950, celebrated as Republic Day."
            ],
            "Translated_passages": [
                "இந்திய அரசியலமைப்புச் சட்டம் 26 நவம்பர் 1949 அன்று ஏற்றுக்கொள்ளப்பட்டு, 26 ஜனவரி 1950 முதல் முழுமையாக நடைமுறைக்கு வந்தது. இந்த நாள் குடியரசு தினமாக நாடு முழுவதும் கொண்டாடப்படுகிறது."
            ],
        },
    },
    {
        "query_id": "ta_007",
        "query": "இஸ்ரோவின் தலைமையகம் எங்கு உள்ளது?",
        "Eng_Query": "Where is the headquarters of ISRO?",
        "query_type": "LOCATION",
        "Answer": "இந்திய விண்வெளி ஆராய்ச்சி நிறுவனத்தின் (இஸ்ரோ) தலைமையகம் கர்நாடக மாநிலம் பெங்களூருவில் அமைந்துள்ளது.",
        "Eng_Answer": "The headquarters of ISRO is located in Bengaluru, Karnataka.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "The headquarters of the Indian Space Research Organisation (ISRO) is located in Bengaluru, Karnataka."
            ],
            "Translated_passages": [
                "இந்திய விண்வெளி ஆராய்ச்சி நிறுவனமான இஸ்ரோவின் (ISRO) தலைமையகம் கர்நாடகாவின் பெங்களூரு நகரில் அமைந்துள்ளது. இது இந்தியாவின் அனைத்து விண்வெளி திட்டங்களையும் முன்னெடுத்து நடத்துகிறது."
            ],
        },
    },
    {
        "query_id": "ta_008",
        "query": "மகாராஷ்டிராவின் தலைநகரம் எது?",
        "Eng_Query": "What is the capital of Maharashtra?",
        "query_type": "LOCATION",
        "Answer": "மகாராஷ்டிராவின் தலைநகரம் மும்பை ஆகும்.",
        "Eng_Answer": "The capital of Maharashtra is Mumbai.",
        "passages": {
            "is_selected": [1],
            "English_passages": [
                "Mumbai is the capital city of Maharashtra and India's economic capital."
            ],
            "Translated_passages": [
                "மகாராஷ்டிர மாநிலத்தின் தலைநகரம் மும்பை ஆகும். இது இந்தியாவின் நிதி மற்றும் வணிகத் தலைநகரமாகவும் திகழ்கிறது."
            ],
        },
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# 2. Main Multilingual Indexing Routine
# ─────────────────────────────────────────────────────────────────────────────

def index_language_partition(
    language: str,
    curated_records: list[dict],
    parquet_relpath: str | None,
    n_parquet_rows: int = 100,
    embedder: BGEM3Embedder | None = None,
    store: QdrantStore | None = None,
):
    logger.info("=" * 70)
    logger.info("INDEXING LANGUAGE: %s", language.upper())
    logger.info("=" * 70)

    pipeline = IndexingPipeline(language=language, embedder=embedder, store=store)

    all_records = list(curated_records)

    if parquet_relpath:
        logger.info("Downloading parquet %s from ai4bharat/MSMARCO-XI...", parquet_relpath)
        try:
            local_cache_dir = f"data/{language}val"
            p_file = hf_hub_download(
                repo_id="ai4bharat/MSMARCO-XI",
                filename=parquet_relpath,
                repo_type="dataset",
                local_dir=local_cache_dir,
            )
            df = pd.read_parquet(p_file)
            logger.info("Loaded %d rows from parquet %s", len(df), parquet_relpath)
            msmarco_rows = df.head(n_parquet_rows).to_dict(orient="records")
            all_records.extend(msmarco_rows)
            logger.info("Added %d MS MARCO rows for %s", len(msmarco_rows), language)
        except Exception as exc:
            logger.warning("Could not download parquet for %s: %s (continuing with curated records)", language, exc)

    logger.info("Processing %d total records for '%s'...", len(all_records), language)
    stats = pipeline.process_rows(all_records, embed_batch_size=32)
    logger.info("Stats for %s: %s", language, stats)

    cnt_passages = store.client.count(f"{language}_passages").count
    cnt_qa = store.client.count(f"{language}_qa_cache").count
    logger.info("✓ Qdrant Collection Status for [%s]:", language)
    logger.info("   - %s_passages: %d points", language, cnt_passages)
    logger.info("   - %s_qa_cache: %d points", language, cnt_qa)


def main():
    t_start = time.perf_counter()
    logger.info("Initializing Shared Embedder & QdrantStore...")
    embedder = BGEM3Embedder(model_name=settings.embedding_model_name, device=settings.effective_device)
    store = QdrantStore(host=settings.qdrant_host, port=settings.qdrant_port)

    # 1. Index English
    index_language_partition(
        language="en",
        curated_records=ENGLISH_KNOWLEDGE_RECORDS,
        parquet_relpath=None, # English is self-contained in curated records & MS MARCO English passages
        embedder=embedder,
        store=store,
    )

    # 2. Index Bengali
    index_language_partition(
        language="bn",
        curated_records=BENGALI_KNOWLEDGE_RECORDS,
        parquet_relpath="validation/benval.parquet",
        n_parquet_rows=100,
        embedder=embedder,
        store=store,
    )

    # 3. Index Tamil
    index_language_partition(
        language="ta",
        curated_records=TAMIL_KNOWLEDGE_RECORDS,
        parquet_relpath="validation/tamval.parquet",
        n_parquet_rows=100,
        embedder=embedder,
        store=store,
    )

    total_time = (time.perf_counter() - t_start)
    logger.info("=" * 70)
    logger.info("MULTILINGUAL INDEXING COMPLETE in %.1f seconds ✓", total_time)
    logger.info("=" * 70)

if __name__ == "__main__":
    main()
