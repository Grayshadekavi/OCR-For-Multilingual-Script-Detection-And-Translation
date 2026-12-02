"""
Multilingual & Roman Script Parallel Corpora for Ancient & Regional Languages.
Includes Sanskrit (संस्कृतम्), Awadhi, Dogri, Ancient Jewish Aramaic, Ancient Egyptian, and English,
with complete dual-script representation (Native script + Romanized transliteration).
"""

from typing import List, Dict, Any

MULTILINGUAL_CORPUS: List[Dict[str, Any]] = [
    # --- Sanskrit Core Aphorisms & Basic Sentences ---
    {
        "id": "sk_001",
        "lang": "Sanskrit",
        "native": "सत्यमेव जयते नानृतम्",
        "roman": "satyameva jayate nanrtam",
        "sanskrit": "सत्यमेव जयते नानृतम् ।",
        "english": "Truth alone triumphs, not falsehood.",
        "category": "Mundaka Upanishad aphorism"
    },
    {
        "id": "sk_002",
        "lang": "Sanskrit",
        "native": "धर्मो रक्षति रक्षितः",
        "roman": "dharmo rakshati rakshitah",
        "sanskrit": "धर्मो रक्षति रक्षितः ।",
        "english": "Dharma protects those who uphold and protect dharma.",
        "category": "Manusmriti ethical maxim"
    },
    {
        "id": "sk_003",
        "lang": "Sanskrit",
        "native": "सर्वे भवन्तु सुखिनः सर्वे सन्तु निरामयाः",
        "roman": "sarve bhavantu sukhinah sarve santu niramayah",
        "sanskrit": "सर्वे भवन्तु सुखिनः सर्वे सन्तु निरामयाः ।",
        "english": "May all sentient beings be happy, may all be free from illness.",
        "category": "Universal benediction"
    },
    {
        "id": "sk_004",
        "lang": "Sanskrit",
        "native": "वसुधैव कुटुम्बकम्",
        "roman": "vasudhaiva kutumbakam",
        "sanskrit": "वसुधैव कुटुम्बकम् ।",
        "english": "The entire earth is truly one single family.",
        "category": "Maha Upanishad"
    },
    {
        "id": "sk_005",
        "lang": "Sanskrit",
        "native": "अहं गृहं गच्छामि",
        "roman": "aham grham gacchami",
        "sanskrit": "अहं गृहं गच्छामि ।",
        "english": "I am going home.",
        "category": "Basic sentence"
    },
    {
        "id": "sk_006",
        "lang": "Sanskrit",
        "native": "त्वं किं करोषि",
        "roman": "tvam kim karoshi",
        "sanskrit": "त्वं किं करोषि ?",
        "english": "What are you doing?",
        "category": "Basic inquiry"
    },
    {
        "id": "sk_007",
        "lang": "Sanskrit",
        "native": "नमस्ते भ्रातः शुभं प्रभातम्",
        "roman": "namaste bhratah shubham prabhatam",
        "sanskrit": "नमस्ते भ्रातः शुभं प्रभातम् ।",
        "english": "Greetings brother, auspicious good morning.",
        "category": "Daily greeting"
    },
    {
        "id": "sk_008",
        "lang": "Sanskrit",
        "native": "विद्यया विन्दते अमृतम्",
        "roman": "vidyaya vindate amrtam",
        "sanskrit": "विद्यया विन्दते अमृतम् ।",
        "english": "Through true knowledge, one attains immortality.",
        "category": "Kena Upanishad"
    },

    # --- Awadhi (Ramcharitmanas & Epigraphic Classical) ---
    {
        "id": "aw_001",
        "lang": "Awadhi",
        "native": "राम चरित मानस कहि बचन सुहाई",
        "roman": "ram charit manas kahi bachan suhai",
        "sanskrit": "रामः चरितम् मानसः कथयित्वा वचनम् शोभनम् ।",
        "english": "Narrating the sacred Lake of Rama's deeds with auspicious words.",
        "category": "Ramcharitmanas Balkand"
    },
    {
        "id": "aw_002",
        "lang": "Awadhi",
        "native": "मंगल भवन अमंगल हारी द्रवहु सुदसरथ अजिर बिहारी",
        "roman": "mangal bhavan amangal hari dravahu sudasarath ajir bihari",
        "sanskrit": "मङ्गलभवनम् अमङ्गलहारकः दशरथप्राङ्गणविहारी कृपां करोतु ।",
        "english": "The abode of auspiciousness and dispeller of distress, who graces Dasharatha's courtyard.",
        "category": "Ramcharitmanas Mangalacharan"
    },
    {
        "id": "aw_003",
        "lang": "Awadhi",
        "native": "सियावर रामचंद्र की जय भजु",
        "roman": "siyavar ramachandra ki jai bhaju",
        "sanskrit": "सीतापतिः रामचन्द्रस्य विजयः भजस्व ।",
        "english": "Hail the consort of Sita, Lord Ramachandra; revere Him.",
        "category": "Awadhi devotional invocation"
    },
    {
        "id": "aw_004",
        "lang": "Awadhi",
        "native": "जय हनुमान ज्ञान गुन सागर",
        "roman": "jai hanuman gyan gun sagar",
        "sanskrit": "जयतु हनुमान् ज्ञानस्य गुणानां च सागरः ।",
        "english": "Hail Hanuman, the boundless ocean of wisdom and virtue.",
        "category": "Hanuman Chalisa Awadhi"
    },
    {
        "id": "aw_005",
        "lang": "Awadhi",
        "native": "प्रभु कृपा करहु हम पर",
        "roman": "prabhu kripa karahu ham par",
        "sanskrit": "प्रभो अस्मासु कृपां कुरु ।",
        "english": "Lord, bestow your divine grace upon us.",
        "category": "Awadhi prayer"
    },
    {
        "id": "aw_006",
        "lang": "Awadhi",
        "native": "कवन सो काज कठिन जग माहीं",
        "roman": "kavan so kaaj kathin jag maahin",
        "sanskrit": "किं तत् कार्यं कठिनं जगति अस्ति ?",
        "english": "What task in this universe is impossible to accomplish?",
        "category": "Awadhi wisdom"
    },

    # --- Dogri (Takri / Devanagari & Romanized) ---
    {
        "id": "dg_001",
        "lang": "Dogri",
        "native": "मिगी तुंदा देश प्यारा लग्गदा",
        "roman": "migi tunda desh pyara laggada",
        "sanskrit": "मह्यं भवतः देशः अतीव प्रियः रोचते ।",
        "english": "I find your homeland to be dear and beautiful.",
        "category": "Dogri heritage phrase"
    },
    {
        "id": "dg_002",
        "lang": "Dogri",
        "native": "मिगी आक्खेया तुंदा संदेश",
        "roman": "migi aakkheya tunda sandesh",
        "sanskrit": "मह्यम् आख्यातवान् भवतः सन्देशम् ।",
        "english": "He conveyed your message to me.",
        "category": "Dogri speech formula"
    },
    {
        "id": "dg_003",
        "lang": "Dogri",
        "native": "किदां ओ तुंदा हाल चाल",
        "roman": "kidan o tunda haal chaal",
        "sanskrit": "कथम् अस्ति भवतः कुशलम् ?",
        "english": "How are you doing? What is your welfare?",
        "category": "Dogri greeting"
    },
    {
        "id": "dg_004",
        "lang": "Dogri",
        "native": "अप्पां सबी रली मिली कम्म करचे",
        "roman": "appan sabi rali mili kamm karche",
        "sanskrit": "वयम् सर्वे मिलित्वा कार्यं करवाम ।",
        "english": "Let us all unite together and work as one.",
        "category": "Dogri community proverb"
    },
    {
        "id": "dg_005",
        "lang": "Dogri",
        "native": "चंगा दिन होवे तुंदा",
        "roman": "changa din hove tunda",
        "sanskrit": "शुभं दिनं भवतु भवतः ।",
        "english": "May you have a wonderful and pleasant day.",
        "category": "Dogri benediction"
    },

    # --- Ancient Jewish Aramaic (Hebrew Script + Romanized) ---
    {
        "id": "ar_001",
        "lang": "Aramaic",
        "native": "שלם עליכם מלכא בריך",
        "roman": "shalom aleikhem malka brikha",
        "sanskrit": "शान्तिः युष्माकं भवतु हे राजन् धन्यः ।",
        "english": "Peace be upon you, O blessed Sovereign King.",
        "category": "Imperial Aramaic royal salutation"
    },
    {
        "id": "ar_002",
        "lang": "Aramaic",
        "native": "בריך אלהא די בשמיא ובארעא",
        "roman": "brikha elaha di bi-shmayya u-ve-ara",
        "sanskrit": "धन्यः परमात्मा यः स्वर्गे भूमौ च अस्ति ।",
        "english": "Blessed be the Supreme God who dwells in the heavens and on earth.",
        "category": "Biblical/Targumic Aramaic formula"
    },
    {
        "id": "ar_003",
        "lang": "Aramaic",
        "native": "קדיש וקדוש שמה רבא",
        "roman": "qaddish u-qadosh shmeh rabba",
        "sanskrit": "परमपवित्रम् अस्ति तस्य महत् नाम ।",
        "english": "Sanctified and holy is His great transcendent Name.",
        "category": "Aramaic Kaddish prayer"
    },
    {
        "id": "ar_004",
        "lang": "Aramaic",
        "native": "שלמא רבא מן שמיא וחיי טבי",
        "roman": "shlama rabba min shmayya ve-chayyei tavei",
        "sanskrit": "महती शान्तिः स्वर्गात् शुभं जीवनं च भवतु ।",
        "english": "Abundant peace from the heavens and virtuous life be granted.",
        "category": "Aramaic epigraphic greeting"
    },
    {
        "id": "ar_005",
        "lang": "Aramaic",
        "native": "עלמא הדין ועלמא דאתי",
        "roman": "alma ha-din ve-alma de-atei",
        "sanskrit": "अयं लोकः परलोकः च ।",
        "english": "This temporal world and the world that is to come.",
        "category": "Aramaic philosophical distinction"
    },

    # --- Ancient Egyptian (Hieroglyphic Transliteration / Coptic / Romanized) ---
    {
        "id": "eg_001",
        "lang": "Egyptian",
        "native": "anx wda snb",
        "roman": "ankh wedja seneb",
        "sanskrit": "आयुः ऋद्धिः स्वास्थ्यम् च भवतु ।",
        "english": "May you be endowed with Life, Prosperity, and Health.",
        "category": "Pharaonic royal formula (L.P.H.)"
    },
    {
        "id": "eg_002",
        "lang": "Egyptian",
        "native": "netjer nefer neb tawy",
        "roman": "netjer nefer neb tawy",
        "sanskrit": "उत्तमः देवः उभयोः भूम्योः स्वामी ।",
        "english": "The beautiful deity, Lord of the Two Lands.",
        "category": "Royal monument inscription"
    },
    {
        "id": "eg_003",
        "lang": "Egyptian",
        "native": "maat iri em ta",
        "roman": "maat iri em ta",
        "sanskrit": "ऋतं धर्मं च पृथिव्यां कुरु ।",
        "english": "Enact righteousness, cosmic truth, and order upon earth.",
        "category": "Maxims of Ptahhotep"
    },
    {
        "id": "eg_004",
        "lang": "Egyptian",
        "native": "ra di anx djed was",
        "roman": "ra di ankh djed was",
        "sanskrit": "सूर्यदेवः जीवनं स्थैर्यं प्रभुत्वं च ददाति ।",
        "english": "The Sun God Ra bestows life, enduring stability, and divine dominion.",
        "category": "Temple wall epigraph"
    },

    # --- Modern & Pan-Indic Hindi Corpora ---
    {
        "id": "hi_001",
        "lang": "Hindi",
        "native": "भारत एक महान देश है",
        "roman": "bharat ek mahan desh hai",
        "sanskrit": "भारतम् एकं महान् देशः अस्ति ।",
        "english": "India is a great nation.",
        "category": "National motto and general knowledge"
    },
    {
        "id": "hi_002",
        "lang": "Hindi",
        "native": "गूगल ट्रांसलेट एक उपयोगी साधन है",
        "roman": "google translate ek upyogi sadhan hai",
        "sanskrit": "गूगल्-भाषान्तरणम् एकम् उपयोगी साधनम् अस्ति ।",
        "english": "Google Translate is a useful linguistic tool.",
        "category": "Technological linguistic sentence"
    },
    {
        "id": "hi_003",
        "lang": "Hindi",
        "native": "नमस्ते आप कैसे हैं",
        "roman": "namaste aap kaise hain",
        "sanskrit": "नमस्ते भवान् कथम् अस्ति ?",
        "english": "Hello, how are you?",
        "category": "Daily polite conversation"
    },

    # --- Dravidian & Eastern Indic Corpora (Tamil, Telugu, Bengali) ---
    {
        "id": "ta_001",
        "lang": "Tamil",
        "native": "வணக்கம் நண்பரே நலமா",
        "roman": "vanakkam nanbare nalama",
        "sanskrit": "नमस्ते मित्र कुशलम् अस्ति किम् ?",
        "english": "Greetings friend, are you well?",
        "category": "Tamil greeting"
    },
    {
        "id": "te_001",
        "lang": "Telugu",
        "native": "నమస్కారం మీరు ఎలా ఉన్నారు",
        "roman": "namaskaram meeru ela unnaru",
        "sanskrit": "नमस्ते भवन्तः कथम् सन्ति ?",
        "english": "Greetings, how are all of you doing?",
        "category": "Telugu polite inquiry"
    },
    {
        "id": "bn_001",
        "lang": "Bengali",
        "native": "নমস্কার আপনি কেমন আছেন",
        "roman": "nomoshkar apni kemon achen",
        "sanskrit": "नमस्ते भवान् कथम् अस्ति ?",
        "english": "Greetings, how are you?",
        "category": "Bengali polite greeting"
    },
    {
        "id": "en_001",
        "lang": "English_Example",
        "native": "thank you very much for your help",
        "roman": "thank you very much for your help",
        "sanskrit": "भवतः साहाय्यार्थं बहवः धन्यवादाः ।",
        "english": "Thank you very much for your kind help.",
        "category": "Social gratitude"
    },
    {
        "id": "en_002",
        "lang": "English_Example",
        "native": "good morning everyone wish you peace",
        "roman": "good morning everyone wish you peace",
        "sanskrit": "सर्वेभ्यः शुभं प्रभातं शान्तिं च कामये ।",
        "english": "Good morning everyone, wishing you profound peace.",
        "category": "Daily salutation"
    },
    {
        "id": "en_003",
        "lang": "English_Example",
        "native": "peace and knowledge for the whole world",
        "roman": "peace and knowledge for the whole world",
        "sanskrit": "समस्तजगतः कृते शान्तिः ज्ञानं च भवतु ।",
        "english": "May peace and illumined knowledge spread throughout the whole world.",
        "category": "Universal prayer"
    },
    {
        "id": "en_004",
        "lang": "English_Example",
        "native": "I want to go home now",
        "roman": "i want to go home now",
        "sanskrit": "अधुना अहं गृहं गन्तुम् इच्छामि ।",
        "english": "I want to go home now.",
        "category": "Basic sentence"
    },
    {
        "id": "en_005",
        "lang": "English_Example",
        "native": "truth and justice will always triumph",
        "roman": "truth and justice will always triumph",
        "sanskrit": "सत्यं न्यायः च सर्वदा विजयिष्येते ।",
        "english": "Truth and justice will always triumph.",
        "category": "Moral aphorism"
    },
    {
        "id": "en_006",
        "lang": "English_Example",
        "native": "welcome to our sacred temple of learning",
        "roman": "welcome to our sacred temple of learning",
        "sanskrit": "अस्माकं पवित्रविद्यामन्दिरे स्वागतम् अस्ति ।",
        "english": "Welcome to our sacred temple of learning.",
        "category": "Institutional welcome"
    }
]

import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRAPED_CORPUS_FILE = os.path.join(BASE_DIR, "scraped_corpus.json")
ANCIENT_CORPUS_FILE = os.path.join(BASE_DIR, "ancient_script_corpus.json")
SANSKRIT_SHLOKA_FILE = os.path.join(BASE_DIR, "sanskrit_shloka_prose_10k.json")
ILOCR_INDIC_FILE = os.path.join(BASE_DIR, "ilocr_indic_corpus.json")

def _load_all_corpora():
    existing_ids = {e.get("id") for e in MULTILINGUAL_CORPUS}
    
    # 1. Load 171-record Ancient Script Revival & Sanskrit Concordance Multilingual NLP Corpus
    if os.path.exists(ANCIENT_CORPUS_FILE):
        try:
            with open(ANCIENT_CORPUS_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
                for e in entries:
                    if e.get("id") not in existing_ids:
                        MULTILINGUAL_CORPUS.append(e)
                        existing_ids.add(e.get("id"))
        except Exception:
            pass

    # 2. Load Sanskrit Shloka & Prose Dataset (10k+ style corpus: dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k)
    if os.path.exists(SANSKRIT_SHLOKA_FILE):
        try:
            with open(SANSKRIT_SHLOKA_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
                for e in entries:
                    if e.get("id") not in existing_ids:
                        # Ensure fields match pipeline expectations
                        if "sanskrit" not in e and "native" in e:
                            e["sanskrit"] = e["native"]
                        MULTILINGUAL_CORPUS.append(e)
                        existing_ids.add(e.get("id"))
        except Exception:
            pass

    # 3. Load IIIT-H NLTM Indic OCR Dataset Corpus (https://ilocr.iiit.ac.in/dataset/)
    if os.path.exists(ILOCR_INDIC_FILE):
        try:
            with open(ILOCR_INDIC_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
                if isinstance(entries, list):
                    for e in entries:
                        if e.get("id") not in existing_ids:
                            if "sanskrit" not in e and "native" in e:
                                e["sanskrit"] = e["native"]
                            MULTILINGUAL_CORPUS.append(e)
                            existing_ids.add(e.get("id"))
        except Exception:
            pass

    # 4. Load dynamic scraped corpus
    if os.path.exists(SCRAPED_CORPUS_FILE):
        try:
            with open(SCRAPED_CORPUS_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
                if isinstance(entries, list):
                    for e in entries:
                        if e.get("id") not in existing_ids:
                            MULTILINGUAL_CORPUS.append(e)
                            existing_ids.add(e.get("id"))
        except Exception:
            pass

_load_all_corpora()

def get_corpus() -> List[Dict[str, Any]]:
    return MULTILINGUAL_CORPUS

def add_corpus_entry(entry: Dict[str, Any]):
    MULTILINGUAL_CORPUS.append(entry)
    # Persist to scraped_corpus.json
    try:
        current_saved = []
        if os.path.exists(SCRAPED_CORPUS_FILE):
            with open(SCRAPED_CORPUS_FILE, "r", encoding="utf-8") as f:
                current_saved = json.load(f)
        current_saved.append(entry)
        with open(SCRAPED_CORPUS_FILE, "w", encoding="utf-8") as f:
            json.dump(current_saved, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
