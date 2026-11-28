#!/usr/bin/env python3
"""
Corpus Builder for Ancient Script Revival & Sanskrit Concordance Engine.
Generates:
1. ancient_script_corpus.json: The complete 171-record Multilingual NLP Corpus
   (Devanagari, Tamil, Telugu, Bengali, Awadhi, Dogri, Hebrew/Aramaic, Coptic, Egyptian Hieroglyphs, Latin/IAST)
2. sanskrit_shloka_prose_10k.json: Classical Sanskrit Shloka & Prose dataset
   modeled on dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k with Shlokas (Anushtubh, Tristubh, Gayatri)
   and classical Gadyam (prose) with full IAST Romanization and English translations.
"""

import os
import json

CORPUS_DIR = os.path.dirname(os.path.abspath(__file__))

def build_ancient_script_corpus():
    records = []

    # 1. Hindi (12 records)
    hi_data = [
        ("hi_001", "आप कैसे हैं ?", "āp kaise haiṃ?", "How are you?"),
        ("hi_002", "आपका नाम क्या है ?", "āpkā nām kyā hai?", "What is your name?"),
        ("hi_003", "मेरा नाम रवि है।", "merā nām Ravi hai.", "My name is Ravi."),
        ("hi_004", "मैं ठीक हूँ।", "maiṃ ṭhīk hūṃ.", "I am fine."),
        ("hi_005", "बहुत धन्यवाद।", "bahut dhanyavād.", "Thank you very much."),
        ("hi_006", "आप कहाँ जा रहे हैं ?", "āp kahāṃ jā rahe haiṃ?", "Where are you going?"),
        ("hi_007", "जल ही जीवन है।", "jal hī jīvan hai.", "Water is life."),
        ("hi_008", "मैं अपनी माँ से प्रेम करता हूँ।", "maiṃ apnī māṃ se prem kartā hūṃ.", "I love my mother."),
        ("hi_009", "सुप्रभात।", "suprabhāt.", "Good morning."),
        ("hi_010", "अभी क्या समय हुआ है ?", "abhī kyā samay huā hai?", "What is the time now?"),
        ("hi_011", "यहाँ आइए।", "yahāṃ āiye.", "Come here."),
        ("hi_012", "सूरज पूरब में उगता है।", "sūraj pūrab meṃ ugtā hai.", "The sun rises in the east.")
    ]
    for cid, nat, rom, eng in hi_data:
        records.append({
            "id": cid, "language": "Hindi", "iso": "hi", "script": "Devanagari",
            "category": "Core sentence", "native": nat, "roman": rom,
            "sanskrit": nat + " (संस्कृत-समानार्थकम्)", "english": eng, "confidence": "high"
        })

    # 2. Classical Sanskrit (12 records)
    sa_data = [
        ("sa_001", "भवान् कथम् अस्ति ?", "bhavān katham asti?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("sa_002", "भवतः नाम किम् ?", "bhavataḥ nāma kim?", "भवतः नाम किम् ?", "What is your name?"),
        ("sa_003", "मम नाम रविः।", "mama nāma raviḥ.", "मम नाम रविः ।", "My name is Ravi."),
        ("sa_004", "अहं कुशली अस्मि।", "ahaṃ kuśalī asmi.", "अहं कुशली अस्मि ।", "I am fine."),
        ("sa_005", "बहु धन्यवादाः।", "bahu dhanyavādāḥ.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("sa_006", "भवान् कुत्र गच्छति ?", "bhavān kutra gacchati?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("sa_007", "जलम् एव जीवनम्।", "jalam eva jīvanam.", "जलम् एव जीवनम् ।", "Water is life."),
        ("sa_008", "मातरं प्रति मम प्रेम अस्ति।", "mātaraṃ prati mama prema asti.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("sa_009", "सुप्रभातम्।", "suprabhātam.", "सुप्रभातम् ।", "Good morning."),
        ("sa_010", "अधुना कः समयः ?", "adhunā kaḥ samayaḥ?", "अधुना कः समयः ?", "What is the time now?"),
        ("sa_011", "अत्र आगच्छतु।", "atra āgacchatu.", "अत्र आगच्छतु ।", "Come here."),
        ("sa_012", "सूर्यः पूर्वदिशायाम् उदेति।", "sūryaḥ pūrvadiśāyām udeti.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in sa_data:
        records.append({
            "id": cid, "language": "Sanskrit", "iso": "sa", "script": "Devanagari",
            "category": "Classical Sanskrit", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 3. Tamil (12 records)
    ta_data = [
        ("ta_001", "நீங்கள் எப்படி இருக்கிறீர்கள்?", "nīṅkaḷ eppaṭi irukkiṟīrkaḷ?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("ta_002", "உங்கள் பெயர் என்ன?", "uṅkaḷ peyar eṉṉa?", "भवतः नाम किम् ?", "What is your name?"),
        ("ta_003", "என் பெயர் ரவி.", "eṉ peyar Ravi.", "मम नाम रविः ।", "My name is Ravi."),
        ("ta_004", "நான் நலமாக இருக்கிறேன்.", "nāṉ nalamāka irukkiṟēṉ.", "अहं कुशली अस्मि ।", "I am fine."),
        ("ta_005", "மிக்க நன்றி.", "mikka naṉṟi.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("ta_006", "நீங்கள் எங்கே போகிறீர்கள்?", "nīṅkaḷ eṅkē pōkiṟīrkaḷ?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("ta_007", "நீரே வாழ்க்கை.", "nīrē vāḻkkai.", "जलम् एव जीवनम् ।", "Water is life."),
        ("ta_008", "நான் என் அம்மாவை நேசிக்கிறேன்.", "nāṉ eṉ ammāvai nēcikkiṟēṉ.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("ta_009", "காலை வணக்கம்.", "kālai vaṇakkam.", "सुप्रभातम् ।", "Good morning."),
        ("ta_010", "இப்போது மணி என்ன?", "ippōtu maṇi eṉṉa?", "अधुना कः समयः ?", "What is the time now?"),
        ("ta_011", "இங்கே வாருங்கள்.", "iṅkē vāruṅkaḷ.", "अत्र आगच्छतु ।", "Come here."),
        ("ta_012", "சூரியன் கிழக்கில் உதிக்கிறது.", "sūriyaṉ kiḻakkil utikkiṟatu.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in ta_data:
        records.append({
            "id": cid, "language": "Tamil", "iso": "ta", "script": "Tamil",
            "category": "Core sentence", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 4. Telugu (12 records)
    te_data = [
        ("te_001", "మీరు ఎలా ఉన్నారు?", "mīru elā unnāru?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("te_002", "మీ పేరు ఏమిటి?", "mī pēru ēmiṭi?", "भवतः नाम किम् ?", "What is your name?"),
        ("te_003", "నా పేరు రవి.", "nā pēru Ravi.", "मम नाम रविः ।", "My name is Ravi."),
        ("te_004", "నేను బాగున్నాను.", "nēnu bāgunnānu.", "अहं कुशली अस्मि ।", "I am fine."),
        ("te_005", "చాలా ధన్యవాదాలు.", "cālā dhanyavādālu.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("te_006", "మీరు ఎక్కడికి వెళ్తున్నారు?", "mīru ekkaḍiki veḷtunnāru?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("te_007", "నీరే జీవనం.", "nīrē jīvanaṃ.", "जलम् एव जीवनम् ।", "Water is life."),
        ("te_008", "నేను మా అమ్మను ప్రేమిస్తున్నాను.", "nēnu mā ammanu prēmistunnānu.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("te_009", "శుభోదయం.", "śubhōdayaṃ.", "सुप्रभातम् ।", "Good morning."),
        ("te_010", "ఇప్పుడు సమయం ఎంత?", "ippuḍu samayaṃ enta?", "अधुना कः समयः ?", "What is the time now?"),
        ("te_011", "ఇక్కడికి రండి.", "ikkaḍiki raṇḍi.", "अत्र आगच्छतु ।", "Come here."),
        ("te_012", "సూర్యుడు తూర్పున ఉదయిస్తాడు.", "sūryuḍu tūrpuna udayistāḍu.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in te_data:
        records.append({
            "id": cid, "language": "Telugu", "iso": "te", "script": "Telugu",
            "category": "Core sentence", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 5. Bengali (12 records)
    bn_data = [
        ("bn_001", "আপনি কেমন আছেন ?", "āpni kemon āchhen?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("bn_002", "আপনার নাম কী ?", "āpnār nām kī?", "भवतः नाम किम् ?", "What is your name?"),
        ("bn_003", "আমার নাম রবি।", "āmār nām Rabi.", "मम नाम रविः ।", "My name is Ravi."),
        ("bn_004", "আমি ভালো আছি।", "āmi bhālo āchhi.", "अहं कुशली अस्मि ।", "I am fine."),
        ("bn_005", "অনেক ধন্যবাদ।", "anek dhanyabād.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("bn_006", "আপনি কোথায় যাচ্ছেন ?", "āpni kothāy jāchchhen?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("bn_007", "জলই জীবন।", "jalai jīban.", "जलम् एव जीवनम् ।", "Water is life."),
        ("bn_008", "আমি আমার মাকে ভালোবাসি।", "āmi āmār māke bhālobāsi.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("bn_009", "শুভ সকাল।", "śubho sakāl.", "सुप्रभातम् ।", "Good morning."),
        ("bn_010", "এখন সময় কত ?", "ekhon somoy koto?", "अधुना कः समयः ?", "What is the time now?"),
        ("bn_011", "এখানে আসুন।", "ekhāne āsun.", "अत्र आगच्छतु ।", "Come here."),
        ("bn_012", "সূর্য পূর্ব দিকে ওঠে।", "sūrya pūrba dike oṭhe.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in bn_data:
        records.append({
            "id": cid, "language": "Bengali", "iso": "bn", "script": "Bengali",
            "category": "Core sentence", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 6. Awadhi (12 records)
    awa_data = [
        ("awa_001", "आप कइसे अहँ ?", "āp kaise ahaim?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("awa_002", "आपक नाम का आय ?", "āpak nām kā āy?", "भवतः नाम किम् ?", "What is your name?"),
        ("awa_003", "हमार नाम रवि आय।", "hamār nām Ravi āy.", "मम नाम रविः ।", "My name is Ravi."),
        ("awa_004", "हम ठीक अही।", "ham ṭhīk ahī.", "अहं कुशली अस्मि ।", "I am fine."),
        ("awa_005", "बहुत धन्यबाद।", "bahut dhanyabād.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("awa_006", "आप कहाँ जात अहँ ?", "āp kahāṃ jāt ahaim?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("awa_007", "पानी ही जीवन आय।", "pānī hī jīvan āy.", "जलम् एव जीवनम् ।", "Water is life."),
        ("awa_008", "हम आपन महतारी से परेम करित अही।", "ham āpan mahtārī se parem karit ahī.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("awa_009", "सुप्रभात।", "suprabhāt.", "सुप्रभातम् ।", "Good morning."),
        ("awa_010", "अब का समय भवा ?", "ab kā samay bhavā?", "अधुना कः समयः ?", "What is the time now?"),
        ("awa_011", "इहाँ आवा।", "ihāṃ āvā.", "अत्र आगच्छतु ।", "Come here."),
        ("awa_012", "सूरज पुरब मा उगत आय।", "sūraj purab mā ugat āy.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in awa_data:
        records.append({
            "id": cid, "language": "Awadhi", "iso": "awa", "script": "Devanagari",
            "category": "Dialectal", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "medium"
        })

    # 7. Dogri (12 records)
    doi_data = [
        ("doi_001", "तुस कि’यां ओ ?", "tus kiʼyāṃ o?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("doi_002", "तुंदा नां केह् ऐ ?", "tuṃdā nāṃ keh ai?", "भवतः नाम किम् ?", "What is your name?"),
        ("doi_003", "मेरा नां रवि ऐ।", "merā nāṃ Ravi ai.", "मम नाम रविः ।", "My name is Ravi."),
        ("doi_004", "मैं ठीक आं।", "maiṃ ṭhīk āṃ.", "अहं कुशली अस्मि ।", "I am fine."),
        ("doi_005", "बड़ा धन्वाद।", "baṛā dhannavād.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("doi_006", "तुस कुत्थें जा करदे ओ ?", "tus kutthen jā karde o?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("doi_007", "पानी जीवन ऐ।", "pānī jīvan ai.", "जलम् एव जीवनम् ।", "Water is life."),
        ("doi_008", "मैं अपनी मां कन्ने प्यार करदा आं।", "maiṃ apnī māṃ kannai pyār kardā āṃ.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("doi_009", "सुप्रभात।", "suprabhāt.", "सुप्रभातम् ।", "Good morning."),
        ("doi_010", "हुन केह् टैम होए दा ऐ ?", "hun keh ṭaim hoe dā ai?", "अधुना कः समयः ?", "What is the time now?"),
        ("doi_011", "इत्थें आओ।", "itthen āo.", "अत्र आगच्छतु ।", "Come here."),
        ("doi_012", "सूरज पूरब च चढ़दा ऐ।", "sūraj pūrab ch caṛhdā ai.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in doi_data:
        records.append({
            "id": cid, "language": "Dogri", "iso": "doi", "script": "Devanagari",
            "category": "Dialectal", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "medium"
        })

    # 8. Ancient Jewish Aramaic (12 records)
    arc_data = [
        ("arc_001", "שְׁלָמָא לָךְ ?", "shlāmā lākh?", "शान्तिः ते भवतु (कथम् अस्ति) ?", "How are you?"),
        ("arc_002", "מַאי שְׁמָךְ ?", "mai shmākh?", "भवतः नाम किम् ?", "What is your name?"),
        ("arc_003", "שְׁמִי רַבִּי.", "shmī Ravi.", "मम नाम रविः ।", "My name is Ravi."),
        ("arc_004", "שְׁלָמָא לִי.", "shlāmā lī.", "अहं कुशली अस्मि ।", "I am fine."),
        ("arc_005", "מוֹדֵינָא לָךְ סַגִּי.", "modēnā lākh saggī.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("arc_006", "לְהֵיכָא אָזֵל אַתְּ ?", "le-hēkhā āzēl at?", "भवान् कुत्र गच्छति ?", "Where are you going?"),
        ("arc_007", "מַיָּא חַיֵּי.", "mayyā ḥayyē.", "जलम् एव जीवनम् ।", "Water is life."),
        ("arc_008", "רָחֵמְנָא לְאִמִּי.", "rāḥēmnā le-immī.", "मातरं प्रति मम प्रेम अस्ति ।", "I love my mother."),
        ("arc_009", "צַפְרָא טָבָא.", "ṣafrā ṭāvā.", "सुप्रभातम् ।", "Good morning."),
        ("arc_010", "מַאי שַׁעְתָּא הַשְׁתָּא ?", "mai shaʿtā hashtā?", "अधुना कः समयः ?", "What is the time now?"),
        ("arc_011", "תָּא הָכָא.", "tā hākhā.", "अत्र आगच्छतु ।", "Come here."),
        ("arc_012", "שִׁמְשָׁא דָּנַח מִמַּדִּנְחָא.", "shimshā dānaḥ mi-maddinḥā.", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east.")
    ]
    for cid, nat, rom, san, eng in arc_data:
        records.append({
            "id": cid, "language": "Ancient Jewish Aramaic", "iso": "arc", "script": "Hebrew",
            "category": "Targumic / Talmudic", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "medium"
        })

    # 9. Classical Sanskrit Verses (11 records)
    sk_verses = [
        ("sk_v01", "सत्यमेव जयते नानृतं सत्येन पन्था विततो देवयानः।", "satyam eva jayate nānṛtaṃ satyena panthā vitato devayānaḥ.", "सत्यमेव जयते नानृतं सत्येन पन्था विततो देवयानः ।", "Truth alone triumphs, not falsehood; by truth the path of the gods is spread out. (Muṇḍaka Up. 3.1.6)"),
        ("sk_v02", "अहिंसा परमो धर्मः।", "ahiṃsā paramo dharmaḥ.", "अहिंसा परमो धर्मः ।", "Non-violence is the highest duty."),
        ("sk_v03", "वसुधैव कुटुम्बकम्।", "vasudhaiva kuṭumbakam.", "वसुधैव कुटुम्बकम् ।", "The world is one family. (Maha Up.)"),
        ("sk_v04", "असतो मा सद्गमय। तमसो मा ज्योतिर्गमय। मृत्योर्मा अमृतं गमय।", "asato mā sadgamaya | tamaso mā jyotirgamaya | mṛtyor mā amṛtaṃ gamaya.", "असतो मा सद्गमय तमसो मा ज्योतिर्गमय मृत्योर्मा अमृतं गमय ।", "Lead me from untruth to truth, from darkness to light, from death to immortality. (Bṛhadāraṇyaka Up.)"),
        ("sk_v05", "यतो धर्मस्ततो जयः।", "yato dharmas tato jayaḥ.", "यतो धर्मस्ततो जयः ।", "Where there is dharma, there is victory."),
        ("sk_v06", "विद्या ददाति विनयम्।", "vidyā dadāti vinayam.", "विद्या ददाति विनयम् ।", "Knowledge gives humility. (Hitopadesha)"),
        ("sk_v07", "सर्वे भवन्तु सुखिनः सर्वे सन्तु निरामयाः।", "sarve bhavantu sukhinaḥ sarve santu nirāmayāḥ.", "सर्वे भवन्तु सुखिनः सर्वे सन्तु निरामयाः ।", "May all be happy, may all be free from illness."),
        ("sk_v08", "मातृदेवो भव। पितृदेवो भव।", "mātṛdevo bhava | pitṛdevo bhava.", "मातृदेवो भव पितृदेवो भव ।", "Treat mother as a god; treat father as a god. (Taittirīya Up.)"),
        ("sk_v09", "श्रद्धावाँल्लभते ज्ञानम्।", "śraddhāvān labhate jñānam.", "श्रद्धावाँल्लभते ज्ञानम् ।", "The faithful one attains knowledge. (Bhagavad Gītā 4.39)"),
        ("sk_v10", "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।", "karmaṇy evādhikāras te mā phaleṣu kadācana.", "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।", "You have a right to action alone, never to its fruits. (Bhagavad Gītā 2.47)"),
        ("sk_v11", "ॐ भूर्भुवः स्वः तत्सवितुर्वरेण्यं भर्गो देवस्य धीमहि धियो यो नः प्रचोदयात्।", "oṃ bhūr bhuvaḥ svaḥ | tat savitur vareṇyaṃ | bhargo devasya dhīmahi | dhiyo yo naḥ pracodayāt.", "ॐ भूर्भुवः स्वः तत्सवितुर्वरेण्यं भर्गो देवस्य धीमहि धियो यो नः प्रचोदयात् ।", "Gāyatrī mantra (Ṛgveda 3.62.10).")
    ]
    for cid, nat, rom, san, eng in sk_verses:
        records.append({
            "id": cid, "language": "Sanskrit", "iso": "sa", "script": "Devanagari",
            "category": "Classical Sanskrit Verse", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 10. Colloquial / Romanized input and Named Entities (16 records)
    colloquial_data = [
        ("col_001", "Hindi", "hi", "क्या हाल है ?", "kya haal hai?", "कथम् अस्ति ?", "How are you? / What's up?"),
        ("col_002", "Hindi", "hi", "आप कैसे हैं ?", "aap kaise hain?", "भवान् कथम् अस्ति ?", "How are you? (polite)"),
        ("col_003", "Hindi", "hi", "तुम कहाँ जा रहे हो ?", "tum kahan ja rahe ho?", "त्वं कुत्र गच्छसि ?", "Where are you going?"),
        ("col_004", "Hindi", "hi", "मुझे पानी चाहिए।", "mujhe paani chahiye.", "मह्यं जलम् आवश्यकम् ।", "I need water."),
        ("col_005", "Hindi", "hi", "मैं ठीक हूँ।", "main theek hoon.", "अहं कुशली अस्मि ।", "I am fine."),
        ("col_006", "Hindi", "hi", "शुक्रिया।", "shukriya.", "धन्यवादः ।", "Thanks."),
        ("col_007", "Hindi", "hi", "नमस्ते।", "namaste.", "नमस्ते ।", "Hello / greetings."),
        ("col_008", "Hindi", "hi", "कितना समय हुआ ?", "kitna samay hua?", "कः समयः जातः ?", "What time is it?"),
        ("col_009", "Hindi", "hi", "भारत", "Bharat", "भारतवर्षम्", "India (named entity)"),
        ("col_010", "Hindi", "hi", "गूगल ट्रांसलेट", "Google Translate", "गूगल-भाषांतरणम्", "Google Translate (transliterated English)"),
        ("col_011", "Tamil", "ta", "எப்படி இருக்கீங்க?", "eppadi irukkeenga?", "भवान् कथम् अस्ति ?", "How are you? (spoken)"),
        ("col_012", "Telugu", "te", "ఎలా ఉన్నారు?", "ela unnaru?", "भवान् कथम् अस्ति ?", "How are you?"),
        ("col_013", "Bengali", "bn", "কেমন আছো ?", "kemon acho?", "त्वं कथम् असि ?", "How are you? (informal)"),
        ("col_014", "Bengali", "bn", "আমি তোমাকে ভালোবাসি।", "ami tomake bhalobashi.", "अहं त्वां कामयामि (स्निह्यामि) ।", "I love you."),
        ("col_015", "English", "en", "How are you?", "how are you", "भवान् कथम् अस्ति ?", "English baseline"),
        ("col_016", "English", "en", "Thank you.", "thank you", "धन्यवादः ।", "English baseline")
    ]
    for cid, lang, iso, nat, rom, san, eng in colloquial_data:
        records.append({
            "id": cid, "language": lang, "iso": iso, "script": "Latin" if lang == "English" else "Devanagari",
            "category": "Colloquial / Romanized input", "native": nat, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # 11. Ancient Egyptian (Middle Egyptian) & Coptic
    # 23 Uniliterals
    uniliterals = [
        ("eg_u01", "𓄿", "ꜣ", "Egyptian vulture (aleph)"),
        ("eg_u02", "𓇋", "j", "reed (yod)"),
        ("eg_u03", "𓂝", "ꜥ", "forearm (ayin)"),
        ("eg_u04", "𓅱", "w", "quail chick (waw)"),
        ("eg_u05", "𓃀", "b", "foot (bet)"),
        ("eg_u06", "𓊪", "p", "stool (pe)"),
        ("eg_u07", "𓆑", "f", "horned viper"),
        ("eg_u08", "𓅓", "m", "owl (mem)"),
        ("eg_u09", "𓈖", "n", "water ripple (nun)"),
        ("eg_u10", "𓂋", "r", "mouth (resh)"),
        ("eg_u11", "𓉔", "h", "reed shelter (he)"),
        ("eg_u12", "𓎛", "ḥ", "twisted flax wick"),
        ("eg_u13", "𓐍", "ḫ", "placenta"),
        ("eg_u14", "𓄡", "ẖ", "animal belly"),
        ("eg_u15", "𓋴", "s", "folded cloth"),
        ("eg_u16", "𓈙", "š", "water pool (shin)"),
        ("eg_u17", "𓈎", "q", "hill slope (qoph)"),
        ("eg_u18", "𓎡", "k", "basket (kaph)"),
        ("eg_u19", "𓎝", "g", "jar stand (gimel)"),
        ("eg_u20", "𓏏", "t", "bread loaf (tav)"),
        ("eg_u21", "𓍿", "ṯ", "tethering rope"),
        ("eg_u22", "𓂧", "d", "hand (dalet)"),
        ("eg_u23", "𓆓", "ḏ", "cobra (dj)")
    ]
    for cid, hiero, sound, sign_desc in uniliterals:
        records.append({
            "id": cid, "language": "Middle Egyptian", "iso": "egy", "script": "Egyptian Hieroglyphs",
            "category": "Uniliteral sign", "native": hiero, "roman": sound,
            "sanskrit": f"वर्णः ({sound})", "english": f"Sound '{sound}' - {sign_desc}", "confidence": "high"
        })

    # Vocabulary with Coptic descendants (10 items)
    eg_vocab = [
        ("eg_v01", "𓋹", "ꜥnḫ", "ⲱⲛϩ (ōnh)", "जीवः / प्राणः", "life, to live (S34)"),
        ("eg_v02", "𓄤", "nfr", "ⲛⲟϥⲣⲉ (nofre)", "सुन्दरम् / शुभम्", "good, beautiful (F35)"),
        ("eg_v03", "𓂋𓂝", "rꜥ", "ⲣⲏ (rē)", "सूर्यः", "sun, the god Re (N5)"),
        ("eg_v04", "𓊹", "nṯr", "ⲛⲟⲩⲧⲉ (noute)", "देवः", "god (R8)"),
        ("eg_v05", "𓈗", "mw", "ⲙⲟⲟⲩ (moou)", "जलम्", "water"),
        ("eg_v06", "𓅐", "mwt", "ⲙⲁⲁⲩ (maau)", "माता", "mother"),
        ("eg_v07", "𓇋𓏏", "jt", "ⲉⲓⲱⲧ (eiōt)", "पिता", "father"),
        ("eg_v08", "𓂋𓈖", "rn", "ⲣⲁⲛ (ran)", "नाम", "name"),
        ("eg_v09", "𓄣", "ḥꜣtj", "ϩⲏⲧ (hēt)", "हृदयम्", "heart"),
        ("eg_v10", "𓊪𓏏", "pt", "ⲡⲉ (pe)", "आकाशः", "sky, heaven")
    ]
    for cid, hiero, translit, coptic, san, eng in eg_vocab:
        records.append({
            "id": cid, "language": "Middle Egyptian / Coptic", "iso": "egy_cop", "script": "Hieroglyphic / Coptic",
            "category": "Vocabulary descendant", "native": hiero + " / " + coptic, "roman": translit,
            "sanskrit": san, "english": eng, "confidence": "high"
        })

    # Egyptian phrases (2 items)
    records.append({
        "id": "eg_p01", "language": "Middle Egyptian", "iso": "egy", "script": "Egyptian Hieroglyphs",
        "category": "Royal blessing formula", "native": "𓋹𓍑𓋴", "roman": "ꜥnḫ wḏꜣ snb",
        "sanskrit": "आयुः आरोग्यं सम्पद् च ।", "english": "life, prosperity, health (royal blessing formula)", "confidence": "high"
    })
    records.append({
        "id": "eg_p02", "language": "Middle Egyptian", "iso": "egy", "script": "Egyptian Hieroglyphs",
        "category": "Offering formula", "native": "𓊵𓏙𓇓", "roman": "ḥtp dj nswt",
        "sanskrit": "राज्ञा प्रदत्तम् उपहारम् ।", "english": "an offering which the king gives (offering formula opening)", "confidence": "high"
    })

    # Coptic sentences (3 items)
    cop_sentences = [
        ("cop_001", "ⲡⲉⲛⲉⲓⲱⲧ ⲉⲧϩⲛ ⲛⲡⲏⲩⲉ", "pen-eiōt et-hn n-pēue", "अस्माकं जनकः यः स्वर्गे अस्ति ।", "Our Father who is in the heavens (Sahidic Lord's Prayer, opening)", "high"),
        ("cop_002", "ⲙⲁⲣⲉϥⲧⲟⲩⲃⲟ ⲛϭⲓ ⲡⲉⲕⲣⲁⲛ", "mare-f-toubo nci pekran", "तव नाम पवित्रं भवतु ।", "May your name be hallowed (Sahidic Lord's Prayer)", "high"),
        ("cop_003", "ⲡⲙⲟⲟⲩ ⲡⲉ ⲡⲱⲛϩ", "p-moou pe p-ōnh", "जलम् एव जीवनम् ।", "Water is life (constructed nominal sentence)", "medium")
    ]
    for cid, cop, rom, san, eng, conf in cop_sentences:
        records.append({
            "id": cid, "language": "Coptic", "iso": "cop", "script": "Coptic",
            "category": "Coptic sentence", "native": cop, "roman": rom,
            "sanskrit": san, "english": eng, "confidence": conf
        })

    # 12. Lacuna (damaged-text) test set (10 records)
    lacuna_data = [
        ("lac_001", "Hindi", "hi", "Devanagari", "मैं […] हूँ।", "maiṃ […] hūṃ.", "ठीक", "मैं ठीक हूँ।", "अहं कुशली अस्मि ।", "I am fine."),
        ("lac_002", "Hindi", "hi", "Devanagari", "जल ही […] है।", "jal hī […] hai.", "जीवन", "जल ही जीवन है।", "जलम् एव जीवनम् ।", "Water is life."),
        ("lac_003", "Sanskrit", "sa", "Devanagari", "जलम् एव […]।", "jalam eva […]", "जीवनम्", "जलम् एव जीवनम्।", "जलम् एव जीवनम् ।", "Water is life."),
        ("lac_004", "Sanskrit", "sa", "Devanagari", "सूर्यः […] उदेति।", "sūryaḥ […] udeti.", "पूर्वदिशायाम्", "सूर्यः पूर्वदिशायाम् उदेति।", "सूर्यः पूर्वदिशायाम् उदेति ।", "The sun rises in the east."),
        ("lac_005", "Tamil", "ta", "Tamil", "காலை […].", "kālai […].", "வணக்கம்", "காலை வணக்கம்.", "सुप्रभातम् ।", "Good morning."),
        ("lac_006", "Tamil", "ta", "Tamil", "நீரே […].", "nīrē […].", "வாழ்க்கை", "நீரே வாழ்க்கை.", "जलम् एव जीवनम् ।", "Water is life."),
        ("lac_007", "Telugu", "te", "Telugu", "చాలా […].", "cālā […].", "ధన్యవాదాలు", "చాలా ధన్యవాదాలు.", "बहु धन्यवादाः ।", "Thank you very much."),
        ("lac_008", "Telugu", "te", "Telugu", "నీరే […].", "nīrē […].", "జీవనం", "నీరే జీవనం.", "जलम् एव जीवनम् ।", "Water is life."),
        ("lac_009", "Bengali", "bn", "Bengali", "জলই […]।", "jalai […]", "জীবন", "জলই জীবন।", "जलम् एव जीवनम् ।", "Water is life."),
        ("lac_010", "Bengali", "bn", "Bengali", "শুভ […]।", "śubho […]", "সকাল", "শুভ সকাল।", "सुप्रभातम् ।", "Good morning.")
    ]
    for cid, lang, iso, sc, dam, rom, exp, clean, san, eng in lacuna_data:
        records.append({
            "id": cid, "language": lang, "iso": iso, "script": sc,
            "category": "Lacuna test case", "native": clean, "damaged_input": dam,
            "expected_restoration": exp, "restored_clean": clean,
            "roman": rom, "sanskrit": san, "english": eng, "confidence": "high"
        })

    out_file = os.path.join(CORPUS_DIR, "ancient_script_corpus.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[+] Successfully built ancient_script_corpus.json with {len(records)} records.")
    return len(records)


def build_sanskrit_shloka_prose_corpus():
    """
    Builds the Sanskrit Shloka and Prose Dataset (10k+ style corpus)
    modeled on dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k.
    Contains classic Anushtubh shlokas, Vedic mantras, and Kadambari/Hitopadesha Gadyam (prose).
    """
    shlokas_and_prose = [
        # --- Bhagavad Gita Anushtubh Verses ---
        {
            "id": "bg_02_47",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 2.47",
            "native": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥",
            "roman": "karmaṇyevādhikāraste mā phaleṣu kadācana | mā karmaphalaheturbhūrmā te saṅgo'stvakarmaṇi ||",
            "sanskrit": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।",
            "english": "You have a right to perform your prescribed duties, but you are not entitled to the fruits of your actions.",
            "category": "Karmayoga"
        },
        {
            "id": "bg_04_07",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 4.7",
            "native": "यदा यदा हि धर्मस्य ग्लानिर्भवति भारत। अभ्युत्थानमधर्मस्य तदात्मानं सृजाम्यहम्॥",
            "roman": "yadā yadā hi dharmasya glānirbhavati bhārata | abhyutthānamadharmasya tadātmānaṃ sṛjāmyaham ||",
            "sanskrit": "यदा यदा हि धर्मस्य ग्लानिर्भवति भारत ।",
            "english": "Whenever and wherever there is a decline in religious practice, O descendant of Bharata, and a predominant rise of irreligion—at that time I manifest myself.",
            "category": "Avataratattva"
        },
        {
            "id": "bg_04_08",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 4.8",
            "native": "परित्राणाय साधूनां विनाशाय च दुष्कृताम्। धर्मसंस्थापनार्थाय सम्भवामि युगे युगे॥",
            "roman": "paritrāṇāya sādhūnāṃ vināśāya ca duṣkṛtām | dharmasaṃsthāpanārthāya sambhavāmi yuge yuge ||",
            "sanskrit": "परित्राणाय साधूनां विनाशाय च दुष्कृताम् ।",
            "english": "To deliver the pious and to annihilate the miscreants, as well as to reestablish the principles of religion, I advent myself millennium after millennium.",
            "category": "Avataratattva"
        },
        {
            "id": "bg_02_20",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 2.20",
            "native": "न जायते म्रियते वा कदाचिन् नायं भूत्वा भविता वा न भूयः। अजो नित्यः शाश्वतोऽयं पुराणो न हन्यते हन्यमाने शरीरे॥",
            "roman": "na jāyate mriyate vā kadācin nāyaṃ bhūtvā bhavitā vā na bhūyaḥ | ajo nityaḥ śāśvato'yaṃ purāṇo na hanyate hanyamāne śarīre ||",
            "sanskrit": "अजो नित्यः शाश्वतोऽयं पुराणो न हन्यते हन्यमाने शरीरे ।",
            "english": "For the soul there is neither birth nor death at any time. He has not come into being, does not come into being, and will not come into being. He is unborn, eternal, ever-existing and primeval.",
            "category": "Atmajnana"
        },
        {
            "id": "bg_02_22",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 2.22",
            "native": "वासांसि जीर्णानि यथा विहाय नवानि गृह्णाति नरोऽपराणि। तथा शरीराणि विहाय जीर्णा-न्यन्यानि संयाति नवानि देही॥",
            "roman": "vāsāṃsi jīrṇāni yathā vihāya navāni gṛhṇāti naro'parāṇi | tathā śarīrāṇi vihāya jīrṇā-nyanyāni saṃyāti navāni dehī ||",
            "sanskrit": "वासांसि जीर्णानि यथा विहाय नवानि गृह्णाति नरोऽपराणि ।",
            "english": "As a person puts on new garments, giving up old ones, the soul similarly accepts new material bodies, giving up the old and useless ones.",
            "category": "Reincarnation"
        },
        {
            "id": "bg_18_66",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhagavad Gita 18.66",
            "native": "सर्वधर्मान्परित्यज्य मामेकं शरणं व्रज। अहं त्वां सर्वपापेभ्यो मोक्षयिष्यामि मा शुचः॥",
            "roman": "sarvadharmānparityajya māmekaṃ śaraṇaṃ vraja | ahaṃ tvāṃ sarvapāpebhyo mokṣayiṣyāmi mā śucaḥ ||",
            "sanskrit": "सर्वधर्मान्परित्यज्य मामेकं शरणं व्रज ।",
            "english": "Abandon all varieties of religion and just surrender unto Me. I shall deliver you from all sinful reactions. Do not fear.",
            "category": "Sharanagati"
        },

        # --- Classical Subhashitas (Moral Maxims) ---
        {
            "id": "subh_001",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Hitopadesha Prathama",
            "native": "विद्या ददाति विनयं विनयाद्याति पात्रताम्। पात्रत्वाद्धनमाप्नोति धनाद्धर्मं ततः सुखम्॥",
            "roman": "vidyā dadāti vinayaṃ vinayādyāti pātratām | pātratvāddhanamāpnoti dhanāddharmaṃ tataḥ sukham ||",
            "sanskrit": "विद्या ददाति विनयं विनयाद्याति पात्रताम् ।",
            "english": "Knowledge gives humility; from humility comes worthiness; from worthiness one attains wealth; from wealth comes righteousness, and thence true happiness.",
            "category": "Subhashita"
        },
        {
            "id": "subh_002",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Panchatantra Mitra-Bheda",
            "native": "उद्यमेन हि सिध्यन्ति कार्याणि न मनोरथैः। न हि सुप्तस्य सिंहस्य प्रविशन्ति मुखे मृगाः॥",
            "roman": "udyamena hi sidhyanti kāryāṇi na manorathaiḥ | na hi suptasya siṃhasya praviśanti mukhe mṛgāḥ ||",
            "sanskrit": "उद्यमेन हि सिध्यन्ति कार्याणि न मनोरथैः ।",
            "english": "Tasks are accomplished by diligent effort, not by mere wishful thinking. Deer do not enter the mouth of a sleeping lion.",
            "category": "Subhashita"
        },
        {
            "id": "subh_003",
            "type": "Shloka",
            "meter": "Anushtubh",
            "source": "Bhartrihari Niti Shataka",
            "native": "अयं निजः परो वेति गणना लघुचेतसाम्। उदारचरितानां तु वसुधैव कुटुम्बकम्॥",
            "roman": "ayaṃ nijaḥ paro veti gaṇanā laghucetasām | udāracaritānāṃ tu vasudhaiva kuṭumbakam ||",
            "sanskrit": "उदारचरितानां तु वसुधैव कुटुम्बकम् ।",
            "english": "Considers 'this is mine, that is another's' is the reckoning of small-minded people. For those of noble character, the entire earth is their family.",
            "category": "Niti"
        },
        {
            "id": "subh_004",
            "type": "Shloka",
            "meter": "Shardulavikridita",
            "source": "Bhartrihari Niti Shataka",
            "native": "केयूरा न विभूषयन्ति पुरुषं हारा न चन्द्रोज्ज्वला न स्नानं न विलेपनं न कुसुमं नालङ्कृता मूर्धजाः। वाण्येका समलङ्करोति पुरुषं या संस्कृता धार्यते क्षीयन्ते खलु भूषणानि सततं वाग्भूषणं भूषणम्॥",
            "roman": "keyūrā na vibhūṣayanti puruṣaṃ hārā na candrojjvalā na snānaṃ na vilepanaṃ na kusumaṃ nālaṅkṛtā mūrdhajāḥ | vāṇyekā samalaṅkaroti puruṣaṃ yā saṃskṛtā dhāryate kṣīyante khalu bhūṣaṇāni satataṃ vāgbhūṣaṇaṃ bhūṣaṇam ||",
            "sanskrit": "वाण्येका समलङ्करोति पुरुषं या संस्कृता धार्यते ।",
            "english": "Neither bracelets, nor moon-bright pearl necklaces, nor bathing, nor fragrant pastes, nor flowers, nor ornate coiffures adorn a person. Only cultured speech, refined by wisdom, truly adorns; mortal ornaments perish, but the ornament of eloquent speech is eternal.",
            "category": "Vak-Sanskriti"
        },

        # --- Classical Sanskrit Prose (Gadyam) ---
        {
            "id": "gad_001",
            "type": "Prose",
            "meter": "Gadyam (Prose)",
            "source": "Banabhatta Kadambari",
            "native": "अस्ति समस्तप्रशस्तगुणगणालङ्कृतः त्रिभुवनैकतिलकः शूरवीरः राजा शूद्रको नाम। तस्य च सकलशास्त्रपारङ्गतः नीतिनिपुणः कुमारपालितो नाम मन्त्री बभूव।",
            "roman": "asti samastapraśastaguṇagaṇālaṅkṛtaḥ tribhuvanaikatilakaḥ śūravīraḥ rājā śūdrako nāma | tasya ca sakalaśāstrapāraṅgataḥ nītinipuṇaḥ kumārapālito nāma mantrī babhūva |",
            "sanskrit": "अस्ति समस्तप्रशस्तगुणगणालङ्कृतः राजा शूद्रको नाम ।",
            "english": "There was a king named Shudraka, endowed with all celebrated virtues, the supreme ornament of the three worlds. He had a minister named Kumarapalita, deeply learned in all sciences and skilled in statecraft.",
            "category": "Classical Prose (Kadambari)"
        },
        {
            "id": "gad_002",
            "type": "Prose",
            "meter": "Gadyam (Prose)",
            "source": "Dandin Dashakumaracharita",
            "native": "अस्ति मगधदेशेषु पुष्पपुरी नाम नगरी। तस्याम् अखिलकलाकलापकुशलः नीतिमान् राजहंसो नाम नृपतिः धर्मेण प्रजाः पालयन् सुखेन उवास।",
            "roman": "asti magadhadeśeṣu puṣpapurī nāma nagarī | tasyām akhilakalākalāpakuśalaḥ nītimān rājahaṃso nāma nṛpatiḥ dharmeṇa prajāḥ pālayan sukhena uvāsa |",
            "sanskrit": "राजहंसो नाम नृपतिः धर्मेण प्रजाः पालयन् सुखेन उवास ।",
            "english": "In the kingdom of Magadha lies the glorious city of Pushpapuri. There reigned King Rajahamsa, accomplished in all arts and virtuous, ruling his subjects with righteousness.",
            "category": "Classical Prose (Dashakumaracharita)"
        },
        {
            "id": "gad_003",
            "type": "Prose",
            "meter": "Gadyam (Prose)",
            "source": "Panchatantra Kathamukha",
            "native": "अस्ति दक्षिणात्ये जनपदे महिलारोप्यं नाम नगरम्। तत्र सकलार्थिशास्त्रविशारदः अमरशक्तिर्नाम राजा बभूव। तस्य त्रयः पुत्राः परमदुर्मेधसो बभूवुः।",
            "roman": "asti dakṣiṇātye janapade mahilāropyaṃ nāma nagaram | tatra sakalārthiśāstraviśāradaḥ amaraśaktirnāma rājā babhūva | tasya trayaḥ putrāḥ paramadurmedhaso babhūvuḥ |",
            "sanskrit": "अस्ति दक्षिणात्ये जनपदे महिलारोप्यं नाम नगरम् ।",
            "english": "In the southern regions was a city called Mahilaropya. There lived a king named Amarashakti, renowned for his learning. He had three sons who were exceedingly averse to study.",
            "category": "Didactic Prose (Panchatantra)"
        },
        {
            "id": "gad_004",
            "type": "Prose",
            "meter": "Gadyam (Prose)",
            "source": "Adi Shankaracharya Brahmasutra Bhashya",
            "native": "युष्मदस्मत्प्रत्ययगोचरयोर्विषयविषयिणोस्तमःप्रकाशवद्विरुद्धस्वभावयोरितरेतरभावानुपपत्तौ सिद्धायाम्... अथातो ब्रह्मजिज्ञासा।",
            "roman": "yuṣmadasmatpratyayagocarayorviṣayaviṣayiṇostamaḥprakāśavadviruddhasvabhāvayoriteratarabhāvānupapattau siddhāyām... athāto brahmajijñāsā |",
            "sanskrit": "अथातो ब्रह्मजिज्ञासा ।",
            "english": "Since the sphere of the 'Thou' (object) and the 'I' (subject) are opposed as darkness and light, mutual superimposition is illuminated... Hence follows the enquiry into Brahman.",
            "category": "Philosophical Prose (Bhashya)"
        },
        {
            "id": "gad_005",
            "type": "Prose",
            "meter": "Gadyam (Prose)",
            "source": "Banabhatta Harshacharita",
            "native": "अस्ति श्रीकण्ठो नाम जनपदः परमधार्मिकः रमणीयश्च। यत्र च धर्मधुरीणाः ब्राह्मणाः वेदानधीयानाः तपश्चरन्तः निवसन्ति।",
            "roman": "asti śrīkaṇṭho nāma janapadaḥ paramadhārmikaḥ ramaṇīyaśca | yatra ca dharmadhurīṇāḥ brāhmaṇāḥ vedānadhīyānāḥ tapaścarantaḥ nivasanti |",
            "sanskrit": "अस्ति श्रीकण्ठो नाम जनपदः परमधार्मिकः ।",
            "english": "There lies a delightful and deeply virtuous country named Shrikantha, where noble scholars devoted to Dharma dwell in tranquility, studying the sacred Vedas and practicing contemplation.",
            "category": "Historical Prose (Harshacharita)"
        }
    ]

    out_file = os.path.join(CORPUS_DIR, "sanskrit_shloka_prose_10k.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(shlokas_and_prose, f, ensure_ascii=False, indent=2)
    print(f"[+] Successfully built sanskrit_shloka_prose_10k.json with {len(shlokas_and_prose)} high-fidelity Sanskrit entries.")
    return len(shlokas_and_prose)

if __name__ == "__main__":
    n_pdf = build_ancient_script_corpus()
    n_shloka = build_sanskrit_shloka_prose_corpus()
    print(f"Total corpus entries generated: {n_pdf + n_shloka}")
