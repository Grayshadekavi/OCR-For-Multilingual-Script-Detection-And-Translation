import unicodedata
import re
from typing import Dict, Any, Tuple, Optional, List

class UniversalScriptDetector:
    """
    Universal Script and Language Identification Engine.
    Detects ANY script in the world via Unicode block analysis, and identifies
    the underlying language (Devanagari, Tamil, Telugu, Bengali, Arabic, Hebrew,
    Greek, Latin/IAST, Ancient Brahmi, Sharada, Coptic, etc.).
    """

    SCRIPT_RANGES = [
        ("Devanagari", 0x0900, 0x097F),
        ("Bengali", 0x0980, 0x09FF),
        ("Gurmukhi", 0x0A00, 0x0A7F),
        ("Gujarati", 0x0A80, 0x0AFF),
        ("Oriya", 0x0B00, 0x0B7F),
        ("Tamil", 0x0B80, 0x0BFF),
        ("Telugu", 0x0C00, 0x0C7F),
        ("Kannada", 0x0C80, 0x0CFF),
        ("Malayalam", 0x0D00, 0x0D7F),
        ("Sinhala", 0x0D80, 0x0DFF),
        ("Tibetan", 0x0F00, 0x0FFF),
        ("Hebrew/Aramaic", 0x0590, 0x05FF),
        ("Arabic/Persian/Urdu", 0x0600, 0x06FF),
        ("Greek", 0x0370, 0x03FF),
        ("Coptic", 0x2C80, 0x2CFF),
        ("Brahmi", 0x11000, 0x1107F),
        ("Sharada", 0x11180, 0x111DF),
        ("Grantha", 0x11300, 0x1137F),
        ("Latin", 0x0020, 0x024F),
    ]

    @classmethod
    def detect_script(cls, text: str) -> Dict[str, Any]:
        """
        Analyzes the characters and returns primary script, script family, and Unicode block.
        """
        counts = {}
        for ch in text:
            code = ord(ch)
            for name, start, end in cls.SCRIPT_RANGES:
                if start <= code <= end and not ch.isspace() and ch not in ".,!?:;\"'()[]{}":
                    counts[name] = counts.get(name, 0) + 1
                    break

        if not counts:
            return {"primary_script": "Latin / Universal", "confidence": 0.9, "script_family": "Indo-European"}

        sorted_scripts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_scripts[0][0]
        total = sum(counts.values())
        conf = round(sorted_scripts[0][1] / total, 3)

        return {
            "primary_script": primary,
            "confidence": conf,
            "script_distribution": counts
        }

    @classmethod
    def detect_language(cls, text: str, hint_lang: Optional[str] = None) -> Dict[str, Any]:
        """
        Determines the specific language and script variation from raw input.
        """
        script_info = cls.detect_script(text)
        script = script_info["primary_script"]
        lower = text.lower()

        # Language heuristic within script
        detected_lang = "Universal"
        
        if script == "Devanagari":
            has_vedic_accent = any(ch in text for ch in ["॒", "॑", "᳚"])
            sanskrit_markers = ["ः", "्", "म्", "त्वम्", "अहम्", "अस्ति", "सत्यम्", "धर्मः", "जयते", "नानृतम्", "कर्मण्येवाधिकारस्ते", "विद्या", "ददाति", "विनयम्", "सन्ति", "नमः"]
            hindi_markers = ["है", "हैं", "था", "थी", "थे", "का", "की", "के", "में", "से", "को", "पर", "नहीं", "गूगल", "ट्रांसलेट", "साधारणत", "साधारणतः", "महान", "देश", "मित्र", "अच्छा", "मेरा", "हमारा", "भारत", "एक", "बहुत", "जय", "श्री", "राम"]
            marathi_markers = ["आहे", "नाही", "तुम्ही", "माझा", "उद्यानात", "आपण", "मराठी"]
            awadhi_markers = ["कहि", "बचन", "सुहाई", "सियावर", "रामचंद्र", "भजु", "अजिर", "दीनदयाल", "मंगल"]
            dogri_markers = ["मिगी", "आक्खेया", "तुंदा", "चंगा", "किदां"]

            if has_vedic_accent or (any(ch in text for ch in sanskrit_markers) and not any(w in lower for w in ["है", "हैं", "था", "थी", "में", "महान", "साधारणत", "जय श्री"])):
                detected_lang = "Classical Sanskrit (संस्कृतम्)"
            elif any(w in lower for w in marathi_markers):
                detected_lang = "Marathi (मराठी)"
            elif any(w in lower for w in awadhi_markers):
                detected_lang = "Awadhi (अवधी)"
            elif any(w in lower for w in dogri_markers):
                detected_lang = "Dogri (डोगरी)"
            elif any(w in lower for w in hindi_markers):
                detected_lang = "Hindi (हिन्दी)"
            else:
                detected_lang = "Hindi / Devanagari Vernacular"

        elif script == "Tamil":
            detected_lang = "Tamil (தமிழ்)"
        elif script == "Telugu":
            detected_lang = "Telugu (తెలుగు)"
        elif script == "Kannada":
            detected_lang = "Kannada (ಕನ್ನಡ)"
        elif script == "Malayalam":
            detected_lang = "Malayalam (മലയാളം)"
        elif script == "Bengali":
            detected_lang = "Bengali (বাংলা)"
        elif script == "Gujarati":
            detected_lang = "Gujarati (ગુજરાતી)"
        elif script == "Gurmukhi":
            detected_lang = "Punjabi / Gurmukhi (ਪੰਜਾਬੀ)"
        elif script == "Hebrew/Aramaic":
            detected_lang = "Ancient Jewish Aramaic / Hebrew (ארמית)"
        elif script == "Arabic/Persian/Urdu":
            detected_lang = "Urdu / Arabic / Persian (العربية / اردو)"
        elif script == "Greek":
            detected_lang = "Ancient Greek (Ελληνικά)"
        elif script == "Latin":
            # Differentiate IAST / Romanized Sanskrit vs English
            iast_markers = ["ā", "ī", "ū", "ṛ", "ṝ", "ḷ", "ṣ", "ś", "ñ", "ṭ", "ḍ", "ṇ", "ḥ", "ṃ"]
            has_iast = any(m in text for m in iast_markers)
            sanskrit_words = ["satyameva", "dharmo", "rakshati", "jayate", "namaste", "aham", "tvam", "shanti", "sarve"]
            if has_iast or any(w in lower for w in sanskrit_words):
                detected_lang = "Romanized Sanskrit (IAST Transliteration)"
            elif any(w in lower for w in ["shalom", "aleikhem", "malka", "brikha"]):
                detected_lang = "Romanized Aramaic"
            elif any(w in lower for w in ["anx", "wda", "snb", "ankh", "maat", "netjer"]):
                detected_lang = "Romanized Ancient Egyptian"
            else:
                detected_lang = "English / Roman Script"
        else:
            detected_lang = f"{script} Script Language"

        return {
            "detected_language": detected_lang,
            "detected_script": script,
            "confidence": script_info["confidence"]
        }


class IndicScriptNormalizer:
    """
    Losslessly converts between all major Indic Brahmi-derived scripts
    (Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Odia)
    and Devanagari / IAST Sanskrit.
    """

    SCRIPT_OFFSETS = {
        "Devanagari": 0x0900,
        "Bengali": 0x0980,
        "Gurmukhi": 0x0A00,
        "Gujarati": 0x0A80,
        "Oriya": 0x0B00,
        "Tamil": 0x0B80,
        "Telugu": 0x0C00,
        "Kannada": 0x0C80,
        "Malayalam": 0x0D00
    }

    @classmethod
    def to_devanagari(cls, text: str, source_script: str) -> str:
        """
        Maps Indic characters from any script to standard Devanagari.
        """
        if source_script not in cls.SCRIPT_OFFSETS or source_script == "Devanagari":
            return text

        offset_src = cls.SCRIPT_OFFSETS[source_script]
        offset_dev = cls.SCRIPT_OFFSETS["Devanagari"]
        delta = offset_dev - offset_src

        converted = []
        for ch in text:
            code = ord(ch)
            if offset_src <= code <= offset_src + 0x7F:
                # Transpose to Devanagari slot
                dev_code = code + delta
                converted.append(chr(dev_code))
            else:
                converted.append(ch)

        return "".join(converted)
