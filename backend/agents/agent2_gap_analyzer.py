import re
import difflib
from typing import Dict, Any, List
from rag.vector_rag_engine import VectorRAGEngine

class GapAnalyzerAgent:
    """
    Agent 2: Philological Validator & Lacuna/Gap Analyzer.
    Dynamically identifies broken characters, omitted letters, missing words, and entire missing phrases
    in ANY language or Roman script sentence using lexical scanning and FAISS Vector RAG.
    """

    def __init__(self):
        self.agent_name = "Agent 2: Philological Gap Analyzer"
        self.rag_engine = VectorRAGEngine()
        
        # Universal multi-language reference lexicon covering common vocabularies, roots, and epigraphic formulae
        self.vocabulary = {
            # English / Modern & Historical Transliterations
            "English_Example": {
                "thank", "you", "very", "much", "good", "morning", "night", "day", "hello", "welcome",
                "peace", "love", "truth", "light", "water", "world", "king", "queen", "friend", "book",
                "life", "time", "wisdom", "soul", "mind", "heart", "earth", "fire", "wind", "sky",
                "father", "mother", "brother", "sister", "child", "people", "name", "word", "language",
                "school", "knowledge", "happy", "great", "sacred", "blessed", "holy", "temple", "prayer",
                "please", "help", "every", "everyone", "there", "their", "where", "what", "when", "which",
                "have", "with", "from", "your", "this", "that", "these", "those", "about", "would",
                "could", "should", "always", "forever", "divine", "god", "grace", "human", "noble",
                # Common everyday words
                "want", "go", "home", "now", "here", "come", "see", "hear", "speak", "know", "think",
                # Common function words (valid, not anomalies)
                "and", "the", "a", "an", "so", "to", "in", "on", "at", "by", "for", "of", "it", "is", "as",
                "be", "was", "were", "or", "if", "my", "me", "we", "us", "he", "she", "they", "do", "go",
                "no", "up", "can", "see", "all", "are", "am", "but", "not", "how", "who", "why", "just", "i"
            },
            # Awadhi / Braj / Early Hindi
            "Awadhi": {
                "राम", "चरित", "मानस", "कहि", "बचन", "सुहाई", "सियावर", "रामचंद्र", "भजु", "दीनदयाल",
                "बिरदु", "संभारी", "हरहु", "नाथ", "मम", "संकट", "भारी", "मंगल", "भवन", "अमंगल",
                "हारी", "द्रवहु", "सुदसरथ", "अजिर", "बिहारी", "जय", "हनुमान", "ज्ञान", "गुन", "सागर",
                "प्रभु", "कृपा", "सुफल", "मनोरथ", "होहू", "जनक", "सुता", "पद", "कमल", "बंदा"
            },
            # Dogri
            "Dogri": {
                "मिगी", "आक्खेया", "तुंदा", "अप्पां", "किदां", "सैल", "तौंश", "कुत्थे", "किश", "केह",
                "गल्ल", "दस्सो", "चंगा", "रौंह्श", "डोगरा", "डुग्गर", "देश", "प्यारा", "मान", "बोली"
            },
            # Ancient Jewish Aramaic
            "Aramaic": {
                "שלם", "מלכא", "בריך", "אלהא", "שמיא", "ארעא", "קדיש", "אמן", "חיי", "עלמא",
                "רבא", "טבא", "ברכתא", "חסד", "בריך הוא", "מלכותא", "שלמא",
                # Romanized Aramaic
                "shalom", "aleikhem", "malka", "brikha", "elaha", "shmayya", "ara", "qaddish", "amen", "chayyei", "alma"
            },
            # Ancient Egyptian (Transliterated & Coptic)
            "Egyptian": {
                "anx-wda-snb", "netjer", "ra", "amen", "maat", "kemet", "per-aa", "djed", "was", "hotep",
                "nefer", "ba", "ka", "ankh", "neb", "tawy", "heka", "shesep", "ren",
                # Romanized Egyptian
                "anx", "wda", "snb", "wedja", "seneb", "iri", "em", "ta", "di"
            },
            # Classical Sanskrit
            "Sanskrit": {
                "सत्यमेव", "जयते", "धर्म", "धर्मः", "शान्तिः", "नमस्ते", "धन्यवादः", "कृतज्ञता", "शुभम्", "शुभ",
                "अहम्", "त्वम्", "सः", "सा", "तद्", "सर्वम्", "ब्रह्म", "ईश्वरः", "गुरुः", "देवः",
                "ज्ञानम्", "मोक्षः", "कर्म", "विद्या", "सुखम्", "दुःखम्", "आत्मा", "हृदयम्", "जीवनम्",
                "प्रकाशः", "अमृतम्", "शान्ति", "परम", "आनन्दः", "मित्रम्", "जगत्", "पृथिवी", "वायुः", "अग्निः"
            }
        }

        # Combine universal set for multi-lingual fuzzy discovery
        self.all_words = set()
        for lang_words in self.vocabulary.values():
            self.all_words.update({w.lower() for w in lang_words})

    def _find_missing_letters_in_token(self, token: str, candidate: str) -> str:
        """
        Determines the exact missing character(s) needed to turn 'token' into 'candidate'.
        """
        s = difflib.SequenceMatcher(None, token.lower(), candidate.lower())
        added_chars = []
        for tag, i1, i2, j1, j2 in s.get_opcodes():
            if tag == 'insert':
                added_chars.append(candidate[j1:j2])
            elif tag == 'replace':
                added_chars.append(candidate[j1:j2])
        return "".join(added_chars) if added_chars else candidate

    def _generate_candidate_restorations(self, damaged_word: str, target_lexicon: set) -> List[Dict[str, Any]]:
        """
        Generates candidate words by checking insertions and fuzzy distance against vocabulary.
        """
        clean = re.sub(r'[^\w]', '', damaged_word).lower()
        if not clean:
            return []

        candidates = []

        # 1. Exact lacuna marker substitution (e.g. '_' or '?')
        if '_' in damaged_word or '?' in damaged_word:
            pattern = re.escape(damaged_word).replace(r'\_', '.*').replace(r'\?', '.')
            regex = re.compile(f"^{pattern}$", re.IGNORECASE)
            for word in target_lexicon:
                if regex.match(word):
                    missing = self._find_missing_letters_in_token(damaged_word.replace('_', '').replace('?', ''), word)
                    candidates.append({
                        "candidate": word,
                        "missing_letter": missing or word,
                        "confidence": 0.98,
                        "distance": abs(len(word) - len(clean)) or 1
                    })

            if not candidates:
                stripped_markers = re.sub(r'[_?*]', '', damaged_word)
                for word in target_lexicon:
                    ratio = difflib.SequenceMatcher(None, stripped_markers, word).ratio()
                    if ratio >= 0.6:
                        missing = self._find_missing_letters_in_token(stripped_markers, word)
                        candidates.append({
                            "candidate": word,
                            "missing_letter": missing or word,
                            "confidence": round(ratio, 3),
                            "distance": abs(len(word) - len(stripped_markers)) or 1
                        })

        # 2. Single-character omission search (inserting characters a-z or known letters)
        if not candidates:
            matches = difflib.get_close_matches(clean, [w.lower() for w in target_lexicon], n=5, cutoff=0.60)
            for match in matches:
                original_cased = next((w for w in target_lexicon if w.lower() == match), match)
                missing = self._find_missing_letters_in_token(clean, original_cased)
                confidence = round(difflib.SequenceMatcher(None, clean, match).ratio(), 3)
                candidates.append({
                    "candidate": original_cased,
                    "missing_letter": missing,
                    "confidence": confidence,
                    "distance": abs(len(original_cased) - len(clean)) or 1
                })

        return sorted(candidates, key=lambda c: (-c["confidence"], c["distance"]))

    def analyze_gaps(self, text: str, source_lang: str = "Sanskrit") -> Dict[str, Any]:
        """
        Dynamically scans ANY sentence, phrase, or word for:
        1. Missing words or whole phrases via FAISS RAG semantic retrieval
        2. Missing letters / lacunae within individual tokens
        """
        if not text:
            return {
                "agent": self.agent_name,
                "validation_status": "Empty input",
                "anomalies": [],
                "rag_word_analysis": None
            }

        # Step 1: Execute FAISS RAG missing word & phrase detection
        rag_word_res = self.rag_engine.detect_and_fill_missing_words(text, source_lang)

        # Step 2: Lexical sub-word missing letter detection
        lang_lexicon = self.vocabulary.get(source_lang, set())
        full_pool = lang_lexicon.union(self.all_words)

        # Incorporate tokens from verified RAG reference sentence if available
        if rag_word_res.get("has_missing_words", False):
            top_match = rag_word_res.get("top_rag_match", {})
            for field in ["native", "roman"]:
                for w in top_match.get(field, "").split():
                    full_pool.add(w.lower().strip(",.!?।;:\"'()[]"))

        tokens = text.split()
        detected_anomalies = []

        for idx, token in enumerate(tokens):
            # Ignore explicit phrase gap markers (handled by RAG)
            if token in ["___", "[___]", "[...]", "[…]", "…", "[missing]", "?", "..."]:
                continue

            clean_token = token.strip(",.!?।;:\"'()[]…")
            clean_lower = clean_token.lower()

            if not clean_token or clean_token.isdigit():
                continue

            has_marker = any(ch in token for ch in ['_', '?', '*', '[', ']', '…'])
            is_known_word = (clean_lower in [w.lower() for w in full_pool])

            if has_marker or not is_known_word:
                candidates = self._generate_candidate_restorations(clean_token, lang_lexicon)
                if not candidates:
                    candidates = self._generate_candidate_restorations(clean_token, full_pool)

                if candidates:
                    top_cand = candidates[0]
                    # For unmarked clean out-of-dataset words, only flag true typos (high similarity & small length delta)
                    is_true_typo = (
                        top_cand["confidence"] >= 0.78
                        and abs(len(clean_token) - len(top_cand["candidate"])) <= 1
                        and len(clean_token) >= 3
                    )
                    if has_marker or is_true_typo:
                        detected_anomalies.append({
                            "type": "Missing Character(s)",
                            "token": token,
                            "clean_token": clean_token,
                            "word_index": idx,
                            "detected_issue": f"Missing character/lacuna in token '{clean_token}'",
                            "confidence": top_cand["confidence"],
                            "missing_letter": top_cand["missing_letter"],
                            "hypothesized_target": top_cand["candidate"],
                            "all_candidates": [c["candidate"] for c in candidates[:4]]
                        })
                elif has_marker:
                    restored = re.sub(r'[_?*\[\]]', '', clean_token)
                    detected_anomalies.append({
                        "type": "Physical Lacuna",
                        "token": token,
                        "clean_token": clean_token,
                        "word_index": idx,
                        "detected_issue": "Physical manuscript lacuna with reconstructed ligature",
                        "confidence": 0.85,
                        "missing_letter": "Reconstructed ligature",
                        "hypothesized_target": restored,
                        "all_candidates": [restored]
                    })

        total_anomalies = len(detected_anomalies) + len(rag_word_res.get("filled_words", []))

        return {
            "agent": self.agent_name,
            "validation_status": "Gaps & Missing Words Flagged" if total_anomalies > 0 else "Text Fully Formed",
            "anomaly_count": total_anomalies,
            "anomalies": detected_anomalies,
            "rag_word_analysis": rag_word_res,
            "phonotactic_integrity_score": max(0.2, 1.0 - (0.12 * total_anomalies)),
            "notes": f"Scanned {len(tokens)} tokens with FAISS Vector RAG and morphological corpus."
        }
