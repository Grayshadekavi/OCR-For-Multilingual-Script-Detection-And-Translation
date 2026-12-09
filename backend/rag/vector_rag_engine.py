import math
import re
import difflib
from typing import List, Dict, Any, Tuple, Optional
from corpora.parallel_corpora import get_corpus
from evaluation.evaluation_metrics import NLPEvaluationMetrics

# Attempt FAISS import with graceful fallback
FAISS_INSTALLED = False
try:
    import numpy as np
    import faiss
    FAISS_INSTALLED = True
except ImportError:
    FAISS_INSTALLED = False

class VectorRAGEngine:
    """
    RAG (Retrieval-Augmented Generation) Engine using FAISS indexing.
    Supports native scripts and Roman script transliterations across all languages.
    Performs missing word & phrase detection, semantic vector retrieval,
    and bidirectional Sanskrit concordance.
    """

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.corpus_entries: List[Dict[str, Any]] = []
        self.faiss_index = None
        self.vector_store: List[List[float]] = [] # Fallback vector store
        self.transfer_nlp = None
        try:
            from ocr.transfer_learning_models import PretrainedMultilingualNLPTransfer
            self.transfer_nlp = PretrainedMultilingualNLPTransfer(allow_download=False)
        except Exception:
            self.transfer_nlp = None
        
        # Build index on initialization
        self.rebuild_index()

    def _hash_text_to_vector(self, text: str) -> List[float]:
        """Deterministic 256-dim word & subword n-gram embedding."""
        clean = text.lower().strip()
        vec = [0.0] * self.dimension
        if not clean:
            return vec
        strip_chars = ',.!?।;:"\'()[]{}…'
        tokens = [t.strip(strip_chars) for t in clean.split() if t.strip(strip_chars)]
        for token in tokens:
            vec[abs(hash(token)) % self.dimension] += 2.0
            for n in [2, 3]:
                for i in range(len(token) - n + 1):
                    vec[abs(hash(token[i:i+n])) % self.dimension] += 1.0
        for n in [2, 3]:
            for i in range(len(clean) - n + 1):
                vec[abs(hash(clean[i:i+n])) % self.dimension] += 0.5
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 1e-9 else vec

    def _text_to_vector(self, text: str) -> List[float]:
        """
        Converts any sentence/phrase into a normalized 256-dim embedding vector.
        Blends transfer-learned MiniLM cross-script adapter vectors (when trained)
        with subword character n-grams for exact + semantic recall across all scripts.
        """
        hash_vec = self._hash_text_to_vector(text)
        if self.transfer_nlp is not None and getattr(self.transfer_nlp, "loaded", False):
            nlp_vec = self.transfer_nlp.encode_single(text)
            if nlp_vec and len(nlp_vec) == self.dimension:
                blended = [0.35 * nv + 0.65 * hv for nv, hv in zip(nlp_vec, hash_vec)]
                norm = math.sqrt(sum(v * v for v in blended))
                if norm > 1e-9:
                    return [v / norm for v in blended]
        return hash_vec

    def rebuild_index(self):
        """
        Populates the vector database from the parallel corpora.
        Uses batched MiniLM Transfer Adapter + FAISS IndexFlatIP if available.
        """
        self.corpus_entries = get_corpus()
        self.vector_store = []

        combined_texts = [
            f"{entry.get('native', '')} {entry.get('roman', '')} {entry.get('english', '')}"
            for entry in self.corpus_entries
        ]
        nlp_batch = None
        if self.transfer_nlp is not None and getattr(self.transfer_nlp, "loaded", False) and combined_texts:
            nlp_batch = self.transfer_nlp.encode_batch(combined_texts, batch_size=64)

        all_vectors = []
        for idx, combined_text in enumerate(combined_texts):
            hash_vec = self._hash_text_to_vector(combined_text)
            if nlp_batch is not None and idx < len(nlp_batch):
                nlp_vec = nlp_batch[idx]
                blended = [0.35 * nv + 0.65 * hv for nv, hv in zip(nlp_vec, hash_vec)]
                norm = math.sqrt(sum(v * v for v in blended))
                vec = [v / norm for v in blended] if norm > 1e-9 else hash_vec
            else:
                vec = hash_vec
            self.vector_store.append(vec)
            all_vectors.append(vec)

        if FAISS_INSTALLED and all_vectors:
            try:
                np_vectors = np.array(all_vectors, dtype=np.float32)
                # Inner product index for cosine similarity of normalized vectors
                self.faiss_index = faiss.IndexFlatIP(self.dimension)
                self.faiss_index.add(np_vectors)
            except Exception as e:
                self.faiss_index = None
        else:
            self.faiss_index = None

    def search_similar(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves top-k most similar sentences from the corpus using FAISS vector search.
        """
        if not query.strip() or not self.corpus_entries:
            return []

        q_vec = self._text_to_vector(query)
        results = []

        if self.faiss_index is not None and FAISS_INSTALLED:
            try:
                np_q = np.array([q_vec], dtype=np.float32)
                distances, indices = self.faiss_index.search(np_q, min(top_k, len(self.corpus_entries)))
                for dist, idx in zip(distances[0], indices[0]):
                    if idx >= 0 and idx < len(self.corpus_entries):
                        entry = dict(self.corpus_entries[idx])
                        entry["similarity_score"] = float(round(dist, 4))
                        entry["vector_backend"] = "FAISS (IndexFlatIP)"
                        results.append(entry)
                return results
            except Exception:
                pass

        # High-performance cosine similarity fallback
        scored = []
        for idx, vec in enumerate(self.vector_store):
            # Cosine similarity is dot product of normalized vectors
            dot = sum(q_vec[i] * vec[i] for i in range(self.dimension))
            scored.append((dot, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        for score, idx in scored[:top_k]:
            entry = dict(self.corpus_entries[idx])
            entry["similarity_score"] = float(round(score, 4))
            entry["vector_backend"] = "Cosine Similarity Vector Store (FAISS API Equivalent)"
            results.append(entry)

        return results

    def detect_and_fill_missing_words(self, sentence: str, source_lang: str = "Sanskrit") -> Dict[str, Any]:
        """
        Identifies missing words or phrases in ANY language / Roman script sentence,
        retrieves the ground truth parallel sentence using FAISS RAG,
        infills the missing word/phrase, and returns confidence scores.
        """
        clean_sentence = sentence.strip()
        has_explicit_gap = bool(
            re.search(r'(?:^|\s)(?:_+|\[gap\]|\[blank\]|\[…\]|\[\.\.\.\]|\[\s*…\s*\]|\[missing\]|\?+|…)(?:\s|$)', clean_sentence, re.IGNORECASE)
            or any(m in clean_sentence for m in ["___", "[___]", "[...]", "[…]", "…", "[missing]", "...", "[ … ]"])
        )

        # 1. FAISS Semantic Search
        # Strip gap markers for query vectorization
        search_query = re.sub(r'[_?*\[\]…\.]', ' ', clean_sentence).strip()
        rag_matches = self.search_similar(search_query, top_k=3)

        if not rag_matches:
            return {
                "has_missing_words": False,
                "reconstructed_sentence": sentence,
                "filled_words": [],
                "rag_matches": []
            }

        best_match = rag_matches[0]
        similarity = best_match.get("similarity_score", 0.85)
        if similarity < 0.42:
            no_match = {
                "id": "NONE (Out-of-Corpus)",
                "category": "Out-of-Corpus Direct Analysis (Below Relevance Threshold)",
                "similarity_score": similarity,
                "vector_backend": best_match.get("vector_backend", "FAISS (IndexFlatIP)"),
            }
            return {
                "has_missing_words": False,
                "reconstructed_sentence": sentence,
                "filled_words": [],
                "top_rag_match": no_match,
                "all_rag_matches": [],
                "rag_backend": no_match["vector_backend"],
            }

        # Determine reference text based on Roman vs Native script
        is_roman = all(ord(c) < 128 for c in search_query if c.isalpha())
        ref_text = best_match.get("roman", "") if is_roman else best_match.get("native", "")
        if not ref_text:
            ref_text = best_match.get("native", "")

        ref_tokens = ref_text.split()
        input_tokens = clean_sentence.split()

        filled_words = []
        reconstructed_tokens = []

        # Case A: Explicit gap marker (e.g., "satyameva ___", "dharmo rakshati ___", "I want to ___ home")
        if has_explicit_gap:
            # Check script & lexical similarity before replacing
            clean_no_gaps = re.sub(r'[_?*\[\]…\.]', '', clean_sentence).lower().strip()
            ref_no_punct = re.sub(r'[,.!?।;:\'\"()\[\]…\.]', '', ref_text).lower().strip()
            seq_ratio = difflib.SequenceMatcher(None, clean_no_gaps, ref_no_punct).ratio()

            if seq_ratio >= 0.55 and similarity >= 0.45:
                matcher = difflib.SequenceMatcher(None, [t.lower().strip("_,.!?[]… ") for t in input_tokens], [t.lower().strip(",.!?[]… ") for t in ref_tokens])
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == "equal":
                        reconstructed_tokens.extend(input_tokens[i1:i2])
                    elif tag == "replace" or tag == "delete":
                        missing_phrase = " ".join(ref_tokens[j1:j2])
                        if missing_phrase:
                            reconstructed_tokens.append(missing_phrase)
                            eval_res = NLPEvaluationMetrics.compute_full_matrix(missing_phrase, ref_text)
                            filled_words.append({
                                "type": "Missing Word / Phrase",
                                "damaged_slot": " ".join(input_tokens[i1:i2]),
                                "filled_text": missing_phrase,
                                "bleu_score": eval_res["bleu_score"],
                                "cosine_similarity": eval_res["cosine_similarity"],
                                "rouge_l": eval_res["rouge_l_f1"],
                                "character_error_rate": eval_res["character_error_rate"],
                                "rag_source_id": best_match.get("id"),
                                "rag_context": ref_text,
                                "sanskrit_translation": best_match.get("sanskrit", ""),
                                "justification": f"FAISS RAG verified against '{best_match.get('category')}' (BLEU: {eval_res['bleu_score']}, Cosine: {eval_res['cosine_similarity']})."
                            })
                    elif tag == "insert":
                        missing_phrase = " ".join(ref_tokens[j1:j2])
                        reconstructed_tokens.append(missing_phrase)
                        eval_res = NLPEvaluationMetrics.compute_full_matrix(missing_phrase, ref_text)
                        filled_words.append({
                            "type": "Omitted Word / Phrase",
                            "damaged_slot": "[omitted slot]",
                            "filled_text": missing_phrase,
                            "bleu_score": eval_res["bleu_score"],
                            "cosine_similarity": eval_res["cosine_similarity"],
                            "rouge_l": eval_res["rouge_l_f1"],
                            "character_error_rate": eval_res["character_error_rate"],
                            "rag_source_id": best_match.get("id"),
                            "rag_context": ref_text,
                            "sanskrit_translation": best_match.get("sanskrit", ""),
                            "justification": f"FAISS RAG aligned omitted phrase from corpus '{best_match.get('id')}' (BLEU: {eval_res['bleu_score']}, Cosine: {eval_res['cosine_similarity']})."
                        })
            else:
                # Out-of-dataset sentence: leave blank slot intact so Hankel fb-DMD resolves it dynamically
                reconstructed_tokens = input_tokens
        else:
            # Case B: Implicit omission (incomplete sentence with similarity > 0.65 to an existing formula)
            matcher = difflib.SequenceMatcher(None, [t.lower() for t in input_tokens], [t.lower() for t in ref_tokens])
            missing_found = False
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "insert" and similarity >= 0.68:
                    missing_found = True
                    missing_phrase = " ".join(ref_tokens[j1:j2])
                    reconstructed_tokens.append(missing_phrase)
                    eval_res = NLPEvaluationMetrics.compute_full_matrix(missing_phrase, ref_text)
                    filled_words.append({
                        "type": "Syntactically Incomplete Sentence",
                        "damaged_slot": f"Between '{input_tokens[i1-1] if i1 > 0 else 'START'}' and '{input_tokens[i1] if i1 < len(input_tokens) else 'END'}'",
                        "filled_text": missing_phrase,
                        "bleu_score": eval_res["bleu_score"],
                        "cosine_similarity": eval_res["cosine_similarity"],
                        "rouge_l": eval_res["rouge_l_f1"],
                        "character_error_rate": eval_res["character_error_rate"],
                        "rag_source_id": best_match.get("id"),
                        "rag_context": ref_text,
                        "sanskrit_translation": best_match.get("sanskrit", ""),
                        "justification": f"RAG vector alignment (BLEU: {eval_res['bleu_score']}, Cosine: {eval_res['cosine_similarity']})."
                    })
                else:
                    reconstructed_tokens.extend(input_tokens[i1:i2])

            if not missing_found:
                reconstructed_tokens = input_tokens

        reconstructed_str = " ".join(reconstructed_tokens)

        return {
            "has_missing_words": len(filled_words) > 0,
            "reconstructed_sentence": reconstructed_str if filled_words else sentence,
            "filled_words": filled_words,
            "top_rag_match": best_match,
            "all_rag_matches": rag_matches,
            "rag_backend": best_match.get("vector_backend", "FAISS")
        }
