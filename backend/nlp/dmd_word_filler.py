"""
Dynamic Mode Decomposition (DMD) Multilingual Missing Word Filler.

Apt DMD Variant Selected:
  Hankel-Embedded Forward-Backward Exact DMD (fb-Hankel-DMD)

Why fb-Hankel-DMD is optimal for multilingual missing-word / lacuna infilling:
1. Short-Sequence Rank Enrichment (Hankel Time-Delay Embedding):
   Sentences have fewer tokens T than embedding dimensions d. Stacking
   time-delayed word vectors into a Hankel trajectory matrix H resolves
   rank deficiency and captures multi-word syntactic/semantic dynamics.
2. Bidirectional Context (Forward-Backward Exact DMD):
   Missing words/blanks can appear anywhere in a sentence. Forward Exact DMD
   evolves left context forward to the blank, while Backward Exact DMD evolves
   right context backward to the blank, fusing both into a de-biased state
   prediction v_hat.
3. Script- & Language-Constrained Candidate Matrix Selection:
   Candidate words in the detected/target language and Unicode script are
   embedded as column vectors in candidate matrix C, projected onto the
   dominant DMD modes Phi_r, and ranked to select the best-fitted word(s).
"""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from nlp.universal_script_engine import UniversalScriptDetector

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class DMDMultilingualWordFiller:
    """
    Uses Hankel-Embedded Forward-Backward Exact DMD to predict missing-word
    state vectors and select the best-fitted words in any language & script.
    """

    def __init__(self, dimension: int = 128, delay_steps: int = 2, rank: int = 4):
        self.dimension = dimension
        self.delay_steps = delay_steps
        self.rank = rank
        self.dmd_type = "Hankel-Embedded Forward-Backward Exact DMD (fb-Hankel-DMD)"

    # ------------------------------------------------------------------
    # Script-Aware Multilingual Word Vectorizer
    # ------------------------------------------------------------------
    def word_to_vector(self, word: str) -> List[float]:
        """
        Maps any word in any Unicode script (Devanagari, Tamil, Telugu, Bengali,
        Arabic, Hebrew, Latin, etc.) to a unit-norm dense vector using deterministic
        character n-gram & Unicode-block hashing.
        """
        clean = word.lower().strip(" ,.!?।॥;:\"'()[]{}")
        vec = [0.0] * self.dimension
        if not clean:
            return vec

        # Whole-token hash (stable across runs using polynomial rolling hash)
        def _stable_hash(s: str) -> int:
            h = 2166136261
            for ch in s:
                h ^= ord(ch)
                h = (h * 16777619) & 0xFFFFFFFF
            return h

        vec[_stable_hash(clean) % self.dimension] += 2.5

        # Character 1-grams, 2-grams, 3-grams
        padded = f"^{clean}$"
        for n, weight in [(1, 0.4), (2, 1.0), (3, 1.4)]:
            for i in range(max(0, len(padded) - n + 1)):
                sub = padded[i : i + n]
                vec[_stable_hash(sub) % self.dimension] += weight

        # Script-block signature so same-script words cluster together
        if clean:
            block = ord(clean[0]) >> 7
            vec[block % self.dimension] += 1.2

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-9:
            vec = [v / norm for v in vec]
        return vec

    # ------------------------------------------------------------------
    # Exact DMD & Hankel Forward-Backward Core
    # ------------------------------------------------------------------
    def _build_hankel_pair(self, seq_vecs: Any, delay: int) -> Tuple[Any, Any]:
        """
        Constructs Hankel snapshot matrices X and X' from sequence vectors (d x T).
        Each column of X stacks `delay` consecutive word vectors.
        """
        d, t_len = seq_vecs.shape
        eff_delay = max(1, min(delay, t_len - 1))
        cols = t_len - eff_delay
        if cols < 1:
            return seq_vecs[:, :-1], seq_vecs[:, 1:]

        x_blocks = [seq_vecs[:, i : i + cols] for i in range(eff_delay)]
        xp_blocks = [seq_vecs[:, i + 1 : i + 1 + cols] for i in range(eff_delay)]
        return np.vstack(x_blocks), np.vstack(xp_blocks)

    def _exact_dmd_predict_next(self, seq_vecs: List[List[float]]) -> Tuple[List[float], Dict[str, Any]]:
        """
        Executes Exact DMD (Tu et al., 2014) on a sequence of word vectors
        to predict the next state vector and extract dominant DMD modes/eigenvalues.
        """
        if not seq_vecs:
            return [0.0] * self.dimension, {"rank_used": 0, "dominant_eigenvalues": []}
        if len(seq_vecs) == 1:
            return seq_vecs[0], {"rank_used": 1, "dominant_eigenvalues": [1.0]}

        if not HAS_NUMPY:
            # Pure-Python weighted exponential moving average Koopman proxy
            pred = [0.0] * self.dimension
            total_w = 0.0
            for idx, v in enumerate(seq_vecs):
                w = float(idx + 1)
                total_w += w
                for j in range(self.dimension):
                    pred[j] += w * v[j]
            norm = math.sqrt(sum(x * x for x in pred)) or 1.0
            return [x / norm for x in pred], {"rank_used": 1, "dominant_eigenvalues": [1.0]}

        mat = np.array(seq_vecs, dtype=np.float64).T  # (d, T)
        x_mat, xp_mat = self._build_hankel_pair(mat, self.delay_steps)

        u, s, vt = np.linalg.svd(x_mat, full_matrices=False)
        r = max(1, min(self.rank, len(s), int(np.sum(s > 1e-8))))
        u_r = u[:, :r]
        s_r = s[:r]
        v_r = vt[:r, :].T

        # Reduced Koopman operator A_tilde = U_r^T * X' * V_r * S_r^{-1}
        s_inv = np.diag(1.0 / np.maximum(s_r, 1e-9))
        a_tilde = u_r.T @ xp_mat @ v_r @ s_inv
        eigvals, w_eig = np.linalg.eig(a_tilde)

        # Exact DMD modes Phi = X' * V_r * S_r^{-1} * W
        phi = xp_mat @ v_r @ s_inv @ w_eig

        # Project last Hankel column onto DMD modes and advance by 1 step (Lambda * b)
        x_last = x_mat[:, -1]
        # Solve Phi * b ≈ x_last via least squares
        b, _, _, _ = np.linalg.lstsq(phi, x_last, rcond=None)
        x_next_hankel = np.real(phi @ (eigvals * b))

        # Extract the newest block (last `dimension` rows of Hankel state)
        pred_vec = np.nan_to_num(x_next_hankel[-self.dimension :], nan=0.0, posinf=0.0, neginf=0.0)
        norm = float(np.linalg.norm(pred_vec))
        if np.isfinite(norm) and norm > 1e-9:
            pred_vec = pred_vec / norm
        else:
            fallback = np.nan_to_num(mat[:, -1], nan=0.0, posinf=0.0, neginf=0.0)
            fnorm = float(np.linalg.norm(fallback))
            pred_vec = (fallback / fnorm) if (np.isfinite(fnorm) and fnorm > 1e-9) else np.zeros(self.dimension, dtype=np.float64)

        eigs_summary = [round(float(abs(ev)), 4) for ev in eigvals[:4]]
        return pred_vec.tolist(), {
            "rank_used": int(r),
            "dominant_eigenvalues": eigs_summary,
            "hankel_rows": int(x_mat.shape[0]),
            "hankel_cols": int(x_mat.shape[1]),
        }

    # ------------------------------------------------------------------
    # Candidate Matrix Construction & Best-Fit Word Selection
    # ------------------------------------------------------------------
    def _collect_language_candidates(
        self,
        source_lang: str,
        target_script: str,
        vocabulary: Optional[Dict[str, set]] = None,
        corpus_entries: Optional[List[Dict[str, Any]]] = None,
        extra_lexicon: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Collects candidate words strictly matching the target language and script
        (with safe fallback to all script-matching words across corpora).
        """
        candidates = set()

        if vocabulary:
            if source_lang in vocabulary:
                candidates.update(vocabulary[source_lang])
            for lang_key, words in vocabulary.items():
                if lang_key.lower() == source_lang.lower():
                    candidates.update(words)

        if corpus_entries:
            sl_low = (source_lang or "").lower()
            for entry in corpus_entries:
                entry_lang = (entry.get("language", "") or "").lower()
                if (
                    source_lang in ["auto", "Universal", ""]
                    or (entry_lang and (sl_low in entry_lang or entry_lang in sl_low))
                ):
                    for field in ["native", "roman"]:
                        txt = entry.get(field, "")
                        for tok in txt.split():
                            clean = tok.strip(" ,.!?।॥;:\"'()[]{}")
                            if clean:
                                candidates.add(clean)

        if extra_lexicon:
            for word in extra_lexicon.keys():
                candidates.add(word)

        # Filter by script compatibility when target_script is known (non-Unknown)
        if target_script and target_script not in ["Unknown", "auto", ""]:
            script_matched = []
            for w in candidates:
                det_info = UniversalScriptDetector.detect_script(w)
                det = det_info.get("primary_script", "") if isinstance(det_info, dict) else str(det_info)
                if det == target_script or (target_script == "Devanagari" and det == "Devanagari"):
                    script_matched.append(w)
            if script_matched:
                return sorted(set(script_matched))

        return sorted(candidates)

    def fill_missing_words(
        self,
        text: str,
        source_lang: str = "auto",
        vocabulary: Optional[Dict[str, set]] = None,
        corpus_entries: Optional[List[Dict[str, Any]]] = None,
        extra_lexicon: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Detects blank/missing word slots ('_', '___', '?', '[gap]', '[blank]', '...')
        or damaged tokens with '_'/'?', builds the word-vector matrix for the
        sentence, runs Forward-Backward Hankel-DMD, places candidate word vectors
        into matrix C, and selects the best-fitted words in that language & script.
        """
        if not text or not text.strip():
            return {
                "dmd_type": self.dmd_type,
                "filled_text": text,
                "blank_resolutions": [],
                "dmd_diagnostics": {},
            }

        det = UniversalScriptDetector.detect_language(text, hint_lang=source_lang)
        resolved_lang = det["detected_language"] if source_lang in ["auto", "", "Universal", None] else source_lang
        target_script = det["detected_script"]

        tokens = text.split()
        blank_pattern = re.compile(r"^(\[gap\]|\[blank\]|_+|\?+|\.\.\.|…)$", re.IGNORECASE)

        blank_indices = []
        partial_indices = []
        for idx, tok in enumerate(tokens):
            clean = tok.strip(" ,.!?।॥;:\"'()[]{}")
            if blank_pattern.match(clean):
                blank_indices.append(idx)
            elif "_" in clean or "?" in clean:
                partial_indices.append(idx)

        target_indices = blank_indices + partial_indices
        if not target_indices:
            return {
                "dmd_type": self.dmd_type,
                "resolved_language": resolved_lang,
                "target_script": target_script,
                "filled_text": text,
                "blank_resolutions": [],
                "dmd_diagnostics": {"status": "No blank/gap tokens detected"},
            }

        cand_words = self._collect_language_candidates(
            source_lang=resolved_lang,
            target_script=target_script,
            vocabulary=vocabulary,
            corpus_entries=corpus_entries,
            extra_lexicon=extra_lexicon,
        )
        if not cand_words:
            return {
                "dmd_type": self.dmd_type,
                "resolved_language": resolved_lang,
                "target_script": target_script,
                "filled_text": text,
                "blank_resolutions": [],
                "dmd_diagnostics": {"status": "No candidate vocabulary available for script"},
            }

        # Build Candidate Matrix C (M x d)
        # Filter out modern tech/Hindi loanwords when filling Classical Sanskrit unless already in context
        if "sanskrit" in (resolved_lang or "").lower():
            modern_loanwords = {"स्कूल", "गूगल", "ट्रांसलेट", "सर्च", "इंटरनेट", "कंप्यूटर", "कम्प्यूटर", "मोबाइल", "वेबसाइट", "सॉफ्टवेयर", "एआई", "मॉडल", "एजेंट", "डाटा", "कोड"}
            filtered_sanskrit = [w for w in cand_words if w not in modern_loanwords]
            if filtered_sanskrit:
                cand_words = filtered_sanskrit

        cand_vecs = [self.word_to_vector(w) for w in cand_words]
        if HAS_NUMPY:
            cand_matrix = np.array(cand_vecs, dtype=np.float64)  # (M, d)

        filled_tokens = list(tokens)
        resolutions = []
        last_diag = {}

        for b_idx in target_indices:
            left_vecs = [self.word_to_vector(filled_tokens[i]) for i in range(b_idx) if not blank_pattern.match(filled_tokens[i])]
            right_vecs = [self.word_to_vector(filled_tokens[i]) for i in range(len(filled_tokens) - 1, b_idx, -1) if not blank_pattern.match(filled_tokens[i])]

            fwd_pred, fwd_diag = self._exact_dmd_predict_next(left_vecs)
            bwd_pred, bwd_diag = self._exact_dmd_predict_next(right_vecs)

            # Fuse forward & backward DMD predicted vectors
            if left_vecs and right_vecs:
                fused = [0.5 * f + 0.5 * b for f, b in zip(fwd_pred, bwd_pred)]
            elif left_vecs:
                fused = fwd_pred
            elif right_vecs:
                fused = bwd_pred
            else:
                fused = self.word_to_vector(resolved_lang)

            f_norm = math.sqrt(sum(x * x for x in fused)) or 1.0
            fused = [x / f_norm for x in fused]

            # Score every candidate word in C against DMD predicted state vector
            orig_tok = tokens[b_idx]
            is_partial = ("_" in orig_tok or "?" in orig_tok) and not blank_pattern.match(orig_tok.strip(" ,.!?।॥"))
            stripped_partial = re.sub(r"[_?*,.!?।॥]", "", orig_tok).lower()
            adjacent_words = set()
            if b_idx > 0:
                adjacent_words.add(filled_tokens[b_idx - 1].lower().strip(" ,.!?।॥"))
            if b_idx + 1 < len(filled_tokens):
                adjacent_words.add(filled_tokens[b_idx + 1].lower().strip(" ,.!?।॥"))

            if HAS_NUMPY:
                c_mat = np.nan_to_num(cand_matrix, nan=0.0, posinf=0.0, neginf=0.0)
                f_arr = np.nan_to_num(np.array(fused, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                sims = np.einsum("ij,j->i", c_mat, f_arr)
                scored = []
                for m_idx, word in enumerate(cand_words):
                    dmd_score = float(sims[m_idx])
                    ortho_bonus = 0.0
                    if is_partial and stripped_partial:
                        # Orthographic consistency bonus for partially damaged tokens
                        common = sum(1 for ch in stripped_partial if ch in word.lower())
                        ortho_bonus = 0.65 * (common / max(1, len(word)))
                    repeat_penalty = -0.55 if (not is_partial and word.lower() in adjacent_words) else 0.0
                    scored.append((dmd_score + ortho_bonus + repeat_penalty, dmd_score, word))
            else:
                scored = []
                for m_idx, word in enumerate(cand_words):
                    dmd_score = sum(a * b for a, b in zip(cand_vecs[m_idx], fused))
                    ortho_bonus = 0.0
                    if is_partial and stripped_partial:
                        common = sum(1 for ch in stripped_partial if ch in word.lower())
                        ortho_bonus = 0.65 * (common / max(1, len(word)))
                    repeat_penalty = -0.55 if (not is_partial and word.lower() in adjacent_words) else 0.0
                    scored.append((dmd_score + ortho_bonus + repeat_penalty, dmd_score, word))

            scored.sort(key=lambda x: -x[0])
            best_total, best_dmd, best_word = scored[0]
            filled_tokens[b_idx] = best_word

            last_diag = {
                "forward_dmd": fwd_diag,
                "backward_dmd": bwd_diag,
                "candidate_matrix_shape": [len(cand_words), self.dimension],
            }
            resolutions.append({
                "slot_index": b_idx,
                "original_token": orig_tok,
                "selected_word": best_word,
                "dmd_modal_alignment": round(best_dmd, 4),
                "combined_fit_score": round(best_total, 4),
                "top_candidates": [
                    {"word": w, "dmd_score": round(ds, 4)} for _, ds, w in scored[:top_k]
                ],
            })

        return {
            "dmd_type": self.dmd_type,
            "resolved_language": resolved_lang,
            "target_script": target_script,
            "filled_text": " ".join(filled_tokens),
            "blank_resolutions": resolutions,
            "dmd_diagnostics": last_diag,
        }
