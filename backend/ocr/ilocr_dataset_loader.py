#!/usr/bin/env python3
"""
IIIT-H NLTM Indic OCR Dataset Loader & Integrator
Source Portal: https://ilocr.iiit.ac.in/dataset/

Integrates Printed (Mozhi), Handwritten (IIIT-INDIC-HW-WORDS), Scene Text (IndicSTR12),
and Synthetic (IIIT-Synthetic-R/M) datasets across 13 Indic languages into:
1. Multilingual word & contiguous-sentence corpora for FAISS Vector RAG & Hankel fb-DMD word filling.
2. Real word/scene/handwritten image samples & ground-truth transcripts for PINN-UNet++ & Optical OCR.
"""

import os
import re
import io
import json
import zipfile
import argparse
import urllib.request
from collections import defaultdict
from typing import Dict, Any, List, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
ILOCR_CACHE_DIR = os.path.join(CURRENT_DIR, "ilocr_cache")
ILOCR_SAMPLES_DIR = os.path.join(ILOCR_CACHE_DIR, "samples")
ILOCR_METADATA_FILE = os.path.join(ILOCR_CACHE_DIR, "dataset_metadata.json")
ILOCR_CORPUS_FILE = os.path.join(BACKEND_DIR, "corpora", "ilocr_indic_corpus.json")

# Verified dataset endpoints from https://ilocr.iiit.ac.in/dataset/
ILOCR_DATASET_CATALOG: List[Dict[str, Any]] = [
    # --- Printed (Mozhi / Akshara Series) ---
    {"id": 7,  "name": "Mozhi-Hindi",     "language": "Hindi",     "script": "Devanagari", "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/hindi/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/hindi/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/hindi/akshara/train.zip"},
    {"id": 10, "name": "Mozhi-Marathi",   "language": "Marathi",   "script": "Devanagari", "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/marathi/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/marathi/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/marathi/akshara/train.zip"},
    {"id": 3,  "name": "Mozhi-Assamese",  "language": "Assamese",  "script": "Bengali",    "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/assamese/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/assamese/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/assamese/akshara/train.zip"},
    {"id": 4,  "name": "Mozhi-Bengali",   "language": "Bengali",   "script": "Bengali",    "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/bengali/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/bengali/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/bengali/akshara/train.zip"},
    {"id": 5,  "name": "Mozhi-Gujarati",  "language": "Gujarati",  "script": "Gujarati",   "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/gujarati/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/gujarati/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/gujarati/akshara/train.zip"},
    {"id": 6,  "name": "Mozhi-Punjabi",   "language": "Punjabi",   "script": "Gurmukhi",   "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/punjabi/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/punjabi/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/punjabi/akshara/train.zip"},
    {"id": 8,  "name": "Mozhi-Kannada",   "language": "Kannada",   "script": "Kannada",    "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/kannada/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/kannada/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/kannada/akshara/train.zip"},
    {"id": 9,  "name": "Mozhi-Malayalam", "language": "Malayalam", "script": "Malayalam",  "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/malayalam/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/malayalam/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/malayalam/akshara/train.zip"},
    {"id": 11, "name": "Mozhi-Manipuri",  "language": "Manipuri",  "script": "Bengali",    "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/manipuri/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/manipuri/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/manipuri/akshara/train.zip"},
    {"id": 12, "name": "Mozhi-Oriya",     "language": "Oriya",     "script": "Oriya",      "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/oriya/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/oriya/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/oriya/akshara/train.zip"},
    {"id": 15, "name": "Mozhi-Urdu",      "language": "Urdu",      "script": "Arabic/Persian/Urdu", "modality": "Printed",
     "val_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/urdu/akshara/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/urdu/akshara/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/printed/phase-0/v0.5/urdu/akshara/train.zip"},

    # --- Handwritten (IIIT-INDIC-HW-WORDS Series) ---
    {"id": 18, "name": "IIIT-INDIC-HW-WORDS-Hindi",     "language": "Hindi",     "script": "Devanagari", "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/hindi/IIIT-INDIC-HW-WORDS-Devanagari/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/hindi/IIIT-INDIC-HW-WORDS-Devanagari/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/hindi/IIIT-INDIC-HW-WORDS-Devanagari/train.zip"},
    {"id": 2,  "name": "IIIT-INDIC-HW-WORDS-Bengali",   "language": "Bengali",   "script": "Bengali",    "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/bengali/IIIT-INDIC-HW-WORDS-Bengali/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/bengali/IIIT-INDIC-HW-WORDS-Bengali/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/bengali/IIIT-INDIC-HW-WORDS-Bengali/train.zip"},
    {"id": 16, "name": "IIIT-INDIC-HW-WORDS-Gujarati",  "language": "Gujarati",  "script": "Gujarati",   "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/gujarati/IIIT-INDIC-HW-WORDS-Gujarati/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/gujarati/IIIT-INDIC-HW-WORDS-Gujarati/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/gujarati/IIIT-INDIC-HW-WORDS-Gujarati/train.zip"},
    {"id": 17, "name": "IIIT-INDIC-HW-WORDS-Punjabi",   "language": "Punjabi",   "script": "Gurmukhi",   "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/punjabi/IIIT-INDIC-HW-WORDS-Gurumukhi/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/punjabi/IIIT-INDIC-HW-WORDS-Gurumukhi/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/punjabi/IIIT-INDIC-HW-WORDS-Gurumukhi/train.zip"},
    {"id": 19, "name": "IIIT-INDIC-HW-WORDS-Kannada",   "language": "Kannada",   "script": "Kannada",    "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/kannada/IIIT-INDIC-HW-WORDS-Kannada/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/kannada/IIIT-INDIC-HW-WORDS-Kannada/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/kannada/IIIT-INDIC-HW-WORDS-Kannada/train.zip"},
    {"id": 20, "name": "IIIT-INDIC-HW-WORDS-Malayalam", "language": "Malayalam", "script": "Malayalam",  "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/malayalam/IIIT-INDIC-HW-WORDS-Malayalam/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/malayalam/IIIT-INDIC-HW-WORDS-Malayalam/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/malayalam/IIIT-INDIC-HW-WORDS-Malayalam/train.zip"},
    {"id": 21, "name": "IIIT-INDIC-HW-WORDS-Oriya",     "language": "Oriya",     "script": "Oriya",      "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/oriya/IIIT-INDIC-HW-WORDS-Oriya/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/oriya/IIIT-INDIC-HW-WORDS-Oriya/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/oriya/IIIT-INDIC-HW-WORDS-Oriya/train.zip"},
    {"id": 22, "name": "IIIT-INDIC-HW-WORDS-Tamil",     "language": "Tamil",     "script": "Tamil",      "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/tamil/IIIT-INDIC-HW-WORDS-Tamil/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/tamil/IIIT-INDIC-HW-WORDS-Tamil/Test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/tamil/IIIT-INDIC-HW-WORDS-Tamil/Train.zip"},
    {"id": 23, "name": "IIIT-INDIC-HW-WORDS-Telugu",    "language": "Telugu",    "script": "Telugu",     "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/telugu/IIIT-INDIC-HW-WORDS-Telugu/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/telugu/IIIT-INDIC-HW-WORDS-Telugu/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/telugu/IIIT-INDIC-HW-WORDS-Telugu/train.zip"},
    {"id": 24, "name": "IIIT-INDIC-HW-WORDS-Urdu",      "language": "Urdu",      "script": "Arabic/Persian/Urdu", "modality": "Handwritten",
     "val_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/urdu/IIIT-INDIC-HW-WORDS-Urdu/val.zip",
     "test_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/urdu/IIIT-INDIC-HW-WORDS-Urdu/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/urdu/IIIT-INDIC-HW-WORDS-Urdu/train.zip"},

    # --- Scene Text (IndicSTR12 Series) ---
    {"id": 30, "name": "IndicSTR12-Hindi",     "language": "Hindi",     "script": "Devanagari", "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/hindi/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/hindi/IndicSTR12/train.zip"},
    {"id": 33, "name": "IndicSTR12-Marathi",   "language": "Marathi",   "script": "Devanagari", "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/marathi/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/marathi/IndicSTR12/train.zip"},
    {"id": 26, "name": "IndicSTR12-Bengali",   "language": "Bengali",   "script": "Bengali",    "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/bengali/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/bengali/IndicSTR12/train.zip"},
    {"id": 27, "name": "IndicSTR12-Assamese",  "language": "Assamese",  "script": "Bengali",    "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/assamese/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/assamese/IndicSTR12/train.zip"},
    {"id": 28, "name": "IndicSTR12-Gujarati",  "language": "Gujarati",  "script": "Gujarati",   "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/gujarati/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/gujarati/IndicSTR12/train.zip"},
    {"id": 29, "name": "IndicSTR12-Punjabi",   "language": "Punjabi",   "script": "Gurmukhi",   "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/punjabi/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/punjbai/IndicSTR12/train.zip"},
    {"id": 31, "name": "IndicSTR12-Kannada",   "language": "Kannada",   "script": "Kannada",    "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/kannada/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/kannada/IndicSTR12/train.zip"},
    {"id": 32, "name": "IndicSTR12-Malayalam", "language": "Malayalam", "script": "Malayalam",  "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/malayalam/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/malayalam/IndicSTR12/train.zip"},
    {"id": 34, "name": "IndicSTR12-Oriya",     "language": "Oriya",     "script": "Oriya",      "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/oriya/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/oriya/IndicSTR12/train.zip"},
    {"id": 35, "name": "IndicSTR12-Tamil",     "language": "Tamil",     "script": "Tamil",      "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/tamil/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/tamil/IndicSTR12/train.zip"},
    {"id": 36, "name": "IndicSTR12-Telugu",    "language": "Telugu",    "script": "Telugu",     "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/telugu/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/telugu/IndicSTR12/train.zip"},
    {"id": 37, "name": "IndicSTR12-Urdu",      "language": "Urdu",      "script": "Arabic/Persian/Urdu", "modality": "Scene Text",
     "test_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/urdu/IndicSTR12/test.zip",
     "train_url": "https://ilocr.iiit.ac.in/public/scenetext/phase-0/v0.5/urdu/IndicSTR12/train.zip"},
]


def get_ilocr_catalog() -> List[Dict[str, Any]]:
    """Returns the structured catalog of IIIT-H NLTM OCR datasets (https://ilocr.iiit.ac.in/dataset/)."""
    return ILOCR_DATASET_CATALOG


def _reconstruct_sentences_from_word_gt(gt_lines: List[str], max_sentences: int = 80) -> List[str]:
    """
    Groups sequential Mozhi/Akshara word entries like:
      images/0057-0031_2_3_1.jpeg\tसाधारणतः
      images/0057-0031_2_3_2.jpeg\tसम्भव
    by document-line prefix (0057-0031_2_3) into complete multi-word lines/sentences.
    """
    grouped: Dict[str, List[tuple]] = defaultdict(list)
    for line in gt_lines:
        if "\t" not in line:
            continue
        img_rel, word = line.split("\t", 1)
        word = word.strip()
        if not word:
            continue
        base = os.path.splitext(os.path.basename(img_rel))[0]
        parts = base.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            grouped[parts[0]].append((int(parts[1]), word))

    sentences = []
    for _, items in grouped.items():
        if len(items) < 3:
            continue
        items.sort(key=lambda x: x[0])
        sent = " ".join(w for _, w in items)
        sent = re.sub(r"\s+([।॥,.!?])", r"\1", sent).strip()
        if len(sent) >= 6:
            sentences.append(sent)
        if len(sentences) >= max_sentences:
            break
    return sentences


def _parse_gt_and_extract_samples(
    zip_bytes: bytes,
    dataset_entry: Dict[str, Any],
    max_samples: int = 3,
    max_vocab_words: int = 250,
    max_sentences: int = 45,
) -> Dict[str, Any]:
    """Extracts ground-truth text, contiguous sentences, vocabulary, and sample images from an IIIT-H zip."""
    os.makedirs(ILOCR_SAMPLES_DIR, exist_ok=True)
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = zf.namelist()
    gt_files = [n for n in names if n.endswith("_gt.txt") or n.endswith("gt.txt")]

    gt_lines: List[str] = []
    gt_prefix = ""
    if gt_files:
        gt_name = gt_files[0]
        gt_prefix = os.path.dirname(gt_name)
        gt_lines = zf.read(gt_name).decode("utf-8", errors="ignore").splitlines()

    sentences = _reconstruct_sentences_from_word_gt(gt_lines, max_sentences=max_sentences)

    # Collect unique valid tokens for DMD & gap analysis vocabulary
    vocab: List[str] = []
    seen = set()
    sample_records: List[Dict[str, Any]] = []

    for line in gt_lines:
        if "\t" not in line:
            continue
        img_rel, word = line.split("\t", 1)
        word = word.strip()
        if not word or word in {"।", "॥", ".", ",", "-", "_"}:
            continue
        if word not in seen and len(vocab) < max_vocab_words:
            seen.add(word)
            vocab.append(word)

        if len(sample_records) < max_samples and len(word) >= 2:
            candidate_paths = [
                f"{gt_prefix}/{img_rel}".lstrip("/"),
                img_rel,
            ]
            img_zip_path = next((p for p in candidate_paths if p in names), None)
            if img_zip_path:
                ext = os.path.splitext(img_zip_path)[1] or ".jpeg"
                safe_name = f"{dataset_entry['name']}_{len(sample_records) + 1}{ext}"
                out_path = os.path.join(ILOCR_SAMPLES_DIR, safe_name)
                with open(out_path, "wb") as f:
                    f.write(zf.read(img_zip_path))
                sample_records.append({
                    "dataset": dataset_entry["name"],
                    "language": dataset_entry["language"],
                    "script": dataset_entry["script"],
                    "modality": dataset_entry["modality"],
                    "ground_truth": word,
                    "sample_image_path": os.path.relpath(out_path, BACKEND_DIR),
                })

    return {
        "total_gt_entries": len(gt_lines),
        "sentences": sentences,
        "vocab_words": vocab,
        "samples": sample_records,
    }


def sync_ilocr_datasets(
    dataset_names: Optional[List[str]] = None,
    max_datasets: int = 8,
    save_zip_cache: bool = False,
) -> Dict[str, Any]:
    """
    Downloads & integrates datasets from https://ilocr.iiit.ac.in/dataset/.
    By default targets fast lightweight splits across IndicSTR12 Scene Text + Mozhi Printed
    spanning Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Punjabi, and Kannada.
    """
    os.makedirs(ILOCR_CACHE_DIR, exist_ok=True)
    os.makedirs(ILOCR_SAMPLES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(ILOCR_CORPUS_FILE), exist_ok=True)

    default_targets = [
        "Mozhi-Hindi",
        "IndicSTR12-Hindi",
        "IndicSTR12-Marathi",
        "IndicSTR12-Tamil",
        "IndicSTR12-Telugu",
        "IndicSTR12-Bengali",
        "IndicSTR12-Gujarati",
        "IndicSTR12-Punjabi",
        "IndicSTR12-Kannada",
    ]
    targets = set(dataset_names or default_targets)
    selected = [d for d in ILOCR_DATASET_CATALOG if d["name"] in targets][:max_datasets]

    corpus_entries: List[Dict[str, Any]] = []
    # Preserve existing curated entries if present
    existing_ids = set()
    if os.path.exists(ILOCR_CORPUS_FILE):
        try:
            with open(ILOCR_CORPUS_FILE, "r", encoding="utf-8") as f:
                existing = json.load(f)
                if isinstance(existing, list):
                    for e in existing:
                        if e.get("id"):
                            existing_ids.add(e["id"])
                            corpus_entries.append(e)
        except Exception:
            pass

    all_samples: List[Dict[str, Any]] = []
    dataset_summaries: List[Dict[str, Any]] = []
    existing_ds_names = set()
    existing_sample_paths = set()
    if os.path.exists(ILOCR_METADATA_FILE):
        try:
            with open(ILOCR_METADATA_FILE, "r", encoding="utf-8") as f:
                prev_meta = json.load(f)
                for ds_item in prev_meta.get("synced_datasets", []):
                    if ds_item.get("name"):
                        dataset_summaries.append(ds_item)
                        existing_ds_names.add(ds_item["name"])
                for s_item in prev_meta.get("cached_samples", []):
                    sp = s_item.get("sample_image_path")
                    if sp:
                        all_samples.append(s_item)
                        existing_sample_paths.add(sp)
        except Exception:
            pass

    for ds in selected:
        url = ds.get("val_url") or ds.get("test_url") or ds.get("train_url")
        if not url:
            continue
        try:
            print(f"[*] Downloading {ds['name']} ({ds['language']} / {ds['modality']}) from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            zip_bytes = urllib.request.urlopen(req, timeout=45).read()
            if save_zip_cache:
                zip_path = os.path.join(ILOCR_CACHE_DIR, f"{ds['name']}.zip")
                with open(zip_path, "wb") as f:
                    f.write(zip_bytes)

            parsed = _parse_gt_and_extract_samples(zip_bytes, ds)
            for s_item in parsed["samples"]:
                if s_item["sample_image_path"] not in existing_sample_paths:
                    all_samples.append(s_item)
                    existing_sample_paths.add(s_item["sample_image_path"])

            # Add reconstructed contiguous sentences to RAG/DMD corpus
            for s_idx, sent in enumerate(parsed["sentences"]):
                rec_id = f"ilocr_{ds['name'].lower().replace('-', '_')}_s{s_idx + 1}"
                if rec_id not in existing_ids:
                    existing_ids.add(rec_id)
                    corpus_entries.append({
                        "id": rec_id,
                        "lang": ds["language"],
                        "language": ds["language"],
                        "script": ds["script"],
                        "native": sent,
                        "roman": "",
                        "sanskrit": sent if ds["script"] == "Devanagari" else f"{sent} (संस्कृत-समानार्थकम्)",
                        "english": f"IIIT-H NLTM {ds['modality']} OCR line ({ds['name']})",
                        "category": f"IIIT-H ilocr.iiit.ac.in: {ds['name']} ({ds['modality']})",
                    })

            # Add chunked vocabulary lexicon entries so DMD finds authentic target-language words
            chunk_size = 12
            words = parsed["vocab_words"]
            for c_idx in range(0, len(words), chunk_size):
                chunk = " ".join(words[c_idx : c_idx + chunk_size])
                rec_id = f"ilocr_{ds['name'].lower().replace('-', '_')}_v{c_idx // chunk_size + 1}"
                if rec_id not in existing_ids:
                    existing_ids.add(rec_id)
                    corpus_entries.append({
                        "id": rec_id,
                        "lang": ds["language"],
                        "language": ds["language"],
                        "script": ds["script"],
                        "native": chunk,
                        "roman": "",
                        "sanskrit": chunk if ds["script"] == "Devanagari" else chunk,
                        "english": f"IIIT-H NLTM {ds['language']} OCR vocabulary lexicon ({ds['name']})",
                        "category": f"IIIT-H ilocr.iiit.ac.in Lexicon: {ds['name']}",
                    })

            summary_obj = {
                "name": ds["name"],
                "language": ds["language"],
                "modality": ds["modality"],
                "source_url": url,
                "gt_entries_parsed": parsed["total_gt_entries"],
                "sentences_reconstructed": len(parsed["sentences"]),
                "vocab_words_extracted": len(parsed["vocab_words"]),
                "sample_images_cached": len(parsed["samples"]),
            }
            if ds["name"] in existing_ds_names:
                dataset_summaries = [summary_obj if d.get("name") == ds["name"] else d for d in dataset_summaries]
            else:
                dataset_summaries.append(summary_obj)
                existing_ds_names.add(ds["name"])
            print(f"[+] Integrated {ds['name']}: {parsed['total_gt_entries']} GT lines, {len(parsed['sentences'])} sentences, {len(parsed['vocab_words'])} vocab words.")
        except Exception as e:
            print(f"[-] Skipped {ds['name']} due to network/parse error: {e}")

    with open(ILOCR_CORPUS_FILE, "w", encoding="utf-8") as f:
        json.dump(corpus_entries, f, ensure_ascii=False, indent=2)

    meta_payload = {
        "source_portal": "https://ilocr.iiit.ac.in/dataset/",
        "project": "NLTM OCR Datasets (CVIT, IIIT Hyderabad)",
        "catalog_total_datasets": len(ILOCR_DATASET_CATALOG),
        "synced_datasets": dataset_summaries,
        "total_corpus_records": len(corpus_entries),
        "cached_samples": all_samples,
    }
    with open(ILOCR_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, indent=2)

    print(f"[+] Saved IIIT-H NLTM corpus ({len(corpus_entries)} records) to: {ILOCR_CORPUS_FILE}")
    print(f"[+] Saved IIIT-H NLTM metadata & sample index to: {ILOCR_METADATA_FILE}")
    return meta_payload


def get_ilocr_status() -> Dict[str, Any]:
    """Returns metadata about synced IIIT-H ilocr.iiit.ac.in datasets."""
    if os.path.exists(ILOCR_METADATA_FILE):
        try:
            with open(ILOCR_METADATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["status"] = "ACTIVE"
                return data
        except Exception:
            pass
    return {
        "status": "CATALOG_READY",
        "source_portal": "https://ilocr.iiit.ac.in/dataset/",
        "catalog_total_datasets": len(ILOCR_DATASET_CATALOG),
        "synced_datasets": [],
        "cached_samples": [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync and integrate IIIT-H NLTM Indic OCR Datasets (ilocr.iiit.ac.in)")
    parser.add_argument("--sync", action="store_true", help="Download and extract real splits from ilocr.iiit.ac.in")
    parser.add_argument("--datasets", nargs="*", help="Specific dataset names (e.g. Mozhi-Hindi IndicSTR12-Hindi)")
    parser.add_argument("--max", type=int, default=9, help="Maximum number of datasets to sync")
    parser.add_argument("--keep-zips", action="store_true", help="Keep raw .zip archives in ilocr_cache")
    args = parser.parse_args()

    if args.sync or args.datasets:
        sync_ilocr_datasets(dataset_names=args.datasets, max_datasets=args.max, save_zip_cache=args.keep_zips)
    else:
        print(json.dumps(get_ilocr_status(), indent=2, ensure_ascii=False))
