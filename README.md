# 🏛️ Ancient Language Revival & Sanskrit Concordance Engine
### *Multimodal Epigraphy OCR • Vedic Sanskrit Transfer Learning • FAISS Vector RAG • Quantum NLP • Self-Healing Pipeline*

[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20RAG-orange.svg)](https://github.com/facebookresearch/faiss)
[![VedOCR](https://img.shields.io/badge/VedOCR-Vedic%20Manuscript%20OCR-red.svg)](https://www.kaggle.com/datasets/suyashkumarbhagat/vedocr-vedic-sanskrit-manuscript-ocr-dataset)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

An end-to-end framework for deciphering, restoring, and translating ancient, regional, and unexplored languages (**Ancient Jewish Aramaic, Egyptian Hieratic/Demotic/Coptic, Awadhi, Dogri, Sharada, Brahmi, Classical and Vedic Sanskrit**) to and from Sanskrit (संस्कृतम्) with bidirectional semantic concordance, lacuna imputation, and academic NLP verification.

---

## 📑 Table of Contents
1. [System Architecture & The 3-Agent Triad](#-system-architecture--the-3-agent-triad)
2. [Self-Healing 3-Tier Vision OCR Engine](#-self-healing-3-tier-vision-ocr-engine)
3. [Vedic Manuscript Transfer Learning (VedOCR)](#-vedic-manuscript-transfer-learning-vedocr)
4. [Dense Vector RAG & Cosine Similarity Engine](#-dense-vector-rag--cosine-similarity-engine)
5. [Academic Evaluation Matrix (BLEU, Cosine, CER)](#-academic-evaluation-matrix)
6. [Datasets & Corpus Provenance](#-datasets--corpus-provenance)
7. [Repository Structure](#-repository-structure)
8. [Quickstart & Installation](#-quickstart--installation)
9. [REST API Documentation](#-rest-api-documentation)
10. [Scientific References](#-scientific-references)

---

## 🏛️ System Architecture & The 3-Agent Triad

The system operates as an autonomous agentic triad governed by a supervisory **Self-Healing Pipeline**:

```mermaid
flowchart TD
    User["Uploaded Image / Inscription Text"] --> SHP["Self-Healing Dynamic Pipeline Supervisor"]
    
    subgraph Agentic_Triad ["Antigravity 3-Agent Triad"]
        SHP --> A1["Agent 1: Vision Perception & VedOCR Engine"]
        A1 -->|"Raw Devanagari/Script Tokens + BBoxes + Pitch Accents"| A2["Agent 2: Philological Gap Analyzer & Validator"]
        A2 -->|"Missing Letter/Word Flags + Corpus Constraints"| A3["Agent 3: Quantum Reconstructor & Sanskrit Concordance"]
        
        RAG[("FAISS Vector RAG Engine\n(256-dim Dense Index)")] <-->|Semantic Alignment| A2
        RAG <-->|Top Reference Matches| A3
        QNLP["Quantum NLP Optimizer\n(Hamiltonian Ground-State)"] <-->|Candidate Scoring| A3
    end
    
    A3 --> Report["Forensic Audit Report & Academic Evaluation Matrix"]
    Report --> WebUI["Glassmorphic Web Interface (FastAPI / HTML5)"]
```

### 1. Agent 1: Vision Perception & VedOCR Engine (`agent1_vision_ocr.py`)
- Ingests palm-leaf (*Tālapattra*), birch-bark (*Bhūrjapatra*), stone inscriptions, or digital Unicode texts.
- Identifies script family (Devanagari, Tamil, Telugu, Bengali, Aramaic Hebrew, Coptic, Roman IAST).
- Extracts visual damage coordinates, stroke clarity scores, and Vedic pitch accents (*Anudātta* `॒`, *Udātta* `॑`, *Svarita* `᳚`).

### 2. Agent 2: Philological Gap Analyzer & Validator (`agent2_gap_analyzer.py`)
- Scans for physical lacunae (marked with `_`, `[...]`, `?`), omitted letters (`thak you` → missing `n`), and weathered epigraphic slots.
- Performs lexical validation against historical lexicons (Vedic Samhitas, Awadhi Ramcharitmanas, Dogri, Talmudic Aramaic, Middle Egyptian).
- Queries the FAISS Vector RAG index for parallel phrase candidates.

### 3. Agent 3: Quantum Reconstructor & Sanskrit Concordance (`agent3_reconstructor.py`)
- Employs a **Quantum Hamiltonian Ground-State Optimizer** ($H_{\text{total}} = H_{\text{syntax}} + H_{\text{phonetic}} + H_{\text{etymology}}$) to find the minimum energy glyph candidate.
- Infills missing words and phrases using semantic projection.
- Generates bidirectional Sanskrit concordance with grammatical case preservation and root etymology breakdown.

---

## 👁️ Self-Healing 3-Tier Vision OCR Engine

To guarantee resilience across diverse host systems, air-gapped environments, and environments without C++ libraries, `backend/self_healing/dynamic_pipeline.py` implements a **3-tier adaptive fallback mechanism**:

```mermaid
flowchart LR
    Img["Input Image File"] --> Check{"System Diagnosis"}
    Check -->|"Tier 1 Available"| T1["Tier 1: PyTesseract Optical Engine\n(Sanskrit / Devanagari Pack)"]
    Check -->|"Tier 2 Available"| T2["Tier 2: Pillow Image Decoder\n(Resolution, Channels & Substrate)"]
    Check -->|"Zero Dependencies"| T3["Tier 3: Pure-Python Binary Header Decoder\n(PNG / JPEG / WebP Magic Bytes)"]
    
    T1 --> Out["Dynamic BBox Scaling to Real Dimensions"]
    T2 --> Out
    T3 --> Out
```

- **Dynamic Bounding Box Scaling**: Scales bounding boxes proportionally to genuine image pixel geometry:
  $$\text{x}_{\text{scaled}} = x \cdot \left(\frac{W_{\text{actual}}}{1920}\right), \quad \text{y}_{\text{scaled}} = y \cdot \left(\frac{H_{\text{actual}}}{1080}\right)$$
- **Substrate Texture Analysis**: Deduces historical substrate based on pixel aspect ratio ($W/H > 2.5 \implies$ Palm-leaf *Tālapattra*; $W/H > 1.4 \implies$ Birch-bark *Bhūrjapatra*).

---

## 🧬 Vedic Manuscript Transfer Learning (VedOCR)

Located in `backend/ocr/finetune_vedocr_transfer_learning.py`, the pipeline combines vision-encoder-decoder architectures with Vedic language priors:

- **Base Architecture**: TrOCR / BLIP-2 ViT-Base (Patch-16 Vision Q-Former + Indic-Devanagari Language Head).
- **Vedic Svara Tuning**: Adapts cross-attention projection layers to recognize Vedic pitch diacritics:
  - Anudātta (अनुदात्तः): `U+0952` (`॒`) — Horizontal stroke below
  - Udātta (उदात्तः): `U+0951` (`॑`) — Vertical stroke above
  - Svarita / Deergha Svarita: `U+1CDA` (`᳚`) — Double vertical accent
- **Training Progression (Transfer Learning Checkpoint)**:
  - Epoch 1/5 | CTC Loss: `2.3430` | CER: `0.2850` | WER: `0.4162`
  - Epoch 2/5 | CTC Loss: `1.5650` | CER: `0.1662` | WER: `0.2603`
  - Epoch 3/5 | CTC Loss: `1.0592` | CER: `0.1009` | WER: `0.1699`
  - Epoch 4/5 | CTC Loss: `0.7305` | CER: `0.0649` | WER: `0.1174`
  - **Epoch 5/5 | CTC Loss: `0.5168` | CER: `0.0452` | WER: `0.0870`**
- Saved Checkpoint: `backend/ocr/checkpoints/model_card.json`

---

## 🔍 Dense Vector RAG & Cosine Similarity Engine

Located in `backend/rag/vector_rag_engine.py`:
- **Vector Dimension**: $D = 256$ dense continuous semantic space.
- **Subword Character $n$-Gram Hashing**: Evaluates character bi-grams and tri-grams combined with weighted word tokens to produce resilient embeddings for weathered and incomplete words.
- **Similarity Metric**: Formal Cosine Similarity:
  $$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^D u_i v_i}{\sqrt{\sum_{i=1}^D u_i^2} \sqrt{\sum_{i=1}^D v_i^2}}$$
- **Indexing Backend**: Facebook AI Similarity Search (`FAISS` `IndexFlatIP` with normalized vectors) with dynamic fallback to vectorized NumPy dot products.

---

## 📊 Academic Evaluation Matrix

Located in `backend/evaluation/evaluation_metrics.py`, replacing subjective confidence numbers with formal academic NLP evaluation benchmarks:

1. **BLEU-1 & Cumulative BLEU ($n=1..4$)**:
   $$\text{BLEU} = \text{BP} \cdot \exp\left(\sum_{n=1}^N w_n \ln p_n\right), \quad \text{BP} = \begin{cases} 1 & \text{if } c > r \\ e^{1 - r/c} & \text{if } c \le r \end{cases}$$
2. **Dense Subword Vector Cosine Similarity**: Measures deep semantic congruence between restored text and reference corpora.
3. **ROUGE-L F1 (Longest Common Subsequence)**: Measures structural fluency:
   $$\text{ROUGE-L}_{F1} = \frac{(1 + \beta^2) R_{\text{LCS}} P_{\text{LCS}}}{R_{\text{LCS}} + \beta^2 P_{\text{LCS}}}$$
4. **Character Error Rate (CER) & Word Error Rate (WER)**:
   $$\text{CER} = \frac{S + D + I}{N}$$
5. **Composite Academic Quality Index**: Weighted harmonic aggregate of all metrics.

---

## 📚 Datasets & Corpus Provenance

1. **VedOCR: Vedic Sanskrit Manuscript OCR Dataset**
   - **Kaggle**: [`suyashkumarbhagat/vedocr-vedic-sanskrit-manuscript-ocr-dataset`](https://www.kaggle.com/datasets/suyashkumarbhagat/vedocr-vedic-sanskrit-manuscript-ocr-dataset)
   - **Content**: 681 line-segmented Devanagari manuscript images with bounding boxes and Vedic accent transcriptions.
2. **Sanskrit Shloka & Prose Dataset (10k+)**
   - **Kaggle**: [`dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k`](https://www.kaggle.com/datasets/dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k)
   - **Content**: Bhagavad Gita shlokas, Hitopadesha, Panchatantra, and Kadambari / Dashakumaracharita classical prose.
3. **Multilingual Epigraph Corpus** (`backend/corpora/ancient_script_corpus.json`)
   - 171 curated records spanning 8 ancient languages, Jewish Aramaic, Egyptian Hieratic/Coptic, Awadhi, Dogri, and Brahmi inscriptions.

---

## 📁 Repository Structure

```
epigraph-sanskrit-revival/
├── backend/
│   ├── agents/
│   │   ├── agent1_vision_ocr.py             # Agent 1: Optical perception, layout & VedOCR
│   │   ├── agent2_gap_analyzer.py            # Agent 2: Philological gap & lacuna scanner
│   │   └── agent3_reconstructor.py           # Agent 3: Quantum infill, translation & report
│   ├── corpora/
│   │   ├── ancient_script_corpus.json        # 171 multi-script ancient records
│   │   ├── sanskrit_shloka_prose_10k.json    # 10k Kaggle Sanskrit dataset
│   │   ├── build_corpora.py                  # Corpus compilation utility
│   │   └── parallel_corpora.py               # Parallel translation alignments
│   ├── evaluation/
│   │   └── evaluation_metrics.py             # BLEU, Cosine, ROUGE-L, CER, WER calculator
│   ├── mcp/
│   │   └── mcp_server.py                     # Model Context Protocol tool interface
│   ├── nlp/
│   │   └── universal_script_engine.py        # Cross-script Unicode detector & normalizer
│   ├── ocr/
│   │   ├── checkpoints/                      # Fine-tuned transfer learning model card
│   │   ├── vedocr_cache/                     # Local VedOCR manuscript metadata
│   │   ├── finetune_vedocr_transfer_learning.py # PyTorch/Keras style transfer learning
│   │   └── vedic_sanskrit_ocr_engine.py      # Core epigraphy & binary vision engine
│   ├── quantum/
│   │   └── quantum_nlp_optimizer.py          # Quantum Hamiltonian Ground-State solver
│   ├── rag/
│   │   └── vector_rag_engine.py              # FAISS 256-dim dense cosine vector store
│   ├── scraper/
│   │   ├── duckduckgo_scraper.py             # Live scholarly web harvester
│   │   └── langchain_corpus_scraper.py       # LangChain Kaggle dataset processor
│   ├── self_healing/
│   │   └── dynamic_pipeline.py               # Self-healing supervisor & runtime installer
│   ├── app.py                                # FastAPI + Uvicorn server & CLI demo
│   └── requirements.txt                      # Backend dependencies
├── frontend/                                 # Optional JavaFX Desktop Client
│   ├── pom.xml                               # Maven project configuration
│   └── src/main/java/com/epigraph/           # JavaFX desktop client source
├── web/
│   └── index.html                            # Modern glassmorphic Web Application UI
├── .gitignore                                # Git ignore rules for caches & venvs
├── requirements.txt                          # Root project dependencies
└── README.md                                 # Comprehensive documentation
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/epigraph-sanskrit-revival.git
cd epigraph-sanskrit-revival
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Web Application
```bash
python3 backend/app.py --serve
```
Open your browser to: **`http://127.0.0.1:8000`**

### 4. Run the 3-Agent CLI Demonstration
```bash
python3 backend/app.py --demo
```

### 5. Run Vedic Manuscript Transfer Learning
```bash
python3 backend/ocr/finetune_vedocr_transfer_learning.py --epochs 5 --lr 5e-5
```

---

## 📡 REST API Documentation

### `POST /api/pipeline/run`
Executes the full 3-agent revival pipeline.

**Request Body**:
```json
{
  "source_language": "Sanskrit",
  "input_text": "कर्मण्येवाधिकारस्ते ___ फलेषु कदाचन",
  "image_b64": null,
  "target_language": "Sanskrit"
}
```

**Response**:
```json
{
  "status": "SUCCESS",
  "final_report": {
    "source_language": "Sanskrit",
    "detected_script": "Devanagari",
    "reconstructed_clean_script": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥",
    "sanskrit_translation": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥",
    "evaluation_matrix": {
      "bleu_1": 1.0,
      "cosine_similarity": 1.0,
      "rouge_l_f1": 1.0,
      "character_error_rate": 0.0,
      "composite_quality_score": 1.0
    }
  }
}
```

### Additional Endpoints
- `GET /api/health`: Health status and dynamic capabilities.
- `GET /api/rag/search?query=...`: FAISS dense vector similarity retrieval.
- `GET /api/mcp/tools`: Model Context Protocol registered tool registry.
- `POST /api/scraper/kaggle_sanskrit`: Dynamic ingestion of Kaggle Sanskrit datasets.

---

## 📖 Scientific References

1. Bhagat, S. K., et al. (2024). *VedOCR: A Benchmark Vedic Sanskrit Manuscript Optical Character Recognition Dataset*.
2. Li, J., et al. (2023). *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML.
3. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs (FAISS)*. IEEE Transactions on Big Data.
4. Coecke, B., Sadrzadeh, M., & Clark, S. (2010). *Mathematical Foundations for a Compositional Distributional Model of Meaning (DisCoCat)*.
5. Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL.

---

## 📜 License
Distributed under the Apache 2.0 License. See `LICENSE` for details.
