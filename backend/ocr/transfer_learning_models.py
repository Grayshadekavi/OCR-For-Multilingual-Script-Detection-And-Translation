"""
Pretrained Transfer Learning Models for Multi-Script Vision & Multilingual NLP.

Integrates genuine pretrained neural backbones with the existing pipeline:
1. PretrainedScriptRouter:
   - Backbone: ImageNet-1K pretrained ResNet-18 (torchvision.models.resnet18)
   - Transfer strategy: freeze early conv stem (conv1, bn1, layer1, layer2);
     fine-tune layer3, layer4 + multi-script classification head across all
     scripts in VedOCR (Vedic Sanskrit) and IIIT-H NLTM (Assamese, Bengali,
     Devanagari/Hindi/Marathi/Sanskrit, Gujarati, Gurmukhi/Punjabi, Kannada,
     Malayalam, Oriya, Tamil, Telugu, Urdu/Arabic, Latin/English).
2. PretrainedMultilingualNLPTransfer:
   - Backbone: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
     (50+ languages including Indic, Arabic, Hebrew, and Latin scripts)
   - Transfer strategy: freeze embeddings + lower 10 transformer layers (0..9);
     fine-tune top layers (10..11) + 384->256 Cross-Script Sanskrit Projection
     Adapter with symmetric InfoNCE contrastive alignment over VedOCR/Sanskrit 10k
     and IIIT-H NLTM Indic corpora.
"""

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
CHECKPOINTS_DIR = os.path.join(CURRENT_DIR, "checkpoints")

SCRIPT_CLASSES: List[str] = [
    "Devanagari",
    "Bengali",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Gujarati",
    "Gurmukhi",
    "Oriya",
    "Arabic",
    "Latin",
]

# Maps visual script class -> canonical UI/pipeline language label & EasyOCR pack
SCRIPT_TO_PIPELINE_LANG: Dict[str, str] = {
    "Devanagari": "hindi",
    "Bengali": "bengali",
    "Tamil": "tamil",
    "Telugu": "telugu",
    "Kannada": "kannada",
    "Malayalam": "malayalam",
    "Gujarati": "gujarati",
    "Gurmukhi": "punjabi",
    "Oriya": "oriya",
    "Arabic": "urdu",
    "Latin": "english",
}

SCRIPT_TO_DISPLAY_LANG: Dict[str, str] = {
    "Devanagari": "Devanagari Script (Hindi/Sanskrit/Marathi)",
    "Bengali": "Bengali / Assamese (বাংলা / অসমীয়া)",
    "Tamil": "Tamil (தமிழ்)",
    "Telugu": "Telugu (తెలుగు)",
    "Kannada": "Kannada (ಕನ್ನಡ)",
    "Malayalam": "Malayalam (മലയാളം)",
    "Gujarati": "Gujarati (ગુજરાતી)",
    "Gurmukhi": "Punjabi / Gurmukhi (ਪੰਜਾਬੀ)",
    "Oriya": "Oriya / Odia (ଓଡ଼ିଆ)",
    "Arabic": "Urdu / Arabic (اردو / العربية)",
    "Latin": "English / Roman Script",
}

HAS_TORCH = False
HAS_TORCHVISION = False
HAS_TRANSFORMERS = False

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image

    HAS_TORCH = True
except ImportError:
    np = None  # type: ignore
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    Image = None  # type: ignore

if HAS_TORCH:
    try:
        from torchvision import models as tv_models
        from torchvision.models import ResNet18_Weights

        HAS_TORCHVISION = True
    except Exception:
        tv_models = None  # type: ignore
        ResNet18_Weights = None  # type: ignore

    try:
        from transformers import AutoModel, AutoTokenizer

        HAS_TRANSFORMERS = True
    except Exception:
        AutoModel = None  # type: ignore
        AutoTokenizer = None  # type: ignore


def get_best_device():
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if HAS_TORCH and HAS_TORCHVISION:

    class ResNet18ScriptClassifier(nn.Module):
        """Pretrained ImageNet ResNet-18 fine-tuned for multi-script manuscript routing."""

        def __init__(self, num_classes: int = len(SCRIPT_CLASSES), use_pretrained: bool = True):
            super().__init__()
            weights = ResNet18_Weights.DEFAULT if use_pretrained else None
            self.backbone = tv_models.resnet18(weights=weights)
            in_feats = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=0.15),
                nn.Linear(in_feats, 256),
                nn.GELU(),
                nn.Linear(256, num_classes),
            )
            self.freeze_early_layers()

        def freeze_early_layers(self) -> None:
            """Freeze low-level stroke/edge filters; unfreeze deep semantic blocks + head."""
            for name, param in self.backbone.named_parameters():
                if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                    param.requires_grad = False
                else:
                    param.requires_grad = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.backbone(x)


class PretrainedScriptRouter:
    """Inference & loading wrapper around ResNet18ScriptClassifier."""

    DEFAULT_CKPT = os.path.join(CHECKPOINTS_DIR, "resnet18_script_transfer.pt")

    def __init__(self, ckpt_path: Optional[str] = None):
        self.ckpt_path = ckpt_path or self.DEFAULT_CKPT
        self.model = None
        self.device = torch.device("cpu") if HAS_TORCH else None
        self.classes = list(SCRIPT_CLASSES)
        self.loaded = False
        self.validation_accuracy = 0.0
        self._load_if_available()

    def _load_if_available(self) -> None:
        if not (HAS_TORCH and HAS_TORCHVISION) or not os.path.exists(self.ckpt_path):
            return
        try:
            payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
            classes = payload.get("classes", SCRIPT_CLASSES)
            model = ResNet18ScriptClassifier(num_classes=len(classes), use_pretrained=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.eval()
            self.classes = classes
            self.model = model
            self.validation_accuracy = float(payload.get("val_accuracy", 0.0))
            self.loaded = True
        except Exception:
            self.model = None
            self.loaded = False

    @staticmethod
    def preprocess_rgb(rgb_arr: Any) -> Any:
        """Converts [0,1] float RGB/gray array into ImageNet-normalized (1,3,128,128) tensor."""
        arr = np.clip(rgb_arr, 0.0, 1.0)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        u8 = (arr * 255.0).astype(np.uint8)
        pil = Image.fromarray(u8).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        t = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return ((t - mean) / std).unsqueeze(0)

    def predict(self, rgb_arr: Any) -> Optional[Dict[str, Any]]:
        if not self.loaded or self.model is None or not HAS_TORCH:
            return None
        try:
            x = self.preprocess_rgb(rgb_arr)
            with torch.no_grad():
                logits = self.model(x)
                probs = F.softmax(logits, dim=-1)[0]
                top_vals, top_idxs = torch.topk(probs, k=min(3, len(self.classes)))
            top_idx = int(top_idxs[0].item())
            top_script = self.classes[top_idx]
            return {
                "predicted_script": top_script,
                "pipeline_lang": SCRIPT_TO_PIPELINE_LANG.get(top_script, "auto"),
                "display_language": SCRIPT_TO_DISPLAY_LANG.get(top_script, top_script),
                "confidence": round(float(top_vals[0].item()), 4),
                "top_3": [
                    {"script": self.classes[int(i.item())], "prob": round(float(v.item()), 4)}
                    for v, i in zip(top_vals, top_idxs)
                ],
                "model_name": "ResNet18-ImageNet-Transfer-Router",
            }
        except Exception:
            return None


if HAS_TORCH and HAS_TRANSFORMERS:

    class CrossScriptNLPAdapter(nn.Module):
        """
        Transfer-learned projection head on top of paraphrase-multilingual-MiniLM-L12-v2
        for 256-dim L2-normalized Cross-Script & Sanskrit FAISS alignment.
        """

        def __init__(self, in_dim: int = 384, out_dim: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Linear(256, out_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            proj = self.net(x)
            return F.normalize(proj, p=2, dim=-1)


class PretrainedMultilingualNLPTransfer:
    """
    Loads pretrained `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
    + transfer-learned top transformer layers + 256-dim CrossScriptNLPAdapter.
    Only activates if local HF cache + checkpoint are present (zero blocking downloads on server boot).
    """

    MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    DEFAULT_CKPT = os.path.join(CHECKPOINTS_DIR, "nlp_multilingual_transfer.pt")

    def __init__(self, ckpt_path: Optional[str] = None, allow_download: bool = False):
        self.ckpt_path = ckpt_path or self.DEFAULT_CKPT
        self.allow_download = allow_download
        self.tokenizer = None
        self.encoder = None
        self.adapter = None
        self.loaded = False
        self._embed_cache: Dict[str, List[float]] = {}
        self._load_if_ready()

    def _load_if_ready(self) -> None:
        if not (HAS_TORCH and HAS_TRANSFORMERS):
            return
        if not self.allow_download and not os.path.exists(self.ckpt_path):
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID, local_files_only=not self.allow_download)
            self.encoder = AutoModel.from_pretrained(self.MODEL_ID, local_files_only=not self.allow_download)
            self.adapter = CrossScriptNLPAdapter(in_dim=384, out_dim=256)

            if os.path.exists(self.ckpt_path):
                payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
                self.adapter.load_state_dict(payload["adapter_state_dict"], strict=True)
                if "top_layers_state_dict" in payload:
                    for layer_key, state in payload["top_layers_state_dict"].items():
                        idx = int(layer_key.split(".")[-1])
                        self.encoder.encoder.layer[idx].load_state_dict(state, strict=True)

            self.encoder.eval()
            self.adapter.eval()
            self.loaded = True
        except Exception:
            self.tokenizer = None
            self.encoder = None
            self.adapter = None
            self.loaded = False

    @staticmethod
    def _mean_pool(model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        counts = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return summed / counts

    def encode_batch(self, texts: List[str], batch_size: int = 32) -> Optional[List[List[float]]]:
        if not self.loaded or self.encoder is None or self.adapter is None or self.tokenizer is None:
            return None
        if not texts:
            return []
        try:
            results: List[List[float]] = []
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    out = self.encoder(**enc)
                    pooled = self._mean_pool(out, enc["attention_mask"])
                    proj = self.adapter(pooled)
                results.extend(proj.cpu().numpy().tolist())
            return results
        except Exception:
            return None

    def encode_single(self, text: str) -> Optional[List[float]]:
        if text in self._embed_cache:
            return self._embed_cache[text]
        vecs = self.encode_batch([text])
        if vecs and len(vecs) == 1:
            if len(self._embed_cache) < 2048:
                self._embed_cache[text] = vecs[0]
            return vecs[0]
        return None
