# ml/predict.py – inference helpers
# -----------------------------------------------------------
# * Adds GPU/CPU device handling so both model and tensors live on the
#   same device.
# * Exposes `predict_raw_and_adj` that returns baseline (neutral bucket)
#   and tenure‑adjusted positive probabilities.
# * Keeps `predict()` for 3‑way class labels so upload_view still works.
# -----------------------------------------------------------

from pathlib import Path
from functools import lru_cache

import torch
import pandas as pd
from transformers import AutoTokenizer

from ml.model import DualHeadModel, SENTIMENT_LABELS

MODEL_DIR = Path("models/best_model")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------
# Load model + tokenizer once (cached across Streamlit reruns)
# -----------------------------------------------------------

@lru_cache(maxsize=None)
def load_model():
    """Load tokenizer and DualHeadModel onto the right device."""
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = DualHeadModel()
    mdl.encoder = torch.load(MODEL_DIR / "encoder.pt", map_location=DEVICE)
    mdl.load_state_dict(torch.load(MODEL_DIR / "dual_head.pt", map_location=DEVICE))
    mdl.to(DEVICE).eval()
    return tok, mdl

# -----------------------------------------------------------
# Utility functions
# -----------------------------------------------------------

def tenure_bucketize(days: int) -> int:
    """3‑bucket mapping used during training/inference."""
    return 0 if days < 90 else 1 if days < 365 else 2


def parse_features(raw: str) -> list[str]:
    """Comma‑delimited feature string → list[str] (lower‑case, stripped)."""
    if pd.isna(raw):
        return []
    return [f.strip().lower() for f in raw.split(",") if f.strip()]

# -----------------------------------------------------------
# Core prediction helpers
# -----------------------------------------------------------

def predict(tokenizer, model, texts, buckets):
    """Return 3‑class sentiment label per text (adjusted)."""
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            tenure_bucket=torch.tensor(buckets, device=DEVICE),
        )["sentiment_logits"]
    preds = logits.argmax(dim=-1).tolist()
    return [SENTIMENT_LABELS[p] for p in preds]


def predict_raw_and_adj(tokenizer, model, texts, tenure_bkts, neutral_bkt: int = 1):
    """Return two lists: raw_pos, adj_pos (positive class probabilities).

    * raw_pos : model run with a *neutral* tenure bucket for every review
    * adj_pos : model run with each review's actual tenure bucket
    """
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        # baseline with neutral bucket
        neutral_logits = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            tenure_bucket=torch.full((len(texts),), neutral_bkt, device=DEVICE),
        )["sentiment_logits"].softmax(-1)
        raw_pos = neutral_logits[:, 2].cpu().tolist()

        # tenure‑adjusted run
        adj_logits = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            tenure_bucket=torch.tensor(tenure_bkts, device=DEVICE),
        )["sentiment_logits"].softmax(-1)
        adj_pos = adj_logits[:, 2].cpu().tolist()

    return raw_pos, adj_pos
