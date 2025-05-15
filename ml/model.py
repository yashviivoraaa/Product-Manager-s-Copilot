import torch
import torch.nn.functional as F
from transformers import AutoModel

ASPECT_LABELS    = ["O", "B-ASPECT", "I-ASPECT"]
SENTIMENT_LABELS = ["negative", "neutral", "positive"]
TENURE_BUCKETS   = 3


class DualHeadModel(torch.nn.Module):
    def __init__(self, base: str = "distilbert-base-uncased"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.tenure_emb     = torch.nn.Embedding(TENURE_BUCKETS, h)
        self.aspect_head    = torch.nn.Linear(h, len(ASPECT_LABELS))
        self.sentiment_head = torch.nn.Linear(h, len(SENTIMENT_LABELS))

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        tenure_bucket=None,   # may be None at inference
        labels=None,          # 0-neg, 1-neu, 2-pos
        **kwargs,
    ):
        x = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state                       # (B, L, H)

        if tenure_bucket is not None:
            x[:, 0, :] += self.tenure_emb(tenure_bucket)

        aspect_logits = self.aspect_head(x)           # (B, L, C1)
        sent_logits   = self.sentiment_head(x[:, 0, :])  # (B, C2)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(sent_logits, labels)

        return {
            "loss": loss,
            "aspect_logits": aspect_logits,
            "sentiment_logits": sent_logits,
            "cls_emb": x[:, 0, :],
        }
