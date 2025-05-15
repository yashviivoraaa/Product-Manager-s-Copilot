# ml/train.py – tenure‑aware fine‑tuning with contrastive loss
# -----------------------------------------------------------------
# * Balances tenure buckets so each has equal rows
# * Freezes the DistilBERT encoder (only heads + tenure_emb train)
# * Adds a contrastive loss that pushes CLS embeddings apart when we
#   feed the SAME text with a DIFFERENT tenure bucket.
# * Trains 6 epochs @ higher LR to learn separable tenure vectors.
# -----------------------------------------------------------------
from pathlib import Path
import argparse
import random

import pandas as pd

import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from ml.model import DualHeadModel
from ml.data import load_dataset, add_tenure_bucket

RNG = 42
rating2lbl = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}  # neg/neu/pos

# -----------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------

def balance_buckets(df):
    """Oversample minority tenure buckets so each has same row count."""
    counts = df["tenure_bucket"].value_counts()
    max_n = counts.max()
    dfs = []
    for b, n in counts.items():
        sub = df[df["tenure_bucket"] == b]
        reps = (max_n // n) + 1
        dfs.append(pd.concat([sub] * reps).sample(max_n, random_state=RNG))
    return pd.concat(dfs).reset_index(drop=True)


def split_dataset(df, val_pct=0.1, test_pct=0.1) -> DatasetDict:
    ds = Dataset.from_pandas(df)
    ds = ds.shuffle(seed=RNG)
    test_size = int(len(ds) * test_pct)
    val_size = int(len(ds) * val_pct)
    train_size = len(ds) - val_size - test_size
    return DatasetDict(
        {
            "train": ds.select(range(train_size)),
            "val": ds.select(range(train_size, train_size + val_size)),
            "test": ds.select(range(train_size + val_size, len(ds))),
        }
    )


# -----------------------------------------------------------------
# Custom Trainer with contrastive loss
# -----------------------------------------------------------------
class TenureContrastiveTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        tenure_bkt = inputs.pop("tenure_bucket")
        labels = inputs.pop("labels")

        # forward pass with original bucket
        out_a = model(**inputs, tenure_bucket=tenure_bkt, labels=labels)
        loss_sent = out_a["loss"]  # from DualHeadModel (CE)

        # forward pass with a *different* random bucket per sample
        swap_bkt = tenure_bkt.clone()
        for i in range(len(swap_bkt)):
            choices = [0, 1, 2]
            choices.remove(int(tenure_bkt[i]))
            swap_bkt[i] = random.choice(choices)
        out_b = model(**inputs, tenure_bucket=swap_bkt, labels=None)

        # cosine contrastive loss between CLS embeddings
        emb_a = out_a["cls_emb"]  # (B, H)
        emb_b = out_b["cls_emb"]
        contrast = 1 - F.cosine_similarity(emb_a, emb_b).mean()

        loss = loss_sent + 0.1 * contrast
        return (loss, out_a) if return_outputs else loss


# -----------------------------------------------------------------
# Main training function
# -----------------------------------------------------------------

def train(csv_path: Path, out_dir: Path = Path("models/best_model")):
    import pandas as pd  # local import to avoid global dependency

    # 1. Load & label dataframe
    df = load_dataset(csv_path)
    df = add_tenure_bucket(df)
    df = balance_buckets(df)
    df["labels"] = df["rating"].map(rating2lbl)

    # 2. Build HF DatasetDict
    dsdict = split_dataset(df)
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tok_map(batch):
        enc = tok(
            batch["review_text"], truncation=True, padding="max_length", max_length=128
        )
        enc["labels"] = batch["labels"]
        enc["tenure_bucket"] = batch["tenure_bucket"]
        return enc

    dsdict = dsdict.map(
        tok_map,
        batched=True,
        remove_columns=list(dsdict["train"].column_names),
    )

    collator = DataCollatorWithPadding(tok)

    # 3. Init model & freeze encoder
    model = DualHeadModel()
    for p in model.encoder.parameters():
        p.requires_grad = False

    args = TrainingArguments(
        output_dir="checkpoints",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=1,
        per_device_train_batch_size=8,
        num_train_epochs=6,
        learning_rate=3e-4,
        seed=RNG,
    )

    trainer = TenureContrastiveTrainer(
        model=model,
        args=args,
        train_dataset=dsdict["train"],
        eval_dataset=dsdict["val"],
        data_collator=collator,
    )
    trainer.train()

    # 4. Save artefacts for the app
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_dir)
    torch.save(model.encoder, out_dir / "encoder.pt")
    torch.save(model.state_dict(), out_dir / "dual_head.pt")

    # 5. Simple test-set evaluation
    print("Test metrics:", trainer.evaluate(dsdict["test"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Path to reviews.csv")
    args = parser.parse_args()
    train(Path(args.csv))
