"""Fine-tune a two-label DistilBERT and select its epoch on validation data."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, DataCollatorWithPadding, DistilBertForSequenceClassification, set_seed,
)
from transformers.trainer_pt_utils import LengthGroupedSampler

from .evaluate import metrics
from .frozen_data import file_sha256


MODEL_ID = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
BASE_FILES = {
    "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
    "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
LABEL_NAMES = {0: "not_recommended", 1: "recommended"}


@dataclass(frozen=True)
class Settings:
    seed: int = 2026
    max_length: int = 128
    batch_size: int = 16
    epochs: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get_base(checkpoint_dir=None, offline=False):
    if checkpoint_dir is None:
        checkpoint_dir = snapshot_download(
            MODEL_ID, revision=REVISION, allow_patterns=list(BASE_FILES),
            local_files_only=offline,
        )
    base = Path(checkpoint_dir)
    for name, expected in BASE_FILES.items():
        if not (base / name).is_file() or file_sha256(base / name) != expected:
            raise ValueError(f"Missing or different {name}. Use {MODEL_ID} at {REVISION}.")
    return base


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def encode(reviews, tokenizer, max_length):
    """Keep WordPiece IDs and masks unpadded until a batch is assembled."""
    features = []
    for start in range(0, len(reviews), 256):
        rows = reviews[start:start + 256]
        encoded = tokenizer(
            [r.text for r in rows], truncation=True, max_length=max_length,
            padding=False, return_token_type_ids=False, return_attention_mask=True,
        )
        for i, row in enumerate(rows):
            features.append({
                "input_ids": encoded["input_ids"][i],
                "attention_mask": encoded["attention_mask"][i], "labels": row.label,
            })
    return features


def batches(features, tokenizer, settings, *, training=False):
    sampler = None
    if training:
        # Randomize each epoch, grouping similar lengths to limit padding.
        # This sampler visits every training index once, including the last short batch.
        sampler = LengthGroupedSampler(
            batch_size=settings.batch_size, lengths=[len(row["input_ids"]) for row in features],
            generator=torch.Generator().manual_seed(settings.seed),
        )
    return DataLoader(
        features, batch_size=settings.batch_size, sampler=sampler, drop_last=False,
        collate_fn=DataCollatorWithPadding(tokenizer, padding="longest", return_tensors="pt"),
    )


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions = []
    for batch in loader:
        batch.pop("labels")
        logits = model(**batch.to(device)).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    return predictions


def prediction_rows(reviews, predictions):
    return [
        {"record_id": row.record_id, "label": row.label, "distilbert": predicted}
        for row, predicted in zip(reviews, predictions, strict=True)
    ]


def fit_and_select(train, validation, base, out, settings, device):
    """Only these two splits enter training and checkpoint selection."""
    set_seed(settings.seed)
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
    tokenizer.padding_side = tokenizer.truncation_side = "right"
    model = DistilBertForSequenceClassification.from_pretrained(
        base, local_files_only=True, use_safetensors=True, num_labels=2,
        id2label=LABEL_NAMES, label2id={label: i for i, label in LABEL_NAMES.items()},
        attn_implementation="eager",
    ).to(device)
    train_batches = batches(encode(train, tokenizer, settings.max_length), tokenizer, settings, training=True)
    val_features = encode(validation, tokenizer, settings.max_length)
    val_batches = batches(val_features, tokenizer, settings)
    val_labels = [row.label for row in validation]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    history = []
    best = None
    best_predictions = None
    for epoch in range(1, settings.epochs + 1):
        model.train()
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
            optimizer.step()
        guesses = predict(model, val_batches, device)
        row = {"epoch": epoch, **metrics(val_labels, guesses)}
        history.append(row)
        print(f"Epoch {epoch}: validation macro-F1 {row['macro_f1']:.4f}", flush=True)
        if best is None or row["macro_f1"] > best["macro_f1"]:
            best, best_predictions = row, guesses
            model.save_pretrained(out / "model", safe_serialization=True)

    tokenizer.save_pretrained(out / "model")
    save_json(out / "validation_metrics.json", history)
    save_json(out / "validation_predictions.json", prediction_rows(validation, best_predictions))
    selection = {
        "selected_epoch": best["epoch"], "validation_macro_f1": best["macro_f1"],
        "rule": "highest validation macro-F1; earliest epoch wins ties",
        "refit_train_validation": False,
    }
    save_json(out / "selection.json", selection)
    return selection


def evaluate_selected(test, out, settings, device):
    """Reload the frozen model and tokenizer, then score the test set once."""
    directory = out / "model"
    model = DistilBertForSequenceClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, attn_implementation="eager",
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
    features = encode(test, tokenizer, settings.max_length)
    guesses = predict(model, batches(features, tokenizer, settings), device)
    scores = metrics([row.label for row in test], guesses)
    save_json(out / "test_predictions.json", prediction_rows(test, guesses))
    save_json(out / "test_metrics.json", {"distilbert": scores})
    return scores
