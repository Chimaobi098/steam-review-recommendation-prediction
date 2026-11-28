#!/usr/bin/env python3
"""Fine-tune DistilBERT using the completed Steam project's frozen split."""
import argparse
import csv
import json
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from steam_nlp.frozen_data import load_splits


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results"


def write_comparison(reference, test, neural_scores, neural_val_f1, destination):
    """Join measured scores only after checking test IDs, labels, and their order."""
    classic_predictions = json.loads((reference / "test_predictions.json").read_text())
    if ([(r["record_id"], r["label"]) for r in classic_predictions]
            != [(r.record_id, r.label) for r in test]):
        raise ValueError("The reference predictions use different test rows or ordering.")
    scores = json.loads((reference / "test_metrics.json").read_text())
    candidates = json.loads((reference / "validation_metrics.json").read_text())
    val_f1 = {name: max(row["macro_f1"] for row in candidates if row["model"] == name)
              for name in scores}
    scores["distilbert"] = neural_scores
    val_f1["distilbert"] = neural_val_f1
    result = []
    for name, report in scores.items():
        row = {"model": name, "validation_macro_f1": val_f1[name],
               "test_macro_f1": report["macro_f1"], "test_accuracy": report["accuracy"]}
        for label in ("not_recommended", "recommended"):
            for metric in ("precision", "recall", "f1-score", "support"):
                row[f"{label}_{metric}"] = report["per_class"][label][metric]
        (true_negative, false_positive), (false_negative, true_positive) = report["confusion_matrix"]
        row.update(actual_0_pred_0=true_negative, actual_0_pred_1=false_positive,
                   actual_1_pred_0=false_negative, actual_1_pred_1=true_positive)
        result.append(row)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "australian_user_reviews.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results_distilbert_run",
                        help="New output directory for this run.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Local copy of the pinned base checkpoint.")
    parser.add_argument("--offline", action="store_true", help="Use only an already cached checkpoint.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--check-data", action="store_true", help="Verify all frozen reviews and exit.")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.check_data and (out.exists() or REFERENCE in out.parents):
        parser.error("Please choose a new output directory outside the archived results.")
    splits, hashes = load_splits(args.data, REFERENCE)
    counts = {name: len(rows) for name, rows in splits.items()}
    print("Verified frozen reviews:", counts, flush=True)
    if args.check_data:
        return

    # Classic-only environments can run the data check without installing PyTorch.
    from steam_nlp.distilbert import (
        BASE_FILES, LABEL_NAMES, MODEL_ID, REVISION, Settings, choose_device,
        evaluate_selected, fit_and_select, get_base, save_json,
    )
    settings = Settings()
    device = choose_device(args.device)
    base = get_base(args.checkpoint_dir, args.offline)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the run together so a failed or concurrent run cannot mix artifacts.
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as staging:
        work = Path(staging)
        save_json(work / "config.json", {
            **asdict(settings), "checkpoint": MODEL_ID, "revision": REVISION,
            "label_mapping": LABEL_NAMES, "split_sizes": counts, "training_subsample": None,
            "optimizer": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8,
            "learning_rate_schedule": "constant", "class_weights": None,
            "threshold": "argmax of two logits", "attention_implementation": "eager",
            "truncation": "right, including special tokens in max_length",
            "padding": "right to longest sequence in each batch",
            "training_order": "seeded length-grouped permutation per epoch, drop_last=False",
            "selection": "maximum validation macro-F1, earliest epoch on a tie",
            "prior_test_access": "Traditional-model test results were seen before this extension.",
        })
        packages = ["torch", "transformers", "huggingface-hub", "tokenizers", "safetensors",
                    "numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"]
        save_json(work / "environment.json", {
            **hashes, "pretrained_file_sha256": BASE_FILES, "python": platform.python_version(),
            "os": platform.system(), "device": str(device),
            "packages": {name: version(name) for name in packages},
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        })
        print(f"Fine-tuning {MODEL_ID} on {device}", flush=True)
        selected = fit_and_select(splits["train"], splits["validation"], base, work, settings, device)
        scores = evaluate_selected(splits["test"], work, settings, device)
        write_comparison(REFERENCE, splits["test"], scores, selected["validation_macro_f1"],
                         work / "comparison.csv")
        work.rename(out)
    print(f"Selected epoch {selected['selected_epoch']}. Test macro-F1 {scores['macro_f1']:.4f}, "
          f"accuracy {scores['accuracy']:.4f}. Outputs in {out}")


if __name__ == "__main__":
    main()
