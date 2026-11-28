"""Frozen-data checks and an offline integration test using invented reviews."""
import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from run_distilbert import REFERENCE, ROOT, write_comparison
from steam_nlp.data import digest
from steam_nlp.evaluate import metrics
from steam_nlp.frozen_data import Review, load_splits, recover_reviews


class FrozenDataTests(unittest.TestCase):
    def test_source_join_preserves_text_and_manifest_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "raw"
            data.write_text(repr({"user_id": "user", "reviews": [
                {"review": " I CAN’T   recommend it!! ", "recommend": False},
                {"review": "Enjoyable.", "recommend": True},
            ]}), encoding="utf-8")
            entries = [
                {"record_id": "1:1", "split": "train", "label": 1,
                 "user": digest("user"), "text_hash": digest("enjoyable")},
                {"record_id": "1:0", "split": "train", "label": 0,
                 "user": digest("user"), "text_hash": digest("i can't recommend it")},
            ]
            rows = recover_reviews(data, entries)["train"]
            self.assertEqual([r.text for r in rows], ["enjoyable.", "i can't recommend it!!"])
            for changes in [{"label": 0}, {"user": "wrong"}, {"text_hash": "wrong"},
                            {"record_id": "1:9"}]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    recover_reviews(data, [{**entries[0], **changes}, entries[1]])

    def test_every_archived_review_and_group_boundary(self):
        splits, _ = load_splits(ROOT / "australian_user_reviews.json", REFERENCE)
        self.assertEqual({s: len(rows) for s, rows in splits.items()},
                         {"train": 36287, "validation": 4537, "test": 4535})
        rows = [json.loads(line) for line in (REFERENCE / "split_manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len({r["text_hash"] for r in rows}), len(rows))
        users = {}
        for r in rows:
            self.assertEqual(users.setdefault(r["user"], r["split"]), r["split"])
        archived = json.loads((REFERENCE / "test_predictions.json").read_text())
        self.assertEqual([(r.record_id, r.label) for r in splits["test"]],
                         [(r["record_id"], r["label"]) for r in archived])

    def test_comparison_requires_aligned_test_rows(self):
        records = json.loads((REFERENCE / "test_predictions.json").read_text())
        test = [Review(r["record_id"], "", r["label"]) for r in records]
        score = json.loads((REFERENCE / "test_metrics.json").read_text())["majority"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "comparison.csv"
            with self.assertRaisesRegex(ValueError, "ordering"):
                write_comparison(REFERENCE, list(reversed(test)), score, 0.0, dest)
            write_comparison(REFERENCE, test, score, 0.0, dest)
            with dest.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[-1]["model"], "distilbert")
            self.assertEqual(float(rows[-1]["test_macro_f1"]), score["macro_f1"])
            self.assertEqual(int(rows[0]["actual_0_pred_1"]), 548)


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"),
                     "Install requirements-distilbert.txt for the neural integration test.")
class NeuralTests(unittest.TestCase):
    def test_tokenization_training_selection_and_reloaded_predictions(self):
        import torch
        from transformers import (
            AutoTokenizer, DistilBertConfig, DistilBertForMaskedLM,
            DistilBertForSequenceClassification, DistilBertTokenizerFast,
        )
        from steam_nlp.distilbert import Settings, batches, encode, evaluate_selected, fit_and_select, predict

        # A tiny randomly initialized encoder exercises the genuine PyTorch/HF APIs offline.
        # No Steam data, timing measurements, downloads, or reported experimental scores.
        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "run"
            base.mkdir()
            out.mkdir()
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "yes", "no", "play", "again"]
            vocab = base / "vocab.txt"
            vocab.write_text("\n".join(words) + "\n", encoding="utf-8")
            tokenizer = DistilBertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
            tokenizer.save_pretrained(base)
            tiny = DistilBertConfig(vocab_size=len(words), dim=16, hidden_dim=32, n_layers=1,
                                    n_heads=2, max_position_embeddings=32)
            DistilBertForMaskedLM(tiny).save_pretrained(base)
            settings = Settings(batch_size=2, max_length=6)
            dev = torch.device("cpu")
            train = [Review("a", "yes", 1), Review("b", "no " * 12, 0),
                     Review("c", "play again", 1)]
            val = [Review("v1", "no again", 0), Review("v2", "yes play", 1)]
            test = [Review("t1", "no play", 0), Review("t2", "play play", 1)]
            features = encode(train, tokenizer, settings.max_length)
            batch = next(iter(batches(features, tokenizer, settings)))
            self.assertEqual(batch.input_ids.shape, (2, 6))
            self.assertEqual(batch.attention_mask[0].tolist(), [1, 1, 1, 0, 0, 0])
            self.assertEqual(features[1]["input_ids"], [2, 6, 6, 6, 6, 3])
            smaller = next(iter(batches(features[:1], tokenizer, settings)))
            self.assertEqual(smaller.input_ids.shape[1], 3)
            shuffled = batches(features, tokenizer, settings, training=True)
            for _ in range(2):
                self.assertEqual(sorted(shuffled.sampler), [0, 1, 2])
            self.assertFalse(shuffled.drop_last)
            selected = fit_and_select(train, val, base, out, settings, dev)
            history = json.loads((out / "validation_metrics.json").read_text())
            winner = max(history, key=lambda r: r["macro_f1"])
            self.assertEqual(selected["selected_epoch"], winner["epoch"])
            self.assertEqual(selected, json.loads((out / "selection.json").read_text()))
            self.assertFalse((out / "test_predictions.json").exists())
            scores = evaluate_selected(test, out, settings, dev)
            saved = json.loads((out / "test_predictions.json").read_text())
            self.assertEqual([r["record_id"] for r in saved], ["t1", "t2"])
            self.assertEqual(scores, metrics([0, 1], [r["distilbert"] for r in saved]))
            self.assertEqual(json.loads((out / "test_metrics.json").read_text()), {"distilbert": scores})
            restored = DistilBertForSequenceClassification.from_pretrained(
                out / "model", local_files_only=True, attn_implementation="eager",
            )
            tok = AutoTokenizer.from_pretrained(out / "model", local_files_only=True)
            val_guesses = predict(restored, batches(encode(val, tok, 6), tok, settings), dev)
            recorded = json.loads((out / "validation_predictions.json").read_text())
            self.assertEqual(val_guesses, [r["distilbert"] for r in recorded])


if __name__ == "__main__":
    unittest.main()
