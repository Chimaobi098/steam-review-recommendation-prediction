"""Recover the exact normalized reviews selected by the original experiment."""
import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .data import digest, normalize, tokenize


MANIFEST_SHA256 = "2085f023d275dd2b05a355d2f2425caf114530928c62ddbbc8b8076a1c57e5e2"


@dataclass(frozen=True)
class Review:
    record_id: str
    text: str
    label: int


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_splits(data_path: Path, reference: Path):
    """Verify the source pair, then return each split in saved manifest order."""
    manifest = reference / "split_manifest.jsonl"
    raw_digest = file_sha256(data_path)
    expected_raw = json.loads((reference / "environment.json").read_text())["input_sha256"]
    if raw_digest != expected_raw:
        raise ValueError("The dataset SHA-256 differs from the original reference run.")
    if file_sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("The split manifest differs from the one in the original ZIP.")
    with manifest.open(encoding="utf-8") as stream:
        entries = [json.loads(line) for line in stream]
    return recover_reviews(data_path, entries), {
        "input_sha256": raw_digest, "split_manifest_sha256": MANIFEST_SHA256,
    }


def recover_reviews(data_path: Path, entries):
    # An ID uses the 1-based source line and the 0-based index within its reviews.
    by_id = {row["record_id"]: row for row in entries}
    if len(by_id) != len(entries):
        raise ValueError("Duplicate record ID in the manifest.")
    recovered = {}
    with data_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            bundle = ast.literal_eval(line)
            user_hash = digest(bundle["user_id"])
            for index, raw in enumerate(bundle["reviews"]):
                record_id = f"{line_number}:{index}"
                row = by_id.get(record_id)
                if row is None:
                    continue
                text = normalize(raw["review"])
                text_hash = digest(" ".join(tokenize(text)))
                label = raw["recommend"]
                if (type(label) is not bool or int(label) != row["label"]
                        or user_hash != row["user"] or text_hash != row["text_hash"]):
                    raise ValueError(f"Source and manifest disagree at review {record_id}.")
                recovered[record_id] = Review(record_id, text, int(label))

    splits = {"train": [], "validation": [], "test": []}
    for row in entries:
        record_id = row["record_id"]
        if record_id not in recovered:
            raise ValueError(f"Manifest review {record_id} is missing from the dataset.")
        splits[row["split"]].append(recovered[record_id])
    return splits
