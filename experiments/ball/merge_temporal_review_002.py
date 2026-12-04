"""Merge a temporal training spot review with existing provider annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from vision.ball_dataset import validate_review
from . import prepare_temporal_ball_002 as batch


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(review_path):
    review_manifest = batch.REVIEW / "manifest.json"
    source_manifest = batch.DATA / "manifest.json"
    sample = load(review_manifest)
    review = load(review_path)
    validate_review(sample, review)
    source = load(source_manifest)
    frames = {row["id"]: row for clip in source["clips"] for row in clip["frames"]}
    if len(frames) != sum(len(clip["frames"]) for clip in source["clips"]):
        raise ValueError("Duplicate frame ID")
    for row in sample["frames"]:
        original = frames.get(row["id"])
        if (
            original is None or row["sha256"] != original["sha256"]
            or row["reference_bbox"] != original["bbox"]
            or row["source_frame"] != original["source_frame"]
            or (row["width"], row["height"]) != (original["width"], original["height"])
        ):
            raise ValueError(f"Review frame differs from the training source: {row['id']}")

    counts = Counter()
    for clip in source["clips"]:
        if clip["split"] != "train":
            raise ValueError("Expected a training-only manifest")
        for row in clip["frames"]:
            if digest(batch.DATA / row["image"]) != row["sha256"]:
                raise ValueError(f"Training image changed: {row['id']}")
            entry = review["annotations"].get(row["id"])
            if entry and entry["status"] != "pending":
                row["visibility"] = entry["status"]
                row["bbox"] = entry.get("bbox") if entry["status"] == "visible" else None
                row["label_source"] = "manual_review"
            else:
                row["label_source"] = "provider" if row["visibility"] == "visible" else "uncertain"
            counts[row["visibility"]] += 1

    source["label_merge"] = {
        "source_manifest_sha256": digest(source_manifest),
        "review_batch_manifest_sha256": digest(review_manifest),
        "review_sha256": digest(review_path),
        "review_batch_id": sample["batch_id"],
        "policy": "Manual decisions override provider labels. Unreviewed provider boxes are kept. "
                  "A gap without a manual absence decision remains uncertain.",
        "counts": dict(counts),
    }
    output = batch.DATA / "reviewed_manifest.json"
    contents = json.dumps(source, ensure_ascii=False, indent=2)
    if output.exists():
        if load(output) != source:
            raise FileExistsError(output)
    else:
        with output.open("x", encoding="utf-8") as handle:
            handle.write(contents)
    print(output)
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    merge(parser.parse_args().review)
