"""Train with the reviewed aerial examples and replay the frozen comparisons."""
import argparse
from pathlib import Path

from . import run_airborne_review_001 as airborne
from . import run_targeted_004 as prior

bench, pilot = prior.bench, prior.pilot
BATCH = prior.DATA / "airborne_training_001"
RUN = pilot.WORK / "pilot_005_airborne"
BASELINE = prior.MODES[0]
CANDIDATE = "airborne_candidate"


def frozen_sources():
    sources = []
    for spec in pilot.read_json(airborne.SELECTION)["sources"]:
        root = pilot.WORK / spec["root"]
        for file, key in (("source_manifest.json", "source_sha256"), ("negative_review.json", "review_sha256")):
            if pilot.digest(root / file) != spec[key]:
                raise ValueError(f"Frozen input changed: {root}/{file}")
        clip = next(clip for clip in airborne.load_data(root)["clips"] if clip["sequence"] == spec["sequence"])
        sources.append((root, spec, clip))
    return sources


def train(review):
    selection_sha = pilot.digest(airborne.SELECTION)
    test_hashes = {frame["sha256"] for _, _, clip in frozen_sources() for frame in clip["frames"]}
    prior.train(review, batch_dir=BATCH, run_dir=RUN, extra_holdout_hashes=test_hashes,
                evaluation_selection_sha256=selection_sha)


def configs():
    previous = prior.checkpoint_configs()[0]
    checkpoint = pilot.read_json(RUN / "trained_checkpoint.json")
    path = RUN / checkpoint["checkpoint"]
    if pilot.digest(path) != checkpoint["sha256"]:
        raise ValueError("Candidate checkpoint changed")
    return [previous, (CANDIDATE, path, 0, 960)]


def summarize(rows, group):
    score = {"frames": len(rows)}
    if group == "aerial_positive":
        score.update({key: sum(row[key] for row in rows)
                      for key in ("nearby_detection", "top_correct", "nearby_after_filters", "correct_track")})
    else:
        score.update(raw_marks=sum(row["top_raw"] is not None for row in rows),
                     false_track_marks=sum(row["track"] is not None for row in rows))
    return score


def compare():
    pilot.choose_device()
    experiment = pilot.read_json(RUN / "experiment.json")
    if pilot.digest(airborne.SELECTION) != experiment["evaluation_selection_sha256"]:
        raise ValueError("Aerial evaluation selection changed after training")
    frozen = frozen_sources()
    old = pilot.read_json(airborne.ROOT / "report.json")
    candidates = configs()
    if pilot.digest(candidates[0][1]) != old["detector_sha256"]:
        raise ValueError("Baseline checkpoint changed")
    people = pilot.YOLO(str(pilot.BASELINE))
    clips = {}
    aggregates = {}
    for name, weight, cls, size in candidates:
        model = pilot.YOLO(str(weight))
        groups = {"aerial_positive": [], "absence_control": []}
        for root, spec, clip in frozen:
            seq, group = spec["sequence"], spec["group"]
            rows = airborne.evaluate(clip, spec, root, model, people, cls, size)
            if name == BASELINE and old["clips"][seq]["details"] != [
                    {k: list(v) if isinstance(v, tuple) else v for k,v in row.items()} for row in rows]:
                raise ValueError(f"Frozen baseline changed on {seq}")
            groups[group].extend(rows)
            clips.setdefault(seq, {})[name] = {"metrics": summarize(rows, group), "details": rows}
        aggregates[name] = {group: summarize(rows, group) for group, rows in groups.items()}
        print(name, aggregates[name], flush=True)

    source = prior.RUN / "holdout_input"
    reviewed = pilot.read_json(prior.RUN / "holdout_comparison" / "report.json")
    for file, key in (("source_manifest.json", "source_sha256"), ("negative_review.json", "review_sha256")):
        if pilot.digest(source / file) != reviewed["protocol"][key]:
            raise ValueError(f"Reviewed sequence changed: {file}")
    output = RUN / "reviewed_match_comparison"
    bench.run(source, output, candidates)
    result = pilot.read_json(output / "report.json")
    for seq, clip in result["clips"].items():
        keys = ("source_frame", "state", "x", "y", "visibility")
        expected = reviewed["clips"][seq]["details"][BASELINE]
        actual = clip["details"][BASELINE]
        if any([r[key] for r in actual] != [r[key] for r in expected] for key in keys):
            raise ValueError("Baseline track on the reviewed match changed")
    before, after = (aggregates[name] for name, *_ in candidates)
    reviewed_before, reviewed_after = (result["models"][name] for name, *_ in candidates)
    passed = (after["aerial_positive"]["correct_track"] > before["aerial_positive"]["correct_track"]
              and after["absence_control"]["false_track_marks"] <= before["absence_control"]["false_track_marks"]
              and reviewed_after["correct"] >= reviewed_before["correct"]
              and reviewed_after["wrong"] <= reviewed_before["wrong"])
    pilot.write_json(RUN / "comparison.json", {
        "selection_sha256": experiment["evaluation_selection_sha256"],
        "scope": "Frozen 15 aerial frames and 58 absence controls, plus the previously reviewed challenge sequence.",
        "models": aggregates, "clips": clips, "reviewed_match": result["models"],
        "passes_comparison": passed,
    })
    print("Passes comparison:", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    training = stages.add_parser("train")
    training.add_argument("--review", type=Path, required=True)
    stages.add_parser("evaluate")
    options = parser.parse_args()
    if options.stage == "train":
        train(options.review)
    else:
        compare()
