"""Compare raw and restored crops using the same causal crop location."""
import argparse

from . import run_autoencoder_001 as restoration
from . import run_local_search_001 as local
from . import run_targeted_004 as previous

bench = local.bench
pilot = bench.pilot
OUT = local.WORK / "autoencoder_crop_001"
MODE = "restored_crop"


def metrics(clips):
    output = local.summarize(clips, 25, (*local.MODES, MODE))
    control = [row for clip in clips for row in clip["searches"]]
    restored = [row for clip in clips for row in clip["extra_searches"][MODE]]
    output[MODE]["crop_search"] = {
        "triggered_frames": len(restored),
        "raw_correct_frames": sum(row["raw_within_20px"] for row in restored),
        "accepted_correct_frames": sum(row["accepted_within_20px"] for row in restored),
        "emitted_crop_frames": sum(row["emitted_crop"] for row in restored),
        "median_added_ms_on_crop_frames": round(float(bench.np.median([
            after["incremental_ms"] - before["incremental_ms"]
            for before, after in zip(control, restored)
        ])), 2) if restored else None,
    }
    return output


def run():
    pilot.choose_device()
    historical = pilot.read_json(local.OUT / "report.json")
    model_path = restoration.ROOT / "denoiser.pt"
    _, weights, _, _ = previous.checkpoint_configs()[0]
    detector_sha = pilot.digest(weights)
    if detector_sha != historical["protocol"]["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint changed")
    denoiser = restoration.Denoiser().cuda()
    denoiser.load_state_dict(bench.torch.load(model_path, map_location="cpu", weights_only=True))
    denoiser.eval()

    def restore(crop):
        return restoration.restore(denoiser, crop)

    sources = [(name, local.WORK / name, record, "full_frame")
               for name, record in historical["batches"].items()]
    reviewed = pilot.read_json(previous.RUN / "holdout_comparison" / "report.json")
    sources.append(("reviewed_match", previous.RUN / "holdout_input", reviewed, previous.MODES[0]))
    report = {"protocol": {
        "detector_sha256": detector_sha, "autoencoder_sha256": pilot.digest(model_path),
        "crop_side_px": local.CROP_SIDE, "crop_imgsz": local.CROP_SIZE, "crop_conf": local.CROP_CONF,
        "shared_crop_policy": "The raw-crop tracker sets the causal anchor and trigger for both crop branches.",
        "scope": "Previously reviewed clips. Restoration changes the crop presented to YOLO only.",
        "timing_scope": "Scene cut check, player and ball inference, crop and restoration, filters and tracking.",
    }, "batches": {}}
    groups = {"previous_clips": [], "prior_reserved_clip": [], "reviewed_match": []}
    people = pilot.YOLO(str(pilot.BASELINE))
    ball = pilot.YOLO(str(weights))
    crop = pilot.YOLO(str(weights))
    for name, root, record, expected_mode in sources:
        expected_hashes = record.get("protocol", record)
        for file, key in (("source_manifest.json", "source_sha256"), ("negative_review.json", "review_sha256")):
            if pilot.digest(root / file) != expected_hashes[key]:
                raise ValueError(f"Evaluation input changed: {name}/{file}")
        group = "prior_reserved_clip" if name == local.HOLDOUT else (
            "reviewed_match" if name == "reviewed_match" else "previous_clips")
        results = {}
        for clip in local.load_data(root)["clips"]:
            if clip["fps"] != 25:
                raise ValueError("Unexpected frame rate")
            sequence = clip["sequence"]
            result = local.evaluate(root, clip, people, ball, crop, {MODE: restore})
            expected = record["clips"][sequence]
            modes = local.MODES if expected_mode == "full_frame" else (expected_mode,)
            for actual_mode, prior_mode in zip(local.MODES, modes):
                if local.signature(result["details"][actual_mode]) != local.signature(expected["details"][prior_mode]):
                    raise ValueError(f"Historical {prior_mode} changed on {sequence}")
            raw_frames = [row["source_frame"] for row in result["searches"]]
            restored_frames = [row["source_frame"] for row in result["extra_searches"][MODE]]
            if raw_frames != restored_frames:
                raise ValueError(f"Crop triggers differ on {sequence}")
            if expected_mode == "full_frame" and raw_frames != [
                    row["source_frame"] for row in expected["searches"]]:
                raise ValueError(f"Historical crop triggers changed on {sequence}")
            result["metrics"] = metrics([result])
            results[sequence] = result
            groups[group].append(result)
            print(sequence, {mode: result["metrics"][mode]["correct"]
                             for mode in (*local.MODES, MODE)}, flush=True)
        report["batches"][name] = {"source_sha256": expected_hashes["source_sha256"],
                                   "review_sha256": expected_hashes["review_sha256"], "clips": results}
    report["summary"] = {name: metrics(clips) for name, clips in groups.items()}
    OUT.mkdir(exist_ok=True)
    pilot.write_json(OUT / "report.json", report)
    for name, result in report["summary"].items():
        print(name, {mode: (result[mode]["correct"], result[mode]["wrong"],
                            result[mode]["false_marks"], result[mode]["p95_vision_ms"])
                     for mode in (*local.MODES, MODE)}, result[MODE]["crop_search"], flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
