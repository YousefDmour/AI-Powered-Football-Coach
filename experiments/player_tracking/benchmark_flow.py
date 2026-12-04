"""Evaluate causal optical-flow ID reassociation on unchanged measured boxes.

The saved baseline detections are the entire input. Ground truth is used only
by the scoring stage after reassociation. This experiment never promotes an
algorithm or writes production defaults.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.ball import run_ball_pilot as p
from experiments.player_tracking.score_candidates import references
from vision.evaluate_tracking import evaluate as sparse_evaluate
from vision.player_tracking_metrics import evaluate
from vision.team_colors import StableTeamSmoother
from vision.track_players import summarize

ROOT = p.ROOT / "outputs/vision/player_tracking_015"


def reassign(directory, output):
    """Copy baseline rows, changing only identity and its causal team vote.

    Returns ``(dataframe, summary)``. Processing includes every frame, including
    frames without detections, so age limits and optical-flow state stay causal.
    """
    # Defer this import so reference scoring and CLI help remain inspectable
    # while the experimental tracker is under development.
    from vision.player_flow import FlowPlayerTracker

    directory, output = Path(directory).resolve(), Path(output).resolve()
    if directory == output:
        raise ValueError("Reassociation output must differ from its baseline")
    native_path = directory / "tracks.csv"
    native = pd.read_csv(native_path)
    original_summary = p.read_json(directory / "summary.json")
    source = Path(original_summary["source"])
    if p.digest(source) != original_summary["source_sha256"]:
        raise ValueError("Saved baseline source hash does not match the video")
    start = int(original_summary["source_start_frame"])
    count = int(original_summary["processed_frames"])
    fps = float(original_summary["source_fps"])
    if start < 0 or count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid baseline frame range or FPS")
    required = {"source_frame", "track_id", "team", "raw_team", "x1", "y1", "x2", "y2"}
    if not required.issubset(native.columns):
        raise ValueError(f"Missing baseline columns: {sorted(required-set(native.columns))}")
    frame_values = native["source_frame"].to_numpy(dtype=float)
    if (not np.isfinite(frame_values).all() or (frame_values != np.floor(frame_values)).any()
            or (frame_values < start).any() or (frame_values >= start+count).any()
            or (np.diff(frame_values) < 0).any()):
        raise ValueError("Baseline rows must be ordered inside the processed source range")
    cuts = {int(n) for n in original_summary["scene_cuts"]}
    if any(n < start or n >= start+count for n in cuts):
        raise ValueError("A saved scene cut is outside the processed range")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open baseline source: {source}")
    if abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .001:
        cap.release()
        raise ValueError("Video FPS differs from its saved baseline summary")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    tracker = FlowPlayerTracker(fps=fps, max_gap_seconds=.4)
    smoother = StableTeamSmoother(fps)
    grouped = {int(n): group.to_dict("records") for n, group in native.groupby("source_frame", sort=False)}
    output_rows, elapsed_updates = [], []
    started = time.perf_counter()
    try:
        for frame_number in range(start, start+count):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Source ended before saved frame {frame_number}")
            rows = grouped.get(frame_number, [])
            tick = time.perf_counter()
            reassigned = tracker.update(frame_number, image, rows, cut=frame_number in cuts)
            if len(reassigned) != len(rows):
                raise AssertionError("Flow reassociation changed the measured box count")
            if frame_number in cuts:
                smoother.reset()
            for before, after in zip(rows, reassigned):
                # No detector feature or geometry may be modified or reordered.
                for key in before:
                    if key == "track_id":
                        continue
                    left, right = before[key], after[key]
                    if not ((pd.isna(left) and pd.isna(right)) or left == right):
                        raise AssertionError(f"Flow changed measured input field {key}")
                row = dict(after)
                row["native_track_id"] = before["track_id"]
                row["team"] = smoother.update(row["track_id"], row["raw_team"], frame_number)
                output_rows.append(row)
            elapsed_updates.append(time.perf_counter()-tick)
            if (frame_number-start+1) % 50 == 0:
                print(f"flow {directory.parent.name}: {frame_number-start+1}/{count}", flush=True)
    finally:
        cap.release()
    wall = time.perf_counter()-started
    reassigned = pd.DataFrame(output_rows, columns=[*native.columns, "native_track_id"])
    if len(native) != len(reassigned):
        raise AssertionError("Reassociation changed total measured detection count")
    measured_columns = [key for key in native.columns if key not in {"track_id", "team"}]
    # check_dtype=False permits harmless pandas int/float reconstruction only;
    # check_exact=True still requires every measured value and its order to match.
    pd.testing.assert_frame_equal(native[measured_columns], reassigned[measured_columns],
                                  check_dtype=False, check_exact=True)
    diagnostics = reassigned.dropna(subset=["track_id"]).rename(columns={"source_frame": "frame"}).copy()
    diagnostics["frame"] -= start
    summary = dict(original_summary)
    summary.update(summarize(diagnostics, count))
    summary.update({
        "identity_method": "causal_lk_reassociation",
        "identity_max_gap_seconds": .4,
        "native_tracks": str(native_path),
        "native_tracks_sha256": p.digest(native_path),
        "native_summary_sha256": p.digest(directory / "summary.json"),
        "flow_module_sha256": p.digest(p.ROOT / "vision/player_flow.py"),
        "measured_box_values_and_order_unchanged": True,
        "input_measured_boxes": len(native),
        "output_measured_boxes": len(reassigned),
        "flow_update_wall_seconds": round(sum(elapsed_updates), 6),
        "flow_mean_update_ms": round(float(np.mean(elapsed_updates))*1000, 3),
        "flow_p95_update_ms": round(float(np.percentile(elapsed_updates, 95))*1000, 3),
        "reassignment_total_wall_seconds": round(wall, 6),
        "team_assigned_detections": int(reassigned["team"].isin(["team_a", "team_b"]).sum()),
        "label_counts": reassigned["team"].value_counts().to_dict(),
        "notes": "Experimental identity reassociation on unchanged measured baseline boxes. No predicted boxes emitted; IDs are anonymous. Team colors remain a clip-specific heuristic. Decode/reassociation timings exclude the original detector; original processing_fps is inherited detector timing, not end-to-end flow speed.",
    })
    output.mkdir(parents=True, exist_ok=True)
    reassigned.to_csv(output / "tracks.csv", index=False)
    summary["tracks_sha256"] = p.digest(output / "tracks.csv")
    p.write_json(output / "summary.json", summary)
    return reassigned, summary


def benchmark(case, fresh_sequence=116):
    directory = ROOT / case / "baseline"
    output = ROOT / case / "flow"
    flowed, summary = reassign(directory, output)
    baseline = pd.read_csv(directory / "tracks.csv")
    report = {
        "case": case,
        "input_tracks_sha256": summary["native_tracks_sha256"],
        "source_sha256": summary["source_sha256"],
        "flow_module_sha256": summary["flow_module_sha256"],
        "measured_box_values_and_order_unchanged": True,
        "flow_summary": summary,
        "limits": "Anonymous tracker continuity on short fixed clips; not full-match or named-player identity accuracy. No production configuration selected by this script.",
    }
    if case in {"provider", "reserved", "fresh"}:
        sequence = {"provider": 187, "reserved": 149, "fresh": fresh_sequence}[case]
        labels, meta = references(sequence)
        if summary["source_sha256"] != meta["source_sha256"]:
            raise ValueError("Identity experiment source differs from provider references")
        frames = range(summary["source_start_frame"], summary["source_start_frame"]+summary["processed_frames"])
        if len(frames) != len(meta["frames"]) or frames.start != 0:
            raise ValueError("Provider experiment must cover the exact frozen manifest window")
        report.update({"sequence": meta["sequence"], "game_id": meta["game_id"],
                       "provider_gt_sha256": meta["provider_gt_sha256"],
                       "gameinfo_sha256": meta.get("gameinfo_sha256")})
        for name, tracks in (("baseline", baseline), ("flow", flowed)):
            report[name] = evaluate(tracks, labels, evaluated_frames=frames, scene_cuts=summary["scene_cuts"])
        # The detector comparison must remain exactly equal by construction.
        for key in ("ground_truth_boxes", "prediction_boxes", "matched_boxes", "missed_boxes",
                    "unmatched_predictions", "detection_recall", "detection_precision"):
            if report["baseline"][key] != report["flow"][key]:
                raise AssertionError(f"Unchanged measured boxes produced different detection metric {key}")
    elif case == "manual":
        annotation = p.ROOT / "data/annotations/heldout_players_300_539.json"
        frozen = p.read_json(p.ROOT / "data/validation/heldout_300_539.json")
        if summary["source_sha256"] != frozen["sha256"]["data/videos/sample.mp4"]:
            raise ValueError("Manual experiment source differs from frozen annotation source")
        labels = p.read_json(annotation)["frames"]
        report["annotation_sha256"] = p.digest(annotation)
        report["baseline"] = sparse_evaluate(baseline, labels)
        report["flow"] = sparse_evaluate(flowed, labels)
        report["limits"] += " Manual labels are sparse, partial-frame assistant-reviewed annotations. Unlabelled predictions are not false positives; sampled ID changes omit intermediate switches."
    else:
        native_summary = p.read_json(directory / "summary.json")
        keys = ("unique_ids", "median_len", "max_len", "det_per_frame")
        report["baseline"] = {key: native_summary[key] for key in keys}
        report["flow"] = {key: summary[key] for key in keys}
        report["limits"] += " This local clip has no dense identity ground truth; track-count changes alone do not show accuracy."
    p.write_json(ROOT / case / "flow_scores.json", report)
    printable = ("matched_boxes", "detection_recall", "detection_precision", "id_switches", "fragments", "identity_purity", "identity_collisions", "correct_kit_labels", "observed_player_id_changes", "player_identity_transitions_checked", "unique_ids", "median_len")
    for name in ("baseline", "flow"):
        print(case, name, {key: report[name][key] for key in printable if key in report[name]}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("provider", "reserved", "local", "manual", "fresh"), required=True)
    parser.add_argument("--fresh-sequence", type=int, default=116)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    benchmark(args.case, args.fresh_sequence)


if __name__ == "__main__":
    main()
