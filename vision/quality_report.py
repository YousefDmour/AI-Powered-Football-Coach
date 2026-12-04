"""Source-bound, offline quality and end-to-end timing for a replay bundle.

Tracker coverage is a measurement count, never a reference accuracy score.
Review labels are optional; absent labels leave every accuracy metric null.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SCHEMA = "video_quality_report024"
REVIEW_SCHEMA = "video_quality_review024"
TIMING_SCHEMA = "video_processing_timing024"
TEAMS = ("team_a", "team_b")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frames_digest(frames):
    return hashlib.sha256(json.dumps(frames, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _number(value, name, *, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    if value < 0 or positive and value == 0:
        raise ValueError(f"Invalid {name}")
    return value


def _hash(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid {name} SHA256")
    return value


def _bundle(bundle):
    bundle = Path(bundle)
    timeline = _read(bundle / "data.json")
    if timeline.get("source") != "processed_video_replay":
        raise ValueError("Invalid processed-video timeline")
    _hash(timeline.get("source_sha256"), "source")
    fps = _number(timeline.get("fps"), "source fps")
    frames = timeline.get("frames")
    if not isinstance(frames, list) or not frames or any(not isinstance(row, dict) for row in frames):
        raise ValueError("Missing timeline frames")
    start = frames[0].get("source_frame")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("Invalid source start frame")
    if any(isinstance(row.get("source_frame"), bool) or not isinstance(row.get("source_frame"), int) or
           row.get("source_frame") != start + index for index, row in enumerate(frames)):
        raise ValueError("Timeline frames must be consecutive")
    for row in frames:
        point = row.get("ball")
        if point is not None:
            if not isinstance(point, dict):
                raise ValueError("Invalid measured ball point")
            for axis in ("x", "y"):
                _number(point.get(axis), "ball coordinate", positive=False)
        control = row.get("possession")
        if control is not None:
            if not isinstance(control, dict) or control.get("team") not in (*TEAMS, "unknown"):
                raise ValueError("Invalid visible-control team")
            if control["team"] in TEAMS and (point is None or not control.get("track_id")):
                raise ValueError("Control assignment lacks a current measured ball/owner")
    video_hash = digest(bundle / "clip.webm")
    overlay = timeline.get("video_overlay")
    if overlay is not None and not isinstance(overlay, dict):
        raise ValueError("Invalid video overlay metadata")
    if overlay and (overlay.get("source_sha256") != timeline["source_sha256"] or
                    overlay.get("video_sha256") != video_hash or
                    overlay.get("source_start_frame") != start or
                    overlay.get("processed_frames") != len(frames)):
        raise ValueError("Video overlay source/frame/hash mismatch")
    return timeline, dict(source_sha256=timeline["source_sha256"], fps=fps,
                          source_start_frame=start, processed_frames=len(frames),
                          timeline_sha256=digest(bundle / "data.json"),
                          frames_sha256=frames_digest(frames), video_sha256=video_hash)


def _same_binding(value, binding, label, *, require_hash=True):
    keys = ["source_sha256", "fps", "source_start_frame", "processed_frames"]
    if require_hash:
        keys.append("timeline_sha256")
    for key in keys:
        if value.get(key) != binding[key]:
            raise ValueError(f"{label} source/frame/hash mismatch: {key}")
    for key in ("frames_sha256", "video_sha256"):
        if key in value and value[key] != binding[key]:
            raise ValueError(f"{label} source/frame/hash mismatch: {key}")


def _timing(manifest, binding, *, from_report=False):
    if manifest.get("schema") != (SCHEMA if from_report else TIMING_SCHEMA):
        raise ValueError("Invalid timing schema")
    manifest = dict(manifest)
    manifest.setdefault("fps", manifest.get("source_fps"))
    _same_binding(manifest, binding, "Timing", require_hash=False)
    # A completed run records the actual delivered timeline hash. The report
    # cannot borrow a faster run on another set of predictions from this clip.
    if manifest.get("timeline_sha256") != binding["timeline_sha256"]:
        raise ValueError("Timing timeline hash mismatch")
    raw = manifest.get("timing", manifest)
    if not isinstance(raw, dict):
        raise ValueError("Timing must be an object")
    wall = _number(raw.get("end_to_end_wall_seconds"), "end-to-end wall seconds")
    stages = raw.get("stages", {})
    if not isinstance(stages, dict):
        raise ValueError("Timing stages must be an object")
    stage_values = {key: _number(value, f"stage {key}", positive=False)
                    for key, value in stages.items()}
    if sum(stage_values.values()) > wall + max(.01, wall * .001):
        raise ValueError("Timing stages exceed end-to-end wall time")
    duration = binding["processed_frames"] / binding["fps"]
    if "clip_duration_seconds" in manifest and manifest["clip_duration_seconds"] != duration:
        raise ValueError("Timing clip duration mismatch")
    return dict(end_to_end_wall_seconds=wall,
                processing_fps=binding["processed_frames"] / wall,
                real_time_factor=wall / duration, stages=stage_values,
                scope="offline_entire_clip_source_to_dashboard_bundle",
                includes="decoding, player/ball inference, control, rendering and packaging",
                excludes="dataset download, reference review and UI playback")


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _pending():
    return dict(status="pending_independent_human_review", reviewer_type=None,
                independent=False, metrics_available=False, reviewed_samples=0,
                ball=None, controller=None, no_controller=None,
                limits="No reference labels supplied. Coverage is not accuracy.")


def _coverage(frames):
    ball_count = sum(row.get("ball") is not None for row in frames)
    available = sum(isinstance(row.get("possession"), dict) for row in frames)
    assigned = sum((row.get("possession") or {}).get("team") in TEAMS for row in frames)
    return dict(ball=dict(observed_frames=ball_count, unreported_frames=len(frames)-ball_count,
                          total_frames=len(frames), fraction=ball_count/len(frames)),
                control=dict(assigned_frames=assigned, unknown_frames=available-assigned,
                             available_frames=available, total_frames=len(frames),
                             fraction=_rate(assigned, available)))


def _review(review, binding, frames, source_path):
    if review.get("schema") != REVIEW_SCHEMA:
        raise ValueError("Invalid quality review schema")
    _same_binding(review, binding, "Review")
    reviewer = review.get("reviewer", {})
    if not isinstance(reviewer, dict) or reviewer.get("type") not in ("human", "assistant") or not isinstance(reviewer.get("independent"), bool):
        raise ValueError("Explicit reviewer type and independence required")
    if review.get("status") != "locked" or not isinstance(review.get("blinded"), bool):
        raise ValueError("Review must be locked with explicit blinding status")
    evidence = review.get("inputs", {})
    if not isinstance(evidence, dict):
        raise ValueError("Review provenance must be an object")
    for key, record in evidence.items():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"Invalid review evidence record: {key}")
        if digest(record["path"]) != _hash(record.get("sha256"), "review evidence"):
            raise ValueError(f"Review evidence hash mismatch: {key}")
    samples = review.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Review samples cannot be empty")
    indexed = {row["source_frame"]: row for row in frames}
    seen = set()
    counts = Counter()
    exclusions = Counter()
    # Labels carry hashes of the original decoded BGR frame, not the overlay.
    # Verify against the original video before accepting any sample metric.
    if source_path is None:
        raise ValueError("Original source video required to verify reviewed frame hashes")
    import cv2
    cap = cv2.VideoCapture(str(source_path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode review source video")
        for sample in samples:
            if not isinstance(sample, dict):
                raise ValueError("Review sample must be an object")
            n = sample.get("source_frame")
            if isinstance(n, bool) or not isinstance(n, int) or n not in indexed or n in seen:
                raise ValueError("Review source frame missing/duplicate/outside bundle")
            seen.add(n)
            expected = _hash(sample.get("source_frame_sha256"), "review frame")
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, image = cap.read()
            if not ok or hashlib.sha256(image.tobytes()).hexdigest() != expected:
                raise ValueError("Review source frame hash mismatch")
            for key, allowed in (
                ("ball_result", ("correct", "missing", "wrong", "not_visible_correct", "false_visible", "uncertain")),
                ("controller_result", ("correct", "wrong", "abstained", "uncertain")),
                ("no_controller_result", ("false_assignment", "correct_abstention", "uncertain")),
            ):
                result = sample.get(key, "uncertain")
                if result not in allowed:
                    raise ValueError(f"Invalid {key}")
                counts[f"{key}:{result}"] += 1
            measured = indexed[n].get("ball") is not None
            assigned = (indexed[n].get("possession") or {}).get("team") in TEAMS
            ball_result = sample.get("ball_result", "uncertain")
            if ((ball_result in ("correct", "wrong", "false_visible") and not measured) or
                    (ball_result in ("missing", "not_visible_correct") and measured)):
                raise ValueError("Reviewed ball result contradicts frozen measurement availability")
            controller_result = sample.get("controller_result", "uncertain")
            if ((controller_result in ("correct", "wrong") and not assigned) or
                    (controller_result == "abstained" and assigned)):
                raise ValueError("Reviewed controller result contradicts frozen assignment")
            none_result = sample.get("no_controller_result", "uncertain")
            if ((none_result == "false_assignment" and not assigned) or
                    (none_result == "correct_abstention" and assigned)):
                raise ValueError("Reviewed no-controller result contradicts frozen assignment")
            if controller_result == "uncertain":
                exclusions[sample.get("controller_exclusion_reason") or "uncertain_or_unsupported_reference"] += 1
    finally:
        cap.release()
    def count(key, result):
        return counts[f"{key}:{result}"]
    visible = sum(count("ball_result", k) for k in ("correct", "missing", "wrong"))
    absent = sum(count("ball_result", k) for k in ("not_visible_correct", "false_visible"))
    controller = sum(count("controller_result", k) for k in ("correct", "wrong", "abstained"))
    none = sum(count("no_controller_result", k) for k in ("false_assignment", "correct_abstention"))
    ball = dict(visible_samples=visible, correct=count("ball_result", "correct"),
                missing=count("ball_result", "missing"), wrong=count("ball_result", "wrong"),
                missing_rate=_rate(count("ball_result", "missing"), visible),
                wrong_rate=_rate(count("ball_result", "wrong"), visible),
                not_visible_samples=absent, false_visible=count("ball_result", "false_visible"),
                false_visible_rate=_rate(count("ball_result", "false_visible"), absent),
                uncertain_excluded=count("ball_result", "uncertain"))
    control = dict(scorable_samples=controller, correct=count("controller_result", "correct"),
                   wrong=count("controller_result", "wrong"), abstained=count("controller_result", "abstained"),
                   accuracy=_rate(count("controller_result", "correct"), controller),
                   conditional_precision=_rate(count("controller_result", "correct"),
                       count("controller_result", "correct") + count("controller_result", "wrong")),
                   uncertain_excluded=count("controller_result", "uncertain"))
    independent = reviewer["type"] == "human" and reviewer["independent"] and review["blinded"]
    return dict(status="independent_human_sample_measured" if independent else "development_review_sample_measured",
                reviewer_type=reviewer["type"], independent=reviewer["independent"],
                blinded=review["blinded"], metrics_available=bool(visible or absent or controller or none),
                reviewed_samples=len(samples), ball=ball if visible or absent else None,
                controller=control if controller else None,
                no_controller=(dict(confirmed_samples=none, false_assignments=count("no_controller_result", "false_assignment"),
                    false_assignment_rate=_rate(count("no_controller_result", "false_assignment"), none)) if none else None),
                uncertain_excluded=dict(ball=count("ball_result", "uncertain"),
                    controller=count("controller_result", "uncertain"),
                    no_controller=count("no_controller_result", "uncertain")),
                controller_exclusion_counts=dict(exclusions),
                inputs=evidence, raw_labels_locked_at=review.get("raw_labels_locked_at"),
                derived_at=review.get("derived_at"),
                frame_hash_algorithm="sha256_of_decoded_original_bgr_bytes",
                limits="Reviewed sample only; uncertain labels excluded. Visible foot control is not official match possession.")


def build_quality_report(bundle, timing_path, review_path=None, *, players_csv=None,
                         ball_csv=None, source_path=None, output=None):
    """Build a report from verified CSV predictions and a measured run manifest.

    ``output`` defaults to bundle/quality.json. Existing reports can be refreshed
    after a review is locked; inference and tracking files are never changed.
    """
    bundle = Path(bundle)
    timeline, binding = _bundle(bundle)
    if (players_csv is None) != (ball_csv is None):
        raise ValueError("Both player and ball CSVs are required")
    inputs = dict(timing_sha256=digest(timing_path))
    if players_csv is not None:
        from vision.video_dashboard import load_timeline
        players_csv, ball_csv = Path(players_csv), Path(ball_csv)
        rebuilt = load_timeline(players_csv, ball_csv,
            control_profile=timeline.get("control_profile", {}).get("name", "standard"))
        if any(rebuilt.get(key) != timeline.get(key) for key in
               ("source", "source_sha256", "fps", "frames", "possession_method", "control_profile")):
            raise ValueError("Bundle differs from actual CSV reconstruction")
        metadata = _read(ball_csv.with_name("summary.json"))
        source_path = source_path or metadata["source"]
        inputs.update(players_csv_sha256=digest(players_csv), ball_csv_sha256=digest(ball_csv))
    if source_path is None or digest(source_path) != binding["source_sha256"]:
        raise ValueError("Original source hash mismatch or source unavailable")
    manifest = _read(timing_path)
    timing = _timing(manifest, binding)
    frames = timeline["frames"]
    review = _pending()
    if review_path is not None:
        review = _review(_read(review_path), binding, frames, source_path)
        inputs["review_sha256"] = digest(review_path)
    result = dict(schema=SCHEMA, **binding, clip_duration_seconds=len(frames) / binding["fps"],
                  scope="offline_entire_clip", timing=timing, review=review, inputs=inputs,
                  measurement_coverage=_coverage(frames),
                  official_possession_accuracy_established=False,
                  limits="Full-clip offline report. Measurement coverage is not accuracy. Review rates describe only labelled samples.")
    destination = Path(output) if output is not None else bundle / "quality.json"
    # Refresh only the derived report. A request sees either complete version.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                            prefix="quality-", suffix=".tmp", delete=False) as temporary:
        temporary.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary_path = Path(temporary.name)
    try:
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return result


def load_quality_report(bundle):
    """Read only a report bound to the currently served video and timeline."""
    bundle = Path(bundle)
    report = _read(bundle / "quality.json")
    if report.get("schema") != SCHEMA:
        raise ValueError("Invalid quality report schema")
    timeline, binding = _bundle(bundle)
    _same_binding(report, binding, "Quality report")
    if report.get("video_sha256") != binding["video_sha256"] or report.get("frames_sha256") != binding["frames_sha256"]:
        raise ValueError("Quality report frame/video hash mismatch")
    if report.get("scope") != "offline_entire_clip":
        raise ValueError("Invalid quality report scope")
    duration = len(timeline["frames"]) / binding["fps"]
    if report.get("clip_duration_seconds") != duration or report.get("measurement_coverage") != _coverage(timeline["frames"]):
        raise ValueError("Quality report coverage/duration differs from timeline")
    calculated_timing = _timing(report, binding, from_report=True)
    if any(report["timing"].get(key) != calculated_timing[key] for key in
           ("end_to_end_wall_seconds", "processing_fps", "real_time_factor", "stages")):
        raise ValueError("Quality report timing ratios are inconsistent")
    review = report.get("review", {})
    if not isinstance(review, dict):
        raise ValueError("Review metadata must be an object")
    if review.get("metrics_available") is False and any(review.get(k) is not None for k in ("ball", "controller", "no_controller")):
        raise ValueError("Pending review cannot contain accuracy metrics")
    if not isinstance(review.get("metrics_available"), bool):
        raise ValueError("Explicit review availability required")
    if review["metrics_available"]:
        if (review.get("reviewer_type") not in ("human", "assistant") or
                not isinstance(review.get("independent"), bool) or
                not isinstance(review.get("blinded"), bool) or
                not isinstance(review.get("reviewed_samples"), int) or review["reviewed_samples"] <= 0):
            raise ValueError("Measured accuracy requires explicit review provenance and samples")
        for key in ("ball", "controller", "no_controller"):
            metric = review.get(key)
            if metric is None:
                continue
            if not isinstance(metric, dict):
                raise ValueError("Invalid review metric")
            if key == "ball":
                denominator = metric["visible_samples"]
                if denominator != sum(metric[k] for k in ("correct", "missing", "wrong")):
                    raise ValueError("Ball review denominator mismatch")
                rates = (("missing_rate", "missing", denominator), ("wrong_rate", "wrong", denominator),
                         ("false_visible_rate", "false_visible", metric["not_visible_samples"]))
            elif key == "controller":
                denominator = metric["scorable_samples"]
                if denominator != sum(metric[k] for k in ("correct", "wrong", "abstained")):
                    raise ValueError("Controller review denominator mismatch")
                rates = (("accuracy", "correct", denominator),
                         ("conditional_precision", "correct", metric["correct"] + metric["wrong"]))
            else:
                denominator = metric["confirmed_samples"]
                rates = (("false_assignment_rate", "false_assignments", denominator),)
            if not isinstance(denominator, int) or not 0 <= denominator <= review["reviewed_samples"]:
                raise ValueError("Invalid review sample denominator")
            for rate, count, total in rates:
                if (not isinstance(metric[count], int) or not 0 <= metric[count] <= total or
                        metric.get(rate) != _rate(metric[count], total)):
                    raise ValueError("Review rates differ from labelled sample counts")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--players", type=Path)
    parser.add_argument("--ball", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build_quality_report(args.bundle, args.timing, args.review,
        players_csv=args.players, ball_csv=args.ball, source_path=args.source, output=args.output)
    print(json.dumps(dict(status=report["review"]["status"], timing=report["timing"])))


if __name__ == "__main__":
    main()
