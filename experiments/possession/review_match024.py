"""Prepare and score two fixed, blinded raw-video review samples.

No model output is read by prepare or lock. Lock reads only the prediction
binding's provenance metadata. Separate control and ball references must be
committed before score opens frozen model outputs. Assistant labels remain
development evidence, with explicit uncertainty and honest timestamps.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from experiments.possession.build_blind_review_021 import build, validate_plan
from experiments.possession.finish_assistant_review_022 import finalize
from vision.evaluate_control_review import (
    _frozen, _labels, digest, evaluate as evaluate_control, manifest_data,
    number, read_json, when, write_new,
)

SAMPLES_PER_SOURCE = 20
FRAMES_PER_SOURCE = 750
CENTER_TOLERANCE_PX = 20
MAX_REFERENCE_UNCERTAINTY_PX = 5
BALL_CATEGORIES = ("visible", "not_visible", "unclear")
REVIEWER = {"id": "assistant_blinded_visual024", "type": "assistant",
            "independent": False, "blinded": True}


def now():
    return datetime.now(timezone.utc).isoformat()


def uniform_frames(start_frame=0):
    """Integer centers of 20 equal bins; fixed independently of any inference."""
    if type(start_frame) is not int or start_frame < 0:
        raise ValueError("start_frame must be a nonnegative integer")
    return [start_frame + ((2*i+1)*FRAMES_PER_SOURCE)//(2*SAMPLES_PER_SOURCE)
            for i in range(SAMPLES_PER_SOURCE)]


def fixed_sample_plan(plan, plan_dir):
    sources, samples = validate_plan(plan, plan_dir)
    if len(sources) != 2 or len(samples) != 2*SAMPLES_PER_SOURCE:
        raise ValueError("Phase024 requires two sources and 40 fixed samples")
    for sid, source in sources.items():
        if source["count"] != FRAMES_PER_SOURCE:
            raise ValueError("Each phase024 source window must contain 750 frames")
        selected = sorted(s["source_frame"] for s in samples if s["source_id"] == sid)
        if selected != uniform_frames(source["start_frame"]):
            raise ValueError("Review samples must be the 20 fixed uniform bin centers")
        if any(not source["team_labels"][t].strip() for t in ("team_a", "team_b")):
            raise ValueError("Raw-video shirt-color team legends are required")
    if len({s["source_sha256"] for s in sources.values()}) != 2:
        raise ValueError("Phase024 requires two distinct original sources")
    return sources, samples


def prepare(plan_file, output):
    plan_file, output = Path(plan_file).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve any earlier review; choose a new directory")
    plan = read_json(plan_file)
    if plan.get("samples") == []:
        plan = dict(plan, samples=[
            {"id": f"{s['id']}_{i:02}", "source_id": s["id"], "source_frame": frame, "stratum": "uniform_bin_center"}
            for s in plan["sources"] for i, frame in enumerate(uniform_frames(s.get("start_frame", 0)))
        ])
    sources, _ = fixed_sample_plan(plan, plan_file.parent)
    plan = dict(plan, sources=[dict(plan_source, video=str(sources[plan_source["id"]]["video"]))
                              for plan_source in plan["sources"]],
                source_plan_sha256=digest(plan_file),
                selection_policy="20 fixed equal-bin integer centers per750frameclip, chosen without model predictions or ground-truth coordinates")
    output.mkdir(parents=True)
    snapshot_file = output/"review_plan.json"
    write_new(snapshot_file, plan)
    # build publishes source pixels only and does not accept a model reveal here.
    manifest = build(snapshot_file, output/"public")
    manifest_file = output/"public/manifest.json"
    protocol = {
        "schema": "blinded_match_review_protocol024", "created_at": now(),
        "review_manifest_sha256": digest(manifest_file), "plan_sha256": digest(snapshot_file),
        "source_plan_path": str(plan_file), "source_plan_sha256": digest(plan_file),
        "sampling": "20 equal-bin integer centers per fixed 750-frame source window; no prediction-based selection",
        "sample_frames": {s["id"]: uniform_frames(s["start_frame"]) for s in manifest["sources"]},
        "center_tolerance_pixels": CENTER_TOLERANCE_PX,
        "center_correctness": "Euclidean original-image-pixel distance <=20, inclusive",
        "threshold_source": "vision/evaluate_ball.py:evaluate(tolerance=20)",
        "threshold_source_sha256": digest(Path(__file__).resolve().parents[2]/"vision/evaluate_ball.py"),
        "max_reference_uncertainty_pixels": MAX_REFERENCE_UNCERTAINTY_PX,
        "point_uncertainty_policy": "Visible requires a localized center and radius <=5px. Otherwise unclear; boundary-sensitive errors are disclosed separately.",
        "ball_categories": list(BALL_CATEGORIES),
        "not_visible_definition": "Ball confidently not visible at current frame; not merely difficult to identify. Unknown or uncertain observations must be unclear.",
        "control_definition": "Visible current physical control; independently selected body point. Never infer owner from nearest model box.",
        "reviewer": REVIEWER, "reference_is_human": False,
        "predictions_or_ground_truth_seen_before_lock": False,
        "denominators": {
            "visible_center_recall": "correct / all reference-visible samples, including model misses",
            "conditional_visible_center_precision": "correct / (correct + wrong observed centers on reference-visible samples)",
            "missing_visible_rate": "model non-observed / reference-visible",
            "false_visible_rate": "model observed / explicitly reference-not-visible",
            "unclear": "excluded from accuracy; counted separately, never a negative",
            "control": "existing evaluate_control_review owner/team correct, wrong, abstained, ambiguous, no-controller counts",
        },
        "limits": "Nonhuman, nonindependent assistant development review. Forty correlated video samples cannot establish global match accuracy or official possession accuracy.",
    }
    write_new(output/"protocol.json", protocol)
    (output/"drafts").mkdir()
    for source in manifest["sources"]:
        sid = source["id"]
        selected = [s for s in manifest["samples"] if s["source_id"] == sid]
        control = {"schema": "assistant_control_part024", "source_id": sid,
                   "team_mapping_verified": None, "team_labels": source["team_labels"],
                   "annotations": [], "audit": []}
        ball = {"schema": "blinded_ball_reference_part024", "source_id": sid,
                "review_manifest_sha256": digest(manifest_file), "annotations": []}
        for sample in selected:
            shared = {"sample_id": sample["id"], "source_id": sid,
                      "source_frame": sample["source_frame"], "reviewed_at": None,
                      "blinded_at_label": None}
            control["annotations"].append(dict(shared, category=None, team=None,
                owner_point=None, no_controller=None, notes=None))
            control["audit"].append({"sample_id": sample["id"], "confidence": None,
                "viewed_images": [], "notes": None})
            ball["annotations"].append(dict(shared, visibility=None, center=None,
                uncertainty_radius_px=None, no_point_reason=None,
                confidence=None, viewed_images=[], notes=None))
        write_new(output/"drafts"/(sid+"_control.json"), control)
        write_new(output/"drafts"/(sid+"_ball.json"), ball)
    return protocol


def _receipt(predictions_file, manifest_file):
    """Open only hash/time metadata, never a CSV, timeline or model result."""
    binding = read_json(predictions_file)
    if (binding.get("schema") != "visible_control_predictions021"
            or binding.get("frozen_before_review") is not True
            or binding.get("review_manifest_sha256") != digest(manifest_file)):
        raise ValueError("Prediction freeze receipt differs from public review")
    when(binding.get("created_at"), "prediction freeze")
    return {"path": str(Path(predictions_file).resolve()),
            "sha256": digest(predictions_file), "created_at": binding["created_at"]}


def _protocol(protocol_file, manifest_file, sources, samples):
    protocol = read_json(protocol_file)
    expected = {sid: uniform_frames(s["start_frame"]) for sid, s in sources.items()}
    actual = {sid: sorted(s["source_frame"] for s in samples.values() if s["source_id"] == sid)
              for sid in sources}
    if (protocol.get("schema") != "blinded_match_review_protocol024"
            or protocol.get("review_manifest_sha256") != digest(manifest_file)
            or protocol.get("center_tolerance_pixels") != CENTER_TOLERANCE_PX
            or protocol.get("max_reference_uncertainty_pixels") != MAX_REFERENCE_UNCERTAINTY_PX
            or protocol.get("reviewer") != REVIEWER
            or protocol.get("reference_is_human") is not False
            or protocol.get("sample_frames") != expected or actual != expected
            or len(sources) != 2 or any(s["count"] != FRAMES_PER_SOURCE for s in sources.values())):
        raise ValueError("Fixed review protocol/source/sample binding differs")
    return protocol


def _viewed(row, sample, manifest_file):
    root = Path(manifest_file).resolve().parent
    allowed = {sample["image"], *(c["image"] for c in sample.get("context", []))}
    paths = row.get("viewed_images")
    if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
        raise ValueError("Explicit unique viewed raw images required")
    if sample["image"] not in paths or any(p not in allowed for p in paths):
        raise ValueError("Sample original must be viewed; only its public raw/context images allowed")
    return [{"path": p, "sha256": digest(root/p)} for p in paths]


def _ball_rows(parts, manifest_file, sources, samples, frozen_at, locked_at):
    rows = {}; part_records = []; seen_sources = set()
    for part_file in parts:
        part = read_json(part_file); sid = part.get("source_id")
        if (part.get("schema") != "blinded_ball_reference_part024" or sid not in sources
                or sid in seen_sources or part.get("review_manifest_sha256") != digest(manifest_file)):
            raise ValueError("Invalid/duplicate supplemental ball part binding")
        seen_sources.add(sid)
        expected = {key for key, sample in samples.items() if sample["source_id"] == sid}
        annotations = part.get("annotations")
        if (not isinstance(annotations, list) or len(annotations) != len(expected)
                or {r.get("sample_id") for r in annotations} != expected):
            raise ValueError("Complete per-source ball labels are required")
        for original in annotations:
            row = dict(original); key = row["sample_id"]; sample = samples[key]
            if (row.get("source_id") != sid or type(row.get("source_frame")) is not int
                    or row["source_frame"] != sample["source_frame"] or row.get("blinded_at_label") is not True):
                raise ValueError("Ball label source/frame/blinding differs")
            reviewed_at = when(row.get("reviewed_at"), "reviewed_at")
            if not when(frozen_at, "prediction freeze") <= reviewed_at <= when(locked_at, "locked_at"):
                raise ValueError("Ball timestamps must follow freeze and precede actual lock")
            if row.get("visibility") not in BALL_CATEGORIES or row.get("confidence") not in ("high", "medium", "low"):
                raise ValueError("Explicit ball visibility and confidence are required")
            if not isinstance(row.get("notes"), str) or not row["notes"].strip():
                raise ValueError("Ball observation notes are required")
            if row["visibility"] == "visible":
                point = row.get("center")
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("Visible ball requires a center point")
                x, y = (number(v, "ball reference center") for v in point)
                radius = number(row.get("uncertainty_radius_px"), "reference uncertainty")
                if (not 0 <= x < sources[sid]["width"] or not 0 <= y < sources[sid]["height"]
                        or not 0 <= radius <= MAX_REFERENCE_UNCERTAINTY_PX):
                    raise ValueError("Ball reference point/radius invalid; uncertain center must be unclear")
                if row.get("no_point_reason") is not None:
                    raise ValueError("Visible center cannot carry a no-point reason")
            else:
                if row.get("center") is not None or row.get("uncertainty_radius_px") is not None:
                    raise ValueError("Nonlocalized ball label cannot carry a center or radius")
                if not isinstance(row.get("no_point_reason"), str) or not row["no_point_reason"].strip():
                    raise ValueError("not_visible/unclear requires an explicit no-point reason")
            row["viewed_image_audit"] = _viewed(row, sample, manifest_file)
            rows[key] = row
        part_records.append({"path": str(Path(part_file).resolve()), "sha256": digest(part_file), "source_id": sid})
    if set(rows) != set(samples):
        raise ValueError("Incomplete ball review; missing labels cannot become negatives")
    return rows, part_records


def _control_parts(parts, manifest_file, sources, samples, frozen_at, locked_at):
    rows = []; seen = set()
    for filename in parts:
        part = read_json(filename); sid = part.get("source_id")
        if (part.get("schema") != "assistant_control_part024" or sid not in sources or sid in seen
                or part.get("team_mapping_verified") is not True
                or part.get("team_labels") != sources[sid]["team_labels"]):
            raise ValueError("Explicit raw-shirt control mapping verification required")
        seen.add(sid)
        expected = {key for key, sample in samples.items() if sample["source_id"] == sid}
        annotations = part.get("annotations", []); audit = part.get("audit", [])
        if (len(annotations) != len(expected) or {r.get("sample_id") for r in annotations} != expected
                or len(audit) != len(expected) or {r.get("sample_id") for r in audit} != expected):
            raise ValueError("Complete control annotations and visual audits required")
        for row in annotations:
            if row.get("source_id") != sid:
                raise ValueError("Control source binding differs")
            if not when(frozen_at, "prediction freeze") <= when(row.get("reviewed_at"), "reviewed_at") <= when(locked_at, "locked_at"):
                raise ValueError("Control timestamps must follow freeze and precede actual lock")
            if not isinstance(row.get("notes"), str) or not row["notes"].strip():
                raise ValueError("Control observation notes are required")
            if row["category"] == "unclear" and (row["owner_point"] is not None or row["no_controller"] or row["team"] != "unknown"):
                raise ValueError("Unclear cannot assert a controller or confirmed absence")
        for row in audit:
            if row.get("confidence") not in ("high", "medium", "low"):
                raise ValueError("Explicit visual confidence required")
            _viewed(row, samples[row["sample_id"]], manifest_file)
        rows.extend(annotations)
    _labels(rows, samples, sources)


def _seal(payload):
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return dict(payload, locked_review_json=text,
                locked_review_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())


def lock(manifest_file, protocol_file, predictions_file, control_parts, ball_parts, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("An earlier lock is preserved")
    _, sources, samples = manifest_data(manifest_file)
    protocol = _protocol(protocol_file, manifest_file, sources, samples)
    receipt = _receipt(predictions_file, manifest_file)
    if when(protocol.get("created_at"), "protocol declaration") > when(receipt["created_at"], "prediction freeze"):
        raise ValueError("Review thresholds must be declared before prediction freeze")
    check_time = now()
    _control_parts(control_parts, manifest_file, sources, samples, receipt["created_at"], check_time)
    rows, parts = _ball_rows(ball_parts, manifest_file, sources, samples, receipt["created_at"], check_time)
    output.mkdir(parents=True)
    control = finalize(manifest_file, control_parts, output/"control_review.json")
    ball = _seal({
        "schema": "blinded_ball_reference024", "review_manifest_sha256": digest(manifest_file),
        "protocol_sha256": digest(protocol_file), "prediction_freeze_receipt": receipt,
        "sources": [{"id": sid, "source_sha256": s["source_sha256"]} for sid, s in sources.items()],
        "reviewer": REVIEWER, "reference_is_human": False,
        "review_phase": "blind_locked", "locked_at": now(), "reveal_exposed_at": None,
        "control_review_sha256": digest(output/"control_review.json"),
        "center_tolerance_pixels": CENTER_TOLERANCE_PX,
        "max_reference_uncertainty_pixels": MAX_REFERENCE_UNCERTAINTY_PX,
        "annotations": [rows[key] for key in samples], "parts": parts,
    })
    write_new(output/"ball_reference.json", ball)
    write_new(output/"lock_manifest.json", {
        "schema": "blinded_match_review_lock024", "locked_at": now(),
        "reference_is_human": False, "independent": False, "blinded": True,
        "model_decisions_seen_before_lock": False, "ground_truth_seen_before_lock": False,
        "control_review_sha256": digest(output/"control_review.json"),
        "ball_reference_sha256": digest(output/"ball_reference.json"),
        "prediction_freeze_receipt": receipt,
        "control_category_counts": dict(Counter(r["category"] for r in control["annotations"])),
        "ball_visibility_counts": dict(Counter(r["visibility"] for r in rows.values())),
    })
    return ball


def validate_ball_lock(review, manifest_file, protocol_file, predictions_file, control_review_file):
    _, sources, samples = manifest_data(manifest_file)
    protocol = _protocol(protocol_file, manifest_file, sources, samples)
    text = review.get("locked_review_json")
    if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != review.get("locked_review_sha256"):
        raise ValueError("Ball lock commitment hash mismatch")
    committed = json.loads(text)
    outer = {k: v for k, v in review.items() if k not in ("locked_review_json", "locked_review_sha256")}
    if committed != outer:
        raise ValueError("Ball reference changed after blind lock")
    if (review.get("schema") != "blinded_ball_reference024" or review.get("reviewer") != REVIEWER
            or review.get("reference_is_human") is not False
            or review.get("review_phase") != "blind_locked" or review.get("reveal_exposed_at") is not None
            or review.get("review_manifest_sha256") != digest(manifest_file)
            or review.get("protocol_sha256") != digest(protocol_file)
            or review.get("control_review_sha256") != digest(control_review_file)
            or review.get("center_tolerance_pixels") != CENTER_TOLERANCE_PX
            or review.get("max_reference_uncertainty_pixels") != MAX_REFERENCE_UNCERTAINTY_PX
            or review.get("prediction_freeze_receipt") != _receipt(predictions_file, manifest_file)
            or review.get("sources") != [{"id": sid, "source_sha256": s["source_sha256"]} for sid, s in sources.items()]):
        raise ValueError("Ball lock/source/protocol/freeze binding differs")
    if when(protocol.get("created_at"), "protocol declaration") > when(review["prediction_freeze_receipt"]["created_at"], "prediction freeze"):
        raise ValueError("Review thresholds were not declared before freeze")
    annotations = review.get("annotations", [])
    if len(annotations) != len(samples) or {r.get("sample_id") for r in annotations} != set(samples):
        raise ValueError("Incomplete locked ball reference")
    # Revalidate the original part files, times, geometry and viewed-image audit.
    for record in review["parts"]:
        if digest(record["path"]) != record["sha256"]:
            raise ValueError("Locked raw ball part changed")
    rows, _ = _ball_rows([r["path"] for r in review["parts"]], manifest_file, sources, samples,
                         review["prediction_freeze_receipt"]["created_at"], review["locked_at"])
    if annotations != [rows[key] for key in samples]:
        raise ValueError("Locked ball annotations differ from raw part observations")
    return sources, samples


def score_ball(table, annotations):
    """Reuse the established inclusive20px evaluator; expose every denominator."""
    from vision.evaluate_ball import evaluate as evaluate_ball
    labels = [dict(source_frame=r["source_frame"], visibility="uncertain" if r["visibility"] == "unclear" else r["visibility"],
                   center=r["center"]) for r in annotations]
    result = evaluate_ball(table, labels, tolerance=CENTER_TOLERANCE_PX)
    correct = result["correct_centers"]; wrong = result["wrong_centers_on_visible_frames"]
    visible = result["visible_annotated_frames"]; absent = result["reviewed_not_visible_frames"]
    result.update(
        reviewed_samples=len(annotations),
        conditional_visible_center_precision=correct/(correct+wrong) if correct+wrong else None,
        observed_coverage_on_reference_visible=(correct+wrong)/visible if visible else None,
        missing_visible_rate=result["missed_visible_frames"]/visible if visible else None,
        wrong_visible_rate=wrong/visible if visible else None,
        false_visible_rate=result["false_visible_on_not_visible_frames"]/absent if absent else None,
        uncertainty_boundary_sensitive_samples=0,
    )
    for detail, annotation in zip(result["details"], annotations):
        detail.update(sample_id=annotation["sample_id"], source_id=annotation["source_id"],
                      reference_uncertainty_radius_px=annotation["uncertainty_radius_px"])
        error = detail["center_error_pixels"]
        sensitive = False
        if error is not None:
            # Compute from unrounded coordinates to retain the inclusive boundary.
            selected = table.loc[table.source_frame.eq(annotation["source_frame"])].iloc[0]
            distance = math.dist((float(selected.x), float(selected.y)), annotation["center"])
            radius = annotation["uncertainty_radius_px"]
            sensitive = distance-radius <= CENTER_TOLERANCE_PX < distance+radius
        detail["reference_uncertainty_overlaps_correctness_boundary"] = sensitive
        result["uncertainty_boundary_sensitive_samples"] += int(sensitive)
    result["limits"] = "Fixed assistant-blinded sample, nonhuman and nonindependent. Unclear is excluded, never absence. Original-image20px convention; uncertainty-boundary cases disclosed. No global match accuracy established."
    return result


def quality_review(source, samples, ball_rows, ball_score, control_score, runtime, provenance):
    """Create postlock per-frame verdicts for the source-verified quality UI."""
    import cv2
    ball_details = {r["sample_id"]: r for r in ball_score["details"]}
    control_details = {r["sample_id"]: r for r in control_score["details"]}
    references = {r["sample_id"]: r for r in ball_rows}
    control_refs = {r["sample_id"]: r["category"] for r in control_score["details"]}
    rows = []
    for sample in samples:
        key = sample["id"]; ball = ball_details[key]; control = control_details[key]
        reference = references[key]; observed = ball["prediction_state"] == "observed"
        if reference["visibility"] == "visible":
            if not observed:
                ball_result = "missing"
            else:
                point = runtime["frames"][sample["source_frame"]]["ball"]
                ball_result = "correct" if math.dist((point["x"], point["y"]), reference["center"]) <= CENTER_TOLERANCE_PX else "wrong"
        elif reference["visibility"] == "not_visible":
            ball_result = "false_visible" if observed else "not_visible_correct"
        else:
            ball_result = "uncertain"
        owner = control["owner_result"]
        controller_result = {"correct": "correct", "wrong": "wrong", "abstain": "abstained"}.get(owner, "uncertain")
        no_controller = control["no_controller_result"]
        if no_controller not in ("false_assignment", "correct_abstention"):
            no_controller = "uncertain"
        image = cv2.imread(str(Path(provenance["manifest_path"]).parent/sample["image"]), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (source["height"], source["width"]):
            raise ValueError("Original sampled PNG cannot be decoded at source geometry")
        rows.append({
            "source_frame": sample["source_frame"], "sample_id": key,
            "source_frame_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "source_png_sha256": sample["image_sha256"],
            "ball_reference": reference["visibility"], "ball_result": ball_result,
            "ball_reference_center": reference["center"],
            "ball_reference_uncertainty_radius_px": reference["uncertainty_radius_px"],
            "ball_center_error_pixels": ball["center_error_pixels"],
            "ball_uncertainty_boundary_sensitive": ball["reference_uncertainty_overlaps_correctness_boundary"],
            "controller_reference": control_refs[key], "controller_result": controller_result,
            "controller_exclusion_reason": owner if controller_result == "uncertain" else None,
            "no_controller_result": no_controller,
        })
    return {
        "schema": "video_quality_review024", "source_id": source["id"],
        "source_sha256": source["source_sha256"], "fps": source["source_fps"],
        "source_start_frame": source["start_frame"], "processed_frames": source["count"],
        "timeline_sha256": digest(runtime["files"]["timeline"]),
        "reviewer": REVIEWER, "reference_is_human": False,
        "status": "locked", "locked": True, "blinded": True,
        "center_tolerance_pixels": CENTER_TOLERANCE_PX, "samples": rows,
        "provenance": provenance, "inputs": provenance.get("inputs", {}),
        "raw_labels_locked_at": provenance.get("raw_labels_locked_at"),
        "derived_at": provenance.get("derived_at"),
        "limits": "Derived after raw assistant control/ball label lock and frozen NN comparison; nonhuman, nonindependent sample evidence only. Uncertain/keeper/overlapping-box exclusions never become false judgments.",
    }


def score(manifest_file, protocol_file, predictions_file, locked_dir, output):
    import pandas as pd
    locked_dir, output = Path(locked_dir).resolve(), Path(output).resolve()
    quality_dir = output.with_name(output.stem+"_quality_reviews")
    if output.exists() or quality_dir.exists():
        raise FileExistsError("An earlier scored report is preserved")
    ball_file = locked_dir/"ball_reference.json"; control_file = locked_dir/"control_review.json"
    review = read_json(ball_file)
    sources, samples = validate_ball_lock(review, manifest_file, protocol_file, predictions_file, control_file)
    # Only this postcommitment section opens actual NN outputs.
    control = evaluate_control(manifest_file, control_file, predictions_file)
    _, _, _, _, runtimes = _frozen(manifest_file, predictions_file)
    by_source = {}
    for sid in sources:
        table = pd.read_csv(runtimes[sid]["files"]["ball_csv"])
        annotations = [r for r in review["annotations"] if r["source_id"] == sid]
        by_source[sid] = score_ball(table, annotations)
    count_keys = ("reviewed_samples", "visible_annotated_frames", "correct_centers", "wrong_centers_on_visible_frames",
                  "missed_visible_frames", "reviewed_not_visible_frames", "false_visible_on_not_visible_frames",
                  "uncertain_frames_excluded", "uncertainty_boundary_sensitive_samples")
    total = {key: sum(r[key] for r in by_source.values()) for key in count_keys}
    correct, wrong, visible, absent = (total[k] for k in ("correct_centers", "wrong_centers_on_visible_frames", "visible_annotated_frames", "reviewed_not_visible_frames"))
    total.update(visible_frame_recall=correct/visible if visible else None,
                 conditional_visible_center_precision=correct/(correct+wrong) if correct+wrong else None,
                 observed_coverage_on_reference_visible=(correct+wrong)/visible if visible else None,
                 missing_visible_rate=total["missed_visible_frames"]/visible if visible else None,
                 wrong_visible_rate=wrong/visible if visible else None,
                 false_visible_rate=total["false_visible_on_not_visible_frames"]/absent if absent else None,
                 center_tolerance_pixels=CENTER_TOLERANCE_PX)
    result = {"schema": "blinded_match_review_evaluation024", "evaluated_at": now(),
              "reviewer": REVIEWER, "reference_is_human": False,
              "evidence_classification": "assistant_or_nonindependent_development_review_only",
              "global_match_accuracy_established": False, "temporally_independent_samples_assumed": False,
              "control": control, "ball": {"totals": total, "by_source": by_source},
              "input_sha256": {str(Path(p).resolve()): digest(p) for p in
                  (manifest_file, protocol_file, predictions_file, ball_file, control_file)},
              "limits": "Two selected games, 20 correlated fixed samples per750frameclip. No independent human validation, full-match accuracy, official possession accuracy, or player identity accuracy established."}
    quality_dir.mkdir(parents=True)
    evidence_file = quality_dir/"scored_evidence.json"
    # Keep this scored payload separate to avoid a circular hash between a
    # derivative and the final report that inventories derivative hashes.
    write_new(evidence_file, result)
    evidence_inputs = {
        "manifest": manifest_file, "protocol": protocol_file, "predictions": predictions_file,
        "raw_control_review": control_file, "raw_control_audit": locked_dir/"control_review_audit.json",
        "raw_ball_reference": ball_file, "raw_lock_manifest": locked_dir/"lock_manifest.json",
        "evaluation": evidence_file,
    }
    provenance = dict(manifest_path=str(Path(manifest_file).resolve()),
        raw_labels_locked_at=review["locked_at"], derived_at=now(),
        inputs={key: {"path": str(Path(p).resolve()), "sha256": digest(p)} for key, p in evidence_inputs.items()})
    derivatives = {}
    for sid, source in sources.items():
        derivative = quality_review(source, [s for s in samples.values() if s["source_id"] == sid],
            [r for r in review["annotations"] if r["source_id"] == sid], by_source[sid], control,
            runtimes[sid], provenance)
        derivatives[sid] = derivative
    result["quality_review_files"] = {}
    for sid, derivative in derivatives.items():
        target = quality_dir/(sid+".json")
        write_new(target, derivative)
        result["quality_review_files"][sid] = {"path": str(target), "sha256": digest(target)}
    write_new(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare"); prep.add_argument("--plan", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    for command in ("lock", "score"):
        p = sub.add_parser(command)
        p.add_argument("--manifest", type=Path, required=True); p.add_argument("--protocol", type=Path, required=True)
        p.add_argument("--predictions", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
        if command == "lock":
            p.add_argument("--control-parts", type=Path, nargs="+", required=True)
            p.add_argument("--ball-parts", type=Path, nargs="+", required=True)
        else:
            p.add_argument("--locked-dir", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "prepare":
        result = prepare(a.plan, a.output)
    elif a.command == "lock":
        result = lock(a.manifest, a.protocol, a.predictions, a.control_parts, a.ball_parts, a.output)
    else:
        result = score(a.manifest, a.protocol, a.predictions, a.locked_dir, a.output)
    print(json.dumps({"schema": result["schema"], "output": str(a.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
