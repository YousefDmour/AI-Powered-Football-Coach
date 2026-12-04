"""Phase024 labels remain blind, source-bound and distinct from unknown/absence."""
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from experiments.possession import review_match024 as review


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixed_plan(tmp_path):
    sources = []
    samples = []
    for sid, offset in (("game_a", 0), ("game_b", 100)):
        path = tmp_path/(sid+".mp4"); path.write_bytes(sid.encode())
        sources.append(dict(id=sid, video=str(path), source_sha256=review.digest(path),
                            start_frame=offset, count=750, fps=25,
                            team_labels=dict(team_a="dark shirts", team_b="white shirts")))
        samples += [dict(id=f"{sid}_{i:02}", source_id=sid, source_frame=n)
                    for i, n in enumerate(review.uniform_frames(offset))]
    return dict(schema="control_review_plan021", sources=sources, samples=samples)


def test_uniform_sample_rule_is_fixed_to_original_frame_bin_centers(tmp_path):
    plan = fixed_plan(tmp_path)
    sources, samples = review.fixed_sample_plan(plan, tmp_path)
    assert len(sources) == 2 and len(samples) == 40
    assert review.uniform_frames() == [18, 56, 93, 131, 168, 206, 243, 281, 318, 356,
                                      393, 431, 468, 506, 543, 581, 618, 656, 693, 731]
    plan["samples"][0]["source_frame"] = 19
    with pytest.raises(ValueError, match="uniform"):
        review.fixed_sample_plan(plan, tmp_path)


def artifacts(tmp_path):
    plan = fixed_plan(tmp_path)
    sources = []; samples = []
    for raw in plan["sources"]:
        source = {k: raw[k] for k in ("id", "source_sha256", "start_frame", "count", "team_labels")}
        source.update(source_fps=25, width=96, height=80)
        sources.append(source)
    for raw in plan["samples"]:
        image = tmp_path/(raw["id"]+".png")
        assert cv2.imwrite(str(image), np.full((80, 96, 3), (5, 90, 5), np.uint8))
        samples.append(dict(raw, width=96, height=80, time_seconds=raw["source_frame"]/25,
                            image=image.name, image_sha256=review.digest(image), context=[]))
    manifest_file = tmp_path/"manifest.json"
    write(manifest_file, dict(schema="blind_control_review021", version=1, sources=sources, samples=samples))
    protocol_file = tmp_path/"protocol.json"
    write(protocol_file, dict(schema="blinded_match_review_protocol024",
        created_at=(datetime.now(timezone.utc)-timedelta(minutes=4)).isoformat(),
        review_manifest_sha256=review.digest(manifest_file),
        sample_frames={s["id"]: review.uniform_frames(s["start_frame"]) for s in sources},
        center_tolerance_pixels=20, max_reference_uncertainty_pixels=5,
        reviewer=review.REVIEWER, reference_is_human=False))
    freeze_time = datetime.now(timezone.utc)-timedelta(minutes=3)
    predictions = tmp_path/"prediction_metadata.json"
    # Deliberately invalid model-output locations. Prelock code must never open them.
    write(predictions, dict(schema="visible_control_predictions021", frozen_before_review=True,
                           review_manifest_sha256=review.digest(manifest_file), created_at=freeze_time.isoformat(),
                           sources=[dict(files={"timeline": {"path": "NEVER_READ_BEFORE_LOCK"}})]))
    control_parts = []; ball_parts = []
    reviewed_at = (freeze_time+timedelta(minutes=1)).isoformat()
    for source in sources:
        sid = source["id"]; control_rows = []; ball_rows = []; audit = []
        for sample in samples:
            if sample["source_id"] != sid:
                continue
            shared = dict(sample_id=sample["id"], source_id=sid, source_frame=sample["source_frame"],
                          reviewed_at=reviewed_at, blinded_at_label=True)
            control_rows.append(dict(shared, category="unclear", team="unknown", owner_point=None,
                                     no_controller=False, notes="Current physical control cannot be resolved."))
            audit.append(dict(sample_id=sample["id"], confidence="low", viewed_images=[sample["image"]]))
            ball_rows.append(dict(shared, visibility="unclear", center=None, uncertainty_radius_px=None,
                                  no_point_reason="No confidently identified ball", confidence="low",
                                  viewed_images=[sample["image"]], notes="Raw frame has no confidently resolved ball center."))
        control_file = tmp_path/(sid+"_control.json"); ball_file = tmp_path/(sid+"_ball.json")
        write(control_file, dict(schema="assistant_control_part024", source_id=sid,
                                team_mapping_verified=True, team_labels=source["team_labels"],
                                annotations=control_rows, audit=audit))
        write(ball_file, dict(schema="blinded_ball_reference_part024", source_id=sid,
                             review_manifest_sha256=review.digest(manifest_file), annotations=ball_rows))
        control_parts.append(control_file); ball_parts.append(ball_file)
    return dict(manifest=manifest_file, protocol=protocol_file, predictions=predictions,
                control_parts=control_parts, ball_parts=ball_parts, sources=sources, samples=samples)


def lock(data, output):
    return review.lock(data["manifest"], data["protocol"], data["predictions"],
                       data["control_parts"], data["ball_parts"], output)


def test_raw_lock_does_not_open_prediction_outputs_and_records_nonhuman_status(tmp_path):
    data = artifacts(tmp_path); output = tmp_path/"locked"
    ball = lock(data, output)
    assert ball["reviewer"]["type"] == "assistant"
    assert ball["reviewer"]["independent"] is False and ball["reference_is_human"] is False
    assert ball["review_phase"] == "blind_locked" and ball["reveal_exposed_at"] is None
    control = review.read_json(output/"control_review.json")
    assert len(control["annotations"]) == 40
    assert all(not r["no_controller"] for r in control["annotations"])
    review.validate_ball_lock(ball, data["manifest"], data["protocol"], data["predictions"], output/"control_review.json")
    with pytest.raises(FileExistsError):
        lock(data, output)


@pytest.mark.parametrize("mutation, message", [
    (lambda p: p["annotations"].pop(), "Complete"),
    (lambda p: p["annotations"][0].update(visibility="visible"), "center point"),
    (lambda p: p["annotations"][0].update(visibility="not_visible", no_point_reason=None), "no-point"),
    (lambda p: p["annotations"][0].update(center=[10, 10]), "Nonlocalized"),
    (lambda p: p["annotations"][0].update(reviewed_at="2000-01-01T00:00:00Z"), "timestamps"),
    (lambda p: p["annotations"][0].update(viewed_images=[]), "viewed"),
    (lambda p: p["annotations"][0].update(visibility="visible", center=[10, 10], uncertainty_radius_px=6), "uncertain center"),
])
def test_ball_draft_never_coerces_unknown_or_missing_labels_into_absence(tmp_path, mutation, message):
    data = artifacts(tmp_path); path = data["ball_parts"][0]
    part = review.read_json(path); mutation(part); write(path, part)
    with pytest.raises(ValueError, match=message):
        lock(data, tmp_path/"locked")
    assert not (tmp_path/"locked").exists()


def test_unclear_control_cannot_claim_confirmed_no_controller(tmp_path):
    data = artifacts(tmp_path); path = data["control_parts"][0]
    part = review.read_json(path); part["annotations"][0]["no_controller"] = True; write(path, part)
    with pytest.raises(ValueError, match="Unclear"):
        lock(data, tmp_path/"locked")


def test_locked_ball_commitment_binds_all_labels_scope_and_raw_parts(tmp_path):
    data = artifacts(tmp_path); output = tmp_path/"locked"; ball = lock(data, output)
    changed = copy.deepcopy(ball); changed["annotations"][0]["visibility"] = "not_visible"
    with pytest.raises(ValueError, match="changed after"):
        review.validate_ball_lock(changed, data["manifest"], data["protocol"], data["predictions"], output/"control_review.json")
    part = review.read_json(data["ball_parts"][0]); part["annotations"][0]["notes"] = "edited later"
    write(data["ball_parts"][0], part)
    with pytest.raises(ValueError, match="raw ball part changed"):
        review.validate_ball_lock(ball, data["manifest"], data["protocol"], data["predictions"], output/"control_review.json")


def test_ball_metrics_use_visible_denominator_and_inclusive_twenty_pixel_boundary():
    table = pd.DataFrame([dict(source_frame=i, state=state, x=x, y=y) for i, (state, x, y) in enumerate([
        ("observed", 30, 10), ("observed", 31, 10), ("pending", None, None),
        ("observed", 10, 10), ("unknown", None, None), ("observed", 10, 10)])])
    rows = [dict(sample_id=f"s{i}", source_id="a", source_frame=i, visibility="visible",
                 center=[10, 10], uncertainty_radius_px=2) for i in range(3)]
    rows += [dict(sample_id=f"s{i}", source_id="a", source_frame=i,
                  visibility="not_visible" if i < 5 else "unclear", center=None, uncertainty_radius_px=None)
             for i in range(3, 6)]
    result = review.score_ball(table, rows)
    assert result["correct_centers"] == result["wrong_centers_on_visible_frames"] == result["missed_visible_frames"] == 1
    assert result["visible_annotated_frames"] == 3 and result["visible_frame_recall"] == pytest.approx(1/3)
    assert result["conditional_visible_center_precision"] == .5
    assert result["false_visible_rate"] == .5 and result["reviewed_not_visible_frames"] == 2
    assert result["uncertain_frames_excluded"] == 1
    assert result["uncertainty_boundary_sensitive_samples"] == 2


def test_quality_derivative_uses_pixel_sha_and_excludes_ambiguous_owner(tmp_path):
    data = artifacts(tmp_path); sample = data["samples"][0]; sid = sample["source_id"]
    source = next(s for s in data["sources"] if s["id"] == sid); key = sample["id"]
    table = pd.DataFrame([dict(source_frame=sample["source_frame"], state="observed", x=30, y=10)])
    reference = dict(sample_id=key, source_id=sid, source_frame=sample["source_frame"],
                     visibility="visible", center=[10, 10], uncertainty_radius_px=2)
    ball_score = review.score_ball(table, [reference])
    timeline = tmp_path/"timeline.json"; timeline.write_bytes(b"frozen timeline fixture")
    runtime = dict(files={"timeline": timeline}, frames={sample["source_frame"]: dict(ball=dict(x=30, y=10))})
    control = dict(details=[dict(sample_id=key, category="visible_control", owner_result="ambiguous_geometry_excluded",
                                 no_controller_result="excluded")])
    result = review.quality_review(source, [sample], [reference], ball_score, control, runtime,
                                   {"manifest_path": str(data["manifest"])})
    row = result["samples"][0]
    assert result["schema"] == "video_quality_review024" and result["status"] == "locked"
    assert result["timeline_sha256"] == review.digest(timeline)
    assert row["source_frame_sha256"] == hashlib.sha256(cv2.imread(str(tmp_path/sample["image"])).tobytes()).hexdigest()
    assert row["controller_result"] == "uncertain" and row["controller_exclusion_reason"] == "ambiguous_geometry_excluded"
    assert row["ball_result"] == "correct" and row["no_controller_result"] == "uncertain"


def test_postlock_score_writes_hash_verified_quality_inputs_without_circular_hashes(tmp_path, monkeypatch):
    data = artifacts(tmp_path); locked = tmp_path/"locked"; lock(data, locked)
    runtimes = {}; details = []
    for source in data["sources"]:
        sid = source["id"]; selected = [s for s in data["samples"] if s["source_id"] == sid]
        tracks = tmp_path/(sid+"_ball.csv")
        pd.DataFrame([dict(source_frame=s["source_frame"], state="unknown", x=None, y=None)
                      for s in selected]).to_csv(tracks, index=False)
        timeline = tmp_path/(sid+"_timeline.json"); timeline.write_bytes(sid.encode())
        runtimes[sid] = dict(files=dict(ball_csv=tracks, timeline=timeline),
                             frames={s["source_frame"]: dict(ball=None) for s in selected})
        details += [dict(sample_id=s["id"], source_id=sid, source_frame=s["source_frame"],
                         category="unclear", owner_result="excluded", no_controller_result="excluded") for s in selected]
    monkeypatch.setattr(review, "evaluate_control", lambda *args: dict(details=details))
    monkeypatch.setattr(review, "_frozen", lambda *args: (None, None, None, None, runtimes))
    result = review.score(data["manifest"], data["protocol"], data["predictions"], locked, tmp_path/"evaluation.json")
    assert result["ball"]["totals"]["reviewed_samples"] == 40
    assert result["ball"]["totals"]["uncertain_frames_excluded"] == 40
    assert result["ball"]["totals"]["visible_frame_recall"] is None
    for record in result["quality_review_files"].values():
        assert review.digest(record["path"]) == record["sha256"]
        derivative = review.read_json(record["path"])
        assert all(review.digest(r["path"]) == r["sha256"] for r in derivative["inputs"].values())
        evidence = review.read_json(derivative["inputs"]["evaluation"]["path"])
        assert "quality_review_files" not in evidence
