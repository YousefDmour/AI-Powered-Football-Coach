"""Quality reports must stay tied to actual media, predictions and review scope."""
from copy import deepcopy
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import shutil
import subprocess
import threading

import cv2
import numpy as np
import pytest

from live.dashboard import DashboardHTTPServer, DashboardSession, handler_for
from tests.test_live import event
from vision.quality_report import build_quality_report, digest, load_quality_report
from vision.video_dashboard import load_timeline


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    source = tmp_path / "original.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    assert writer.isOpened()
    for index in range(5):
        image = np.full((64, 64, 3), 25 + index * 30, dtype=np.uint8)
        cv2.circle(image, (20 + index, 35), 5, (255, 0, 0), -1)
        writer.write(image)
    writer.release()
    people_dir, balls_dir, bundle = (tmp_path / key for key in ("players", "ball", "bundle"))
    for directory in (people_dir, balls_dir, bundle):
        directory.mkdir()
    people, balls = people_dir / "tracks.csv", balls_dir / "ball_tracks.csv"
    people.write_text("source_frame,time_seconds,track_id,team,x1,y1,x2,y2\n" + "".join(
        f"{n},{n/10},p,team_a,10,10,30,60\n" for n in range(5)), encoding="utf-8")
    balls.write_text("source_frame,time_seconds,state,x,y\n" + "".join(
        f"{n},{n/10},observed,20,60\n" if n < 4 else f"{n},{n/10},unknown,,\n"
        for n in range(5)), encoding="utf-8")
    shared = dict(source=str(source), source_sha256=digest(source), source_fps=10,
                  source_start_frame=0, processed_frames=5)
    write(people_dir / "summary.json", dict(shared, stride=1))
    write(balls_dir / "summary.json", dict(shared, cached_players_csv=str(people)))
    timeline = load_timeline(people, balls)
    write(bundle / "data.json", timeline)
    (bundle / "clip.webm").write_bytes(b"delivered encoded video fixture")
    binding = dict(source_sha256=digest(source), source_fps=10, source_start_frame=0,
                   processed_frames=5, timeline_sha256=digest(bundle / "data.json"))
    manifest = dict(schema="video_processing_timing024", **binding,
                    timing=dict(end_to_end_wall_seconds=2,
                                stages=dict(players=.3, ball=.4, bundle=.5)))
    timing = tmp_path / "timing.json"
    write(timing, manifest)
    return dict(source=source, people=people, balls=balls, bundle=bundle, timeline=timeline,
                manifest=manifest, timing=timing, root=tmp_path)


def build(run, review=None, **kwargs):
    return build_quality_report(run["bundle"], run["timing"], review,
        players_csv=run["people"], ball_csv=run["balls"], **kwargs)


def reviewed(run, *, uncertain=False):
    samples = []
    cap = cv2.VideoCapture(str(run["source"]))
    for n, (ball, controller) in enumerate(zip(
        ("correct", "uncertain", "correct", "wrong", "missing"),
        ("abstained", "uncertain", "correct", "wrong", "abstained"),
    )):
        ok, image = cap.read()
        assert ok
        samples.append(dict(source_frame=n, source_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                            ball_result="uncertain" if uncertain else ball,
                            controller_result="uncertain" if uncertain else controller,
                            controller_exclusion_reason="owner_geometry_ambiguous" if n == 1 else None))
    cap.release()
    value = dict(schema="video_quality_review024", source_sha256=digest(run["source"]),
                 fps=10, source_start_frame=0, processed_frames=5,
                 timeline_sha256=digest(run["bundle"] / "data.json"),
                 reviewer=dict(type="assistant", independent=False), status="locked", blinded=True,
                 samples=samples)
    path = run["root"] / "review.json"
    write(path, value)
    return path


def test_pending_coverage_is_never_accuracy_and_timing_is_actual_processing(run):
    report = build(run)
    assert report["measurement_coverage"]["ball"] == dict(observed_frames=4, unreported_frames=1,
                                                          total_frames=5, fraction=.8)
    assert report["review"]["metrics_available"] is False
    assert report["review"]["ball"] is None and report["review"]["controller"] is None
    assert report["timing"]["processing_fps"] == 2.5
    assert report["fps"] == 10
    assert report["timing"]["real_time_factor"] == 4
    assert report["clip_duration_seconds"] == .5
    assert load_quality_report(run["bundle"]) == report


@pytest.mark.parametrize("field,value", [("source_sha256", "0"*64), ("source_start_frame", 1),
                                          ("processed_frames", 4), ("source_fps", 25),
                                          ("timeline_sha256", "1"*64)])
def test_timing_from_another_source_window_or_prediction_run_is_rejected(run, field, value):
    run["manifest"][field] = value
    write(run["timing"], run["manifest"])
    with pytest.raises(ValueError, match="mismatch"):
        build(run)
    assert not (run["bundle"] / "quality.json").exists()


def test_csv_mutation_is_rejected_even_when_original_source_and_window_match(run):
    run["balls"].write_text(run["balls"].read_text().replace("observed,20,60", "observed,21,60"))
    with pytest.raises(ValueError, match="CSV reconstruction"):
        build(run)


def test_original_source_hash_must_match_even_without_csv_reconstruction(run):
    run["source"].write_bytes(b"changed source bytes")
    with pytest.raises(ValueError, match="source hash mismatch"):
        build_quality_report(run["bundle"], run["timing"], source_path=run["source"])


@pytest.mark.parametrize("invalid", ["schema", "negative_wall", "overlapping_stages", "nan_stage"])
def test_invalid_or_incoherent_timing_is_rejected(run, invalid):
    manifest = run["manifest"]
    if invalid == "schema": manifest["schema"] = "unverified_timing"
    elif invalid == "negative_wall": manifest["timing"]["end_to_end_wall_seconds"] = -1
    elif invalid == "overlapping_stages": manifest["timing"]["stages"]["players"] = 3
    else: manifest["timing"]["stages"]["players"] = float("nan")
    write(run["timing"], manifest)
    with pytest.raises(ValueError, match="timing schema|wall seconds|exceed|stage"):
        build(run)


def test_sample_metrics_exclude_ambiguity_and_count_controller_abstention_in_denominator(run):
    pending_path = run["bundle"] / "quality.pending.json"
    pending = build(run, output=pending_path)
    report = build(run, reviewed(run))
    review = report["review"]
    assert review["status"] == "development_review_sample_measured"
    assert review["reviewer_type"] == "assistant" and not review["independent"]
    assert review["ball"]["visible_samples"] == 4
    assert review["ball"]["missing_rate"] == .25
    assert review["ball"]["wrong_rate"] == .25
    assert review["controller"]["scorable_samples"] == 4
    assert review["controller"]["accuracy"] == .25
    assert review["controller"]["conditional_precision"] == .5
    assert review["controller_exclusion_counts"] == {"owner_geometry_ambiguous": 1}
    assert json.loads(pending_path.read_text()) == pending
    assert load_quality_report(run["bundle"]) == report
    assert not list(run["bundle"].glob("quality-*.tmp"))


def test_all_uncertain_review_leaves_accuracy_unavailable(run):
    report = build(run, reviewed(run, uncertain=True))
    assert report["review"]["reviewed_samples"] == 5
    assert report["review"]["metrics_available"] is False
    assert report["review"]["ball"] is None and report["review"]["controller"] is None
    assert load_quality_report(run["bundle"]) == report


def test_review_evidence_inventory_is_hash_verified_and_preserved(run):
    path = reviewed(run)
    review = json.loads(path.read_text())
    evidence = run["root"] / "locked_reference.json"
    write(evidence, dict(status="locked", labels="fixed synthetic fixture"))
    review["inputs"] = dict(raw_ball_reference=dict(path=str(evidence), sha256=digest(evidence)))
    write(path, review)
    report = build(run, path)
    assert report["review"]["inputs"] == review["inputs"]
    write(evidence, dict(status="changed"))
    with pytest.raises(ValueError, match="evidence hash mismatch"):
        build(run, path)


@pytest.mark.parametrize("tamper", ["schema", "coverage", "pending_accuracy", "throughput"])
def test_servable_report_rejects_schema_fabricated_accuracy_and_inconsistent_counts(run, tamper):
    report = build(run)
    if tamper == "schema": report["schema"] = "another_report"
    elif tamper == "coverage": report["measurement_coverage"]["ball"]["observed_frames"] = 5
    elif tamper == "pending_accuracy": report["review"]["controller"] = dict(accuracy=.99)
    else: report["timing"]["processing_fps"] = report["fps"]
    write(run["bundle"] / "quality.json", report)
    with pytest.raises(ValueError, match="schema|coverage|Pending|timing ratios"):
        load_quality_report(run["bundle"])


@pytest.mark.parametrize("tamper", ["source", "timeline", "frame", "duplicate", "contradiction"])
def test_review_must_bind_source_exact_predictions_and_original_decoded_frames(run, tamper):
    path = reviewed(run)
    review = json.loads(path.read_text())
    if tamper == "source": review["source_sha256"] = "f"*64
    elif tamper == "timeline": review["timeline_sha256"] = "e"*64
    elif tamper == "frame": review["samples"][2]["source_frame_sha256"] = "d"*64
    elif tamper == "duplicate": review["samples"][2]["source_frame"] = 1
    else: review["samples"][4]["ball_result"] = "correct"
    write(path, review)
    with pytest.raises(ValueError, match="mismatch|duplicate|contradicts"):
        build(run, path)


def test_real_http_quality_route_rejects_stale_reports_and_old_bundle_is_graceful(run):
    report = build(run)
    session = DashboardSession([event(1, 0)], clock=lambda: 0)
    server = DashboardHTTPServer(("127.0.0.1", 0), handler_for(session, run["bundle"]))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    def get(path):
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    try:
        status, body = get("/vision/quality.json")
        assert status == 200 and json.loads(body) == report
        status, body = get("/vision")
        assert status == 200 and b'id="quality-status"' in body
        timeline = deepcopy(run["timeline"])
        timeline["frames"][4]["team_a"] += 1
        write(run["bundle"] / "data.json", timeline)
        status, body = get("/vision/quality.json")
        assert status == 409 and b"mismatch" in body
        (run["bundle"] / "quality.json").unlink()
        assert get("/vision/quality.json")[0] == 404
        assert get("/vision/data.json")[0] == 200
    finally:
        connection.close()
        server.shutdown(); server.server_close(); thread.join(timeout=5)


@pytest.mark.parametrize("measured", [False, True])
def test_dashboard_renders_provenance_and_prefix_export_contains_no_future_quality_counts(run, measured):
    if shutil.which("node") is None:
        pytest.skip("Node is unavailable for browser-script integration")
    review_path = reviewed(run) if measured else None
    if measured:
        reference = json.loads(review_path.read_text())
        # A measured current assignment in an independently labelled no-control
        # case must appear as a false assignment, outside the owner denominator.
        reference["samples"][3]["controller_result"] = "uncertain"
        reference["samples"][3]["no_controller_result"] = "false_assignment"
        write(review_path, reference)
    report = build(run, review_path)
    fixture = run["root"] / "ui.json"
    write(fixture, dict(bundle=run["timeline"], quality=report))
    script = r'''
const fs = require('node:fs'); const vm = require('node:vm');
const fixture = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const nodes = {}; let exported;
const get = id => nodes[id] ||= {textContent:'', hidden:false, value:0, listeners:{},
  addEventListener(name, callback) { this.listeners[name] = callback; }};
get('vision-video').currentTime = 0; get('vision-video').duration = fixture.bundle.frames.length / fixture.bundle.fps;
const context = {document:{getElementById:get, createElement:()=>({click(){}})},
 window:{location:{hash:''}}, console, setTimeout:callback=>callback(),
 Blob:class {constructor(parts){this.parts=parts;}},
 URL:{createObjectURL(blob){exported=JSON.parse(blob.parts[0]); return 'blob:test';}, revokeObjectURL(){}},
 fetch:async path=>({ok:true,status:200,json:async()=>path.includes('quality')?fixture.quality:fixture.bundle})};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), context);
setImmediate(()=>setImmediate(()=>{
 get('vision-video').listeners.loadedmetadata(); get('vision-export').listeners.click();
 console.log(JSON.stringify({status:get('quality-status').textContent, controller:get('quality-controller').textContent, noController:get('quality-no-controller').textContent,
 source:get('quality-source').textContent, throughput:get('quality-throughput').textContent, exported}));
}));
'''
    asset = Path(__file__).resolve().parents[1] / "live" / "web" / "vision.js"
    completed = subprocess.run(["node", "-e", script, str(asset), str(fixture)], capture_output=True, text=True, check=True,
                               encoding="utf-8")
    rendered = json.loads(completed.stdout)
    assert "تصوير" in rendered["source"] and "2.50" in rendered["throughput"]
    if measured:
        assert "المساعد" in rendered["status"] and "(1/3)" in rendered["controller"]
        assert "(1/1)" in rendered["noController"]
    else:
        assert "بانتظار" in rendered["status"] and rendered["controller"] == "غير مقاسة"
        assert rendered["noController"] == "غير مقاسة"
    exported = rendered["exported"]
    assert len(exported["frames"]) == 1 and exported["through_source_frame"] == 0
    assert not {"quality", "review", "timing", "measurement_coverage"}.intersection(exported)
