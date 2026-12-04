# AI-Powered Football Coach

Graduation-project prototype for match statistics and coaching support.
Reports and simulated live analysis use recorded event JSON. Video detection
and tracking are separate experiments. Connection to a real event feed and
video-based event recognition are future work.

## Project layout

```text
analysis/              Match and player analysis
data_layer/            Event loading and player statistics
recommendation/        Rule-based coaching recommendations
visualization/         Console player reports
vision/                Person detection and anonymous tracking
live/                  Incremental statistics, replay clock, live coaching alerts
tests/                 Automated regression tests
data/events/           Match-event JSON (15946.json)
data/videos/           Local source videos (match.mp4, sample.mp4)
models/                Local YOLO weights (yolov8n.pt, yolov8m.pt)
outputs/vision/        Generated images, tracking videos, CSVs, experiment logs
docs/                  Project history
project_paths.py       Shared absolute default asset paths
main.py                Report entry point
```

Videos, model weights, generated outputs, and the virtual environment remain
local and are ignored by Git. The existing named baseline experiment is retained
in `outputs/vision/`. Keep `data/events/15946.json` with the project.
The event JSON and local videos are separate inputs; synchronization is not
implemented.

## Run on Windows (PowerShell)

From the project directory, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m analysis.analysis
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

For a new environment, create it with `python -m venv .venv`, then install
`requirements.txt` for reports and tests, or `requirements-vision.txt` for the
additional video tools:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional: person detection and tracking
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
.\.venv\Scripts\python.exe -m vision.detect_players
.\.venv\Scripts\python.exe -m vision.track_players --tag baseline --max-frames 250
```

Vision commands expect `data/videos/sample.mp4` and `models/yolov8n.pt`.
Tracking accepts `--video` and `--model` to select other assets, for example
`--model models/yolov8m.pt`. Default paths work independently of the working
directory; explicitly supplied relative paths are relative to the caller.
YOLO labels people and tracker IDs are anonymous; these outputs do not yet
identify named players or recognize passes and shots.

For the new shirt-color and tracking experiment, run:

```powershell
.\.venv\Scripts\python.exe -B -m vision.team_tracking
```

This uses the existing `models/yolov8m.pt` quality configuration and writes a
colored 8-second video, tracking CSV, and summary to
`outputs/vision/team_tracking/quality/`. It distinguishes dark and white kits,
flags yellow-shirt officials as candidates, and leaves ambiguous detections
unknown. The profile is calibrated to the sample clip. See
[the experiment report](docs/team_tracking.md) for repeatable commands, the
comparison, annotation limits, and the CPU speed tradeoff.

For observed-only ball tracking on the same sample, with the cached team overlay:

```powershell
.\.venv\Scripts\python.exe -B -m vision.track_ball --players-csv outputs/vision/team_tracking/quality/tracks.csv
```

Outputs go to `outputs/vision/ball_tracking/quality/`. Missing or ambiguous ball
positions stay unknown and break the drawn trail. See
[the ball experiment report](docs/ball_tracking.md) for the evaluation, calibration
assumptions, commands and limitations. This does not count video passes or infer
possession.

A frozen follow-up test on original frames 300ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“539 found correct ball positions
on 9/18 visible samples (50%), so the project does not yet pass its prototype
gate for possession estimates. See [the validation report](docs/validation_300_539.md)
for the unchanged settings, reviewed labels, identity checks and repeat commands.

The nine misses now have a [diagnostic review](docs/ball_miss_review.md).
Open the self-contained `outputs/vision/ball_miss_review/index.html` in a browser
to compare original crops, current annotations and pre-filter detections, and
export review notes without changing the frozen annotations.

Dependency files list direct requirements without version pins. The existing
environment is preserved; installing on a new Python/platform combination may
require compatible PyTorch and OpenCV versions.

## Video dashboard

The dashboard's video page plays a locally processed clip with synchronized counts of visible detections by shirt team. It marks the ball as unknown when the tracker has no confirmed observation for that frame.

Generate matching tracks and a browser-ready WebM bundle from the sample clip:

```powershell
$python = './.venv/Scripts/python.exe'
& $python -B -m vision.team_tracking --output outputs/vision/video_dashboard/players
& $python -B -m vision.track_ball --players-csv outputs/vision/video_dashboard/players/tracks.csv --output outputs/vision/video_dashboard/ball
& $python -B -m vision.video_dashboard
& $python -B main.py --dashboard --port 8784
```

Open the dashboard's video tab at http://127.0.0.1:8784/vision. To reproduce the trained ball model used in the demo, add `--model outputs/ball_training/pilot_003_hard_negatives/training/weights/best.pt --ball-class 0 --imgsz 960` to the ball-tracking command. Bundle preparation requires a new destination at `outputs/vision/video_dashboard/bundle`.

### Ball tracking at two input sizes

The ball tracker accepts `--search association` to associate detections across four frames.
Use `--search association_dual` with `--imgsz 960` to maintain a second association at
1280 and use its measured detection when the first association has no position.
To reproduce the reviewed minute, run the ball tracker with the trained ball weights
and the aligned player tracks from the minute experiment.

```powershell
& $python -B -m vision.track_ball --video outputs/vision/video_dashboard_minute_001/segment.mp4 --players-csv outputs/vision/video_dashboard_minute_001/players/tracks.csv --model outputs/ball_training/pilot_003_hard_negatives/training/weights/best.pt --ball-class 0 --imgsz 960 --max-frames 600 --search association_dual --output outputs/vision/video_dashboard_minute_001/ball_dual
& $python -B -m vision.video_dashboard --players outputs/vision/video_dashboard_minute_001/players/tracks.csv --ball outputs/vision/video_dashboard_minute_001/ball_dual/ball_tracks.csv --output outputs/vision/video_dashboard_minute_001/bundle_dual
& $python -B -m live.dashboard --port 8795 --vision-bundle outputs/vision/video_dashboard_minute_001/bundle_dual
```

## Simulated live match analysis

### Local Arabic dashboard

```powershell
.\.venv\Scripts\python.exe -B main.py --dashboard
```

Open `http://127.0.0.1:8765` in a browser. If that port is occupied, use
`--port 8766`. No new dependencies are needed. The server binds only to this
computer. Stop it with Ctrl+C.

The Arabic dashboard starts paused and uses the same Python replay engine:

- Play/pause, reset, and speed selection from 1x to 600x.
- Cumulative team statistics, match clock, event progress, and player statistics.
- Evidence-backed recommendations separated into new and previously reviewed
  notes. Moving notes to history is local to the current browser tab and does
  not delete them from export.
- Download the current statistics and full alert history as JSON, including
  whether playback has completed.

One replay is shared by all tabs connected to the same server. Refreshing the
page preserves its state; restarting the server starts a new session. Playback
uses elapsed server time while running and catches up when requested again,
including after a browser tab has been inactive. The dashboard does not connect
to a live video or external event provider.

### Terminal playback

```powershell
# Roughly 2 match minutes per second, updating the terminal once a second
.\.venv\Scripts\python.exe -B main.py --live --speed 120

# Process the whole match immediately and export the final totals and alerts
.\.venv\Scripts\python.exe -B main.py --live --speed 0 --export outputs/live/final.json

# Tests, with temporary test files kept inside the workspace
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp=outputs/test-temp
```

In an interactive Windows terminal: **Space** pauses/resumes, **+** doubles
speed, **-** halves speed, and **q** stops playback. Ctrl+C also stops.
`--refresh` changes the terminal display interval in real seconds. Export on
stop contains only the events already delivered and marks the replay incomplete.
The module entry point `python -m live.cli` accepts the same options without
`--live`.

The scoreboard shows cumulative passes, completion rate, shots, shots on target,
and shot goals. Counts are also maintained per player, available in JSON export.
Own goals, shootout-specific scoring, possession estimates, and named-player video
identification are not implemented in this first version. Missing attempt counts
display as N/A rather than implying poor accuracy.

New live recommendations use the last 10 minutes of delivered play, with:

| Rule | Minimum attempts in window | Alert below |
| --- | --- | --- |
| Passing | 20 passes | 80% completed |
| Shooting | 5 shots | 35% on target |
| Defending | 10 tackles + interceptions | 50% successful |

Each alert includes its match time and supporting counts. The same team/rule
can alert at most once every 5 minutes of simulated play. These thresholds are
experimental coaching hypotheses, not trained tactical predictions. The existing
offline drill recommendations remain a separate baseline.

The replay reads the source file in advance for scheduling, but sends one due
event at a time to `MatchState`. Analysis and recommendations never receive future
events. Delivery follows period-local timestamps; the next period begins after
the previous period's last recorded event. Halftime waiting is skipped, while
the displayed clock uses the provider's match minute and second. Input must be
chronological; repeated event IDs are ignored by analysis.

## Small-ball refinement experiment

Overlapping tiles improved sampled development recall from 9/18 to 11/18, and
prospective same-video recall from 2/10 to 4/10. This remains experimental and
below the validation gate; measured serial ball processing is 0.72 FPS excluding
people. See [method, provenance and limitations](docs/ball_refinement.md).

## Ball training data review

The first local 200-image batch has an Arabic box-labeling page with zoom,
local progress, JSON backup and a validated YOLO staging importer. See
[review instructions and commands](docs/ball_dataset.md).

The [ball experiment guide](docs/ball_experiments.md) records the single-match
and multi-match training runs, the tests on consecutive frames, and the
filter and distractor comparisons. Experiment commands live in
`experiments/ball/`; source media, weights and generated results are local.

## Ball recovery research and optional backends

See [the recovery experiments](docs/ball_recovery_007.md) for the new complementary
YOLO mode, the published SoccerNet Faster R-CNN backend, per-frame measurements,
and the expanded training dataset. These remain evaluated experiments; performance
on a short reviewed local clip must not be interpreted as complete match accuracy.

For a local clip, use the video replay pipeline to generate synchronized player
and ball tracks and a dashboard bundle. Choose a new output directory.

```powershell
.venv/Scripts/python.exe -m vision.process_replay path/to/video.mp4 outputs/vision/new_replay --frames 600
.venv/Scripts/python.exe -m live.dashboard --vision-bundle outputs/vision/new_replay/bundle
```

Open http://127.0.0.1:8765/vision. Team assignment uses the existing shirt color
profiles. The video dashboard shows tracking coverage over up to ten seconds
ending at the displayed frame. Its 80% coverage prompt flags interrupted tracking
for review. Coverage measures reported locations and cannot measure correctness.
The video workflow processes a file before playback. The separate event replay
powers the match statistics and tactical recommendations from recorded events.

The replay pipeline now includes conservative [large-ball closeup recovery](docs/ball_closeup_recovery.md).
Use `--no-closeup-recovery` for a baseline comparison. This adds measured ball
positions without treating airborne balls as confirmed possession.

The video workflow now includes [causal visible-control estimates](docs/visible_control.md),
with player ownership, abstention reasons, resolved-time coverage and prefix export.
These remain experimental and are separate from official match possession and
the event-data recommendation engine.

[Additional near-ball person detection](docs/control_context.md) now rejects
ambiguous control caused by overlapping opponents or a partly hidden goalkeeper.
Use `--no-control-context` with the replay pipeline to disable the extra inference.


## Optional confirmed ball recovery using two checkpoints

The replay pipeline supports `--ball-fusion`. The existing medium detector
keeps priority. The expanded medium checkpoint can recover missing positions
only after three consecutive measured outputs with confidence >= 0.2 and
steps <= 85 source pixels. Both streams advance on every frame. Scene cuts,
missing measurements, and discontinuous frame numbers reset confirmation.
This doubles detector inference and remains an offline experimental option.

```powershell
.venv/Scripts/python.exe -m vision.process_replay path/to/video.mp4 outputs/vision/new_fused_replay --frames 600 --ball-fusion
```

On nine previously reviewed development/evaluation cases, no correct-center
count fell and no scored wrong-center/absence error increased. SNMOT-187 rose
from 63 to 118 correct centers out of 281 annotated visible frames, retaining
three baseline wrong centers. SNMOT-128 rose from 42 to 49; the local reviewed
sample remained 31/31. These are development results, not independent full-match
accuracy. The paired checkpoint hashes and measured runtime are saved in the
output summary. Raw candidates from both models are logged for diagnostics.

Reproduce the saved-output fusion comparison with:

```powershell
.venv/Scripts/python.exe -m experiments.ball.evaluate_fusion_011
```

See `outputs/vision/fusion_011/report.json` for individual cases, and
`outputs/vision/fusion_011/index.html` for the provider-reference video review.


With `--ball-fusion`, the replay pipeline now defaults to deferred recovery
inference (`--fusion-policy demand`). The recovery detector skips primary-observed
frames. When needed, it reconstructs up to six past measured frames, preserving
the four-frame association history and three-frame fusion confirmation. This
uses no future frames and never retroactively changes emitted positions.
Use `--fusion-policy full` to run both models on every frame for comparison.
The standalone `vision.track_ball` command keeps `full` as its default policy.

A paired 600-frame local run preserved every ball state and coordinate while
reducing recovery-detector frames from 600 to 407. Ball-stage throughput rose
from 9.81 to 11.59 FPS (18.1%), with total stage time falling from 61.190 to
51.748 seconds. Warm median latency fell from 98.4 to 62.7 ms; p95 increased
from 103.9 to 142.1 ms due to deferred catch-up work. This is a single paired
measurement, includes cached-player overlays/video writing, and excludes person
inference. It is not an end-to-end real-time performance claim.

Actual inference also preserved all outputs on the 300-frame provider clip
(118 correct / 3 wrong centers; recovery detector used on 283 frames). Nine
saved-stream cases reproduce the full-fusion positions; separate tests verify
actual four-frame association behavior on 500 generated frames with cuts.
Reports are under `outputs/vision/fusion_demand_012/`; reproduce the local paired
run with `python -m experiments.ball.benchmark_demand_012 --output outputs/vision/new_speed_benchmark`.


## Targeted detection-quality audit

Fusion-enabled replay now applies a horizontal boundary guard. Boxes touching
within one source pixel of the left/right image edge abstain, while top/bottom
contact remains permitted. Use `--no-ball-edge-guard` for an original comparison.
On the development SNMOT-187 window, all three wrong centers were clipped white
advertising letters at the right edge. The guard removed those three errors
while preserving all118 correct centers. It did not fix the160 original misses.

The original failures were audited using both raw detectors at two scales:
75 missed frames had accepted near-reference proposals that were not selected,
42 were rejected by filters (40 pitch-neighborhood,2 white-appearance), and43
had no near-reference proposal at confidence0.05. Three additional wrong-center
frames complete the163 audited failures. Reference centers were used only for
offline attribution, never runtime search.

A separate fixed200-frame SNMOT-149/game8 window retained33 correct /2 wrong
centers on38 provider-visible labels;162 uncertain frames were excluded. The
31 reviewed local positives stayed31/31, and all600 local outputs were unchanged.
The edge-only reconstruction of400 prior regression frames had no scored
regression. These are development and sequence-level checks, not full-match
accuracy or independent possession evidence.

The off-pitch recovery experiment is NOT enabled in the replay pipeline. It
added3 correct development centers but increased wrong centers from2 to43 on
SNMOT-200. It remains research-only via an explicit internal mode. The standalone
CLI exposes only the validated edge mode. A camera-relative optical-flow probe
removed the extra errors but gained only one development center; it is also
not promoted.

A dedicated ROI model was trained for4 epochs using200 provider positives from
training games4/6,84 eligible reviewed negatives, and71 validation crops.
Six undersized negative source images were skipped, with no resizing/padding.
It yielded no accepted ROI additions under the fixed confirmation gates and
was not promoted. Existing global checkpoints remain the active models.

Reports, source hashes and the review video are in
`outputs/vision/accuracy_013/`. The accepted/rejected decisions are recorded in
`decision.json`; detailed model/box provenance is retained for reproducibility.


## Player detection and identity continuity

Video replay now filters measured people outside a connected pitch neighborhood and
conservatively stitches short native-ID breaks. Three fixed provider windows lost
1146 unmatched outputs without losing a matched box; development ID changes fell
from31 to29. Actual paired ball inference preserved all states/positions on1025
frames. These remain short development/regression results with anonymous IDs.

See [the player audit](docs/player_tracking_015.md) for per-clip metrics, limitations,
rejected alternatives, runtime measurements and reproduction commands. Use
`--no-player-pitch-filter` or `--no-player-id-stitch` for replay comparisons.


## Integrated fresh-sequence check

A frozen 30-second SoccerNet 191 replay now has source-verified person/ball scores,
control abstention diagnostics and a playable reference review. Person recall is
96.15%, while ball-visible recall is 37.13%; visible control resolves 9.47% of
frames. This identifies ball availability as the next priority. These are
same-game development/regression measurements, not official possession accuracy.

[The integrated checkpoint](docs/integrated_016.md) records the 263 passing tests,
replay integrity fixes, runtime limits and review commands.


## Optional patch-based ball recovery

A separately trained small patch classifier is available through
`--ball-patch-recovery` with `--ball-fusion`. It restores five adjacent correct
development frames (225 to 230 of 606), with no extra scored errors in the saved
regression cases. It adds nothing on fresh sequence192 and leaves control
coverage unchanged, so it remains off by default.

See [the patch recovery experiment](docs/non_green_ball_018.md) for training
splits, limitations, timing, model hashes, regression results and commands.

## Enhanced offline ball review (019)

Use `--ball-profile enhanced` for the measured recovery combination evaluated in019. It enables the existing007/010 stream, the validation-selected candidate classifier, and an additional019 detector only when the current stream is unobserved. Checkpoint hashes are verified before person inference. The standard profile remains the default.

```powershell
.venv/Scripts/python.exe -m vision.process_replay outputs/vision/provider_validation_187/source.mp4 outputs/vision/new_enhanced_review --frames 300 --ball-profile enhanced
```

Actual ball-stage inference on ten known regression windows added52 correct centers without additional scored errors or lost baseline observations. The legacy hard case retained its cached baseline while019/person inference was tested separately. A reserved300-frame sequence retained188 correct centers and zero wrong centers, with no improvement. These are short known-game checks, not global accuracy or full-match evidence. Additional recovery increases processing time and does not establish real-time operation.

See [the019 data and runtime report](docs/difficult_ball_019.md) for source-label audits, rejected alternatives, limits and reproduction commands. Portable profile definitions are in `config/ball_enhanced_019.json` and `config/ball_patch_019.json`; trained weights remain local.


## Blinded visible-control review (021)

A 40-case review pilot now separates the original, unannotated review images from frozen model decisions. It covers two separate 30-second windows from a known game. Human reference labels are pending; no control-accuracy percentage is available yet. The review page supports original-pixel owner clicks, context video, source-bound JSON import/export and an immutable final lock.

See [the review protocol and commands](docs/control_validation_021.md). With the local review server running, open <http://127.0.0.1:8830/>. This evaluates visible foot control and does not establish official possession or passing accuracy.


## Assistant control review and final overlay (022)

The delegated 40-case visual review is now locked and scored as assistant/non-independent development evidence. Three of 15 visible-control cases received the correct controller; the remainder expose missing/mislocalized ball measurements, conservative distance guards and confirmation delay. This is not independent match accuracy.

Normal replay preparation now renders the final causal-control highlight from original media, preserving all model decisions and adding video/timeline provenance. New videos and the detailed limits are in [the 022 report](docs/assistant_control_review_022.md). Independent human review remains pending.


## Measured control continuity (023)

Use `--control-profile temporal` to extend only the exact owner previously confirmed by the standard policy, with current measured ball/person evidence, a fixed expiry and motion/veto guards. Standard remains the default; detector inputs and ball positions are unchanged. The optional profile is available in both `vision.process_replay` and `vision.video_dashboard`.

Locked assistant development results improved from 3 to 4 correct controllers, and a separate known-game control holdout from 2 to 3, with no new reviewed errors or lost correct decisions. This is a small prototype result, not independently established match accuracy. See [the 023 protocol, rejected experiments and reproduction commands](docs/temporal_control_023.md).


## New match-group quality and performance (024)

Two new-to-recorded-experiments SoccerNet match groups were processed with fixed enhanced/temporal profiles. A locked assistant review found 30/32 correct visible ball centers, with eight unclear samples excluded. Current visible control resolved 3/6 cases and falsely assigned 4/25 no-controller cases. These selected, nonindependent sample results do not establish full-match accuracy.

The video dashboard now separates measured processing speed, full-clip coverage and reviewed quality. Full 30-second clips took 242.99 and 220.24 seconds (3.09 and 3.41 processing FPS); this is offline processing. Both videos and reports passed real desktop/mobile browser checks; the full suite passed 812 tests.

Open [SNGS-021](http://127.0.0.1:8850/vision) or [SNGS-078](http://127.0.0.1:8851/vision). See [the source audit, frozen protocol, sample denominators and reproduction commands](docs/match_validation_024.md).


## Targeted post-gap control guard (025)

The optional `--control-profile guarded` preserves the existing temporal controller and withholds an old retained-radius assignment only when measured ball/foot separation grows after a gap. Development false assignments fell4→3/25 without losing a sampled correct controller. Across3,900 known frames only two unsupported assignments were removed; the earlier blanket/velocity candidates were rejected.

Two separate same-game sequence checks preserved their baseline results. The active-play stress sample still resolved only1/10 scorable controllers, so this is a narrow experimental bug fix and controller coverage remains inadequate for reliable match statistics. All860 software tests and real desktop/mobile review-video checks passed; these do not establish visual accuracy.

Open [the corrected206 frame](http://127.0.0.1:8852/vision#f206) or [the preserved243 controller](http://127.0.0.1:8852/vision#f243). See [the025 protocol, rejected candidates, raw-label chronology and limitations](docs/control_reacquisition_025.md). The new video reuses cached measurements, so no fresh full-pipeline processing speed is claimed.


## Optional current-pose head filter (026)

The opt-in cache postprocessor withholds persistent head-like false ball points using current anatomical pose and wrist protection. It creates no replacement positions and preserves existing replay defaults. Nine known cases retained 1,645 correct centers; a separate 300-frame sequence from a known match retained 238 correct centers while wrong centers fell 18 to 17 and missing centers rose 44 to 45.

This is a narrow research result: it does not recover missing balls or establish independent full-match accuracy or real-time operation. See [the frozen decisions, rejected V1, optional commands, cache provenance and measured limits](docs/ball_head_filter_026.md).

## Detached candidate-flow diagnosis (027)

An optional observer now records raw and filtered detector pools without changing frozen tracking rules. Source and emission frames distinguish current measurements from deferred history; every audited run must preserve the original ball CSV byte for byte. This is diagnostic evidence, not a recovery or accuracy improvement. See [the 027 method, commands and verification](docs/candidate_flow_027.md).
