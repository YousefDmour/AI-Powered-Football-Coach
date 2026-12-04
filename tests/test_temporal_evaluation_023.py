"""Experiment evaluation preserves locked labels and exposes per-sample regressions."""
from copy import deepcopy
import hashlib
import json

import pytest

from experiments.possession.evaluate_temporal_023 import (
    ACCEPTANCE_PROTOCOLS, _transition_summary, acceptance, change_audit, evaluate,
    holdout_acceptance, replay_policy,
)
from vision.control_profiles import control_profile_metadata
from vision.evaluate_control_review import _runtime, digest, score_annotations
from vision.possession import Possession
from vision.temporal_control import TemporalPossession
from vision.continuity_control import ConfirmedOwnerPossession
from vision.video_dashboard import load_timeline


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(tmp_path):
    source = tmp_path / 'source.bin'; source.write_bytes(b'cached original source')
    people_dir = tmp_path / 'players'; people_dir.mkdir()
    ball_dir = tmp_path / 'ball'; ball_dir.mkdir()
    people = people_dir / 'tracks.csv'; balls = ball_dir / 'ball_tracks.csv'
    people.write_text('source_frame,time_seconds,track_id,team,x1,y1,x2,y2\n' + ''.join(
        f'{n},{n / 25},a,team_a,10,10,30,60\n' for n in range(40, 48)))
    balls.write_text('source_frame,time_seconds,state,x,y\n' + ''.join(
        f'{n},{n / 25},unknown,,\n' if n == 43 else f'{n},{n / 25},observed,20,60\n'
        for n in range(40, 48)))
    model = tmp_path / 'model.bin'; model.write_bytes(b'frozen model bytes')
    shared = dict(source=str(source), source_sha256=digest(source), source_start_frame=40,
                  processed_frames=8, source_fps=25., model=str(model), model_sha256=digest(model))
    write(people_dir / 'summary.json', dict(shared, stride=1, scene_cuts=[46]))
    write(ball_dir / 'summary.json', dict(shared, cached_players_csv=str(people), scene_cuts=[]))
    write(ball_dir / 'control_context.json', dict(source_sha256=digest(source), source_start_frame=40,
          processed_frames=8, players_sha256=digest(people), ball_sha256=digest(balls),
          records=[dict(source_frame=42, conflicts={'a': {'reason': 'current rival'}})]))
    baseline = load_timeline(people, balls)
    saved = tmp_path / 'baseline.json'; write(saved, baseline)
    spec = dict(id='clip', source_sha256=digest(source), source_fps=25., start_frame=40,
                count=8, width=96, height=80)
    paths = dict(players_csv=str(people), ball_csv=str(balls), timeline=str(saved))
    runtime = _runtime(spec, paths)
    manifest = tmp_path / 'manifest.json'
    samples = [dict(id=f's{n}', source_id='clip', source_frame=n, time_seconds=n / 25) for n in range(40, 48)]
    write(manifest, dict(schema='blind_control_review021', version=1, sources=[spec], samples=samples,
                         selection_policy='Fixed synthetic test fixture'))
    runs = tmp_path / 'runs.json'
    write(runs, dict(created_at='2020-01-01T00:00:00+00:00', sources={'clip': paths}))
    labels = [dict(sample_id=f's{n}', source_id='clip', source_frame=n, category='visible_control',
                   team='team_a', owner_point=[20, 40], no_controller=False,
                   reviewed_at='2020-01-01T00:00:01+00:00', blinded_at_label=True) for n in range(40, 48)]
    review = dict(schema='visible_control_review021', review_manifest_sha256=digest(manifest),
                  sources=[dict(id='clip', source_sha256=digest(source))],
                  reviewer=dict(id='fixture', type='assistant', independent=False, blinded=True),
                  review_phase='blind_locked', locked_at='2020-01-01T00:00:02+00:00', reveal_exposed_at=None,
                  annotations=labels, team_labels={'clip': dict(team_a='dark', team_b='white')},
                  team_mapping_verified={'clip': True})
    payload = json.dumps(review, separators=(',', ':'))
    review.update(locked_review_json=payload, locked_review_sha256=hashlib.sha256(payload.encode()).hexdigest())
    review_file = tmp_path / 'review.json'; write(review_file, review)
    return dict(baseline=baseline, runtime=runtime, manifest=manifest, review=review_file,
                runs=runs, people=people, balls=balls, saved=saved)


def test_replay_matches_baseline_with_nonzero_offset_context_cut_and_missing_measurement(tmp_path):
    data = fixture(tmp_path)
    timeline, timing = replay_policy(data['baseline'], data['runtime'], Possession)
    assert timeline['frames'] == data['baseline']['frames']
    frames = {row['source_frame']: row for row in timeline['frames']}
    assert frames[42]['possession']['reason'] == 'context_contested'
    assert frames[43]['possession']['reason'] == 'ball_missing'
    assert frames[46]['possession']['team'] == 'unknown'
    assert frames[47]['possession']['frames'] == dict(team_a=2, team_b=0, unknown=6)
    assert timing['policy_replay_wall_seconds'] > 0


@pytest.mark.parametrize('selected,name', [(Possession, 'standard'), (ConfirmedOwnerPossession, 'temporal')])
def test_replay_metadata_matches_profile_factory_current_settings_and_code(tmp_path, selected, name):
    data = fixture(tmp_path)
    timeline, _ = replay_policy(data['baseline'], data['runtime'], selected)
    assert timeline['control_profile'] == control_profile_metadata(data['baseline']['fps'], name)


def test_current_measurement_rule_rejects_a_policy_assigning_on_missing_ball(tmp_path):
    data = fixture(tmp_path)

    class FabricatingPolicy:
        def __init__(self, fps):
            self.counts = dict.fromkeys(('team_a', 'team_b', 'unknown'), 0)

        def update(self, ball, players, cut=False):
            self.counts['team_a'] += 1
            self.last = dict(team='team_a', track_id='a', reason='fabricated')
            return 'team_a', dict(self.counts)

    with pytest.raises(ValueError, match='current measured'):
        replay_policy(data['baseline'], data['runtime'], FabricatingPolicy)


def test_evaluate_records_exact_inputs_and_untouched_labels_and_refuses_overwrite(tmp_path):
    data = fixture(tmp_path)
    paths = [data[key] for key in ('manifest', 'review', 'runs', 'people', 'balls', 'saved')]
    hashes = {path: digest(path) for path in paths}
    output = tmp_path / 'experiment'
    result = evaluate(data['manifest'], data['review'], data['runs'], output,
                      control_policy='vision.possession:Possession')
    assert result['evidence_classification'] == 'assistant_or_nonindependent_development_review_only'
    assert result['before']['sample_metrics'] == result['after']['sample_metrics']
    assert result['development_acceptance']['passed'] is False
    assert result['acceptance_protocol'] == ACCEPTANCE_PROTOCOLS['development']
    assert result['labels_sha256'] == hashes[data['review']]
    assert all(digest(path) == expected for path, expected in hashes.items())
    assert result['full_run_changes']['by_source']['clip']['changed_frames'] == 0
    assert result['output_timelines']['clip']['candidate']['sha256']
    assert result['neural_inference_run'] is False
    with pytest.raises(FileExistsError):
        evaluate(data['manifest'], data['review'], data['runs'], output,
                 control_policy='vision.possession:Possession')


def test_synthetic_holdout_uses_predefined_noninferiority_protocol_without_requiring_gain(tmp_path):
    data = fixture(tmp_path)
    result = evaluate(data['manifest'], data['review'], data['runs'], tmp_path / 'holdout_fixture',
                      control_policy='vision.possession:Possession', role='holdout')
    assert result['before']['sample_metrics'] == result['after']['sample_metrics']
    assert result['holdout_acceptance']['passed'] is True
    assert result['acceptance_protocol'] == ACCEPTANCE_PROTOCOLS['holdout']
    assert result['acceptance_protocol']['correct_owner_count'] == 'not_decreased'
    assert 'development_acceptance' not in result
    saved = json.loads((tmp_path / 'holdout_fixture' / 'evaluation.json').read_text())
    assert saved['holdout_acceptance'] == result['holdout_acceptance']


def test_baseline_reconstruction_mismatch_fails_before_writing(tmp_path):
    data = fixture(tmp_path)
    changed = deepcopy(data['baseline'])
    changed['frames'][0]['possession']['reason'] = 'tampered prediction'
    write(data['saved'], changed)
    output = tmp_path / 'rejected'
    with pytest.raises(ValueError, match='load_timeline reconstruction'):
        evaluate(data['manifest'], data['review'], data['runs'], output,
                 control_policy='vision.possession:Possession')
    assert not output.exists()


def test_acceptance_rejects_new_wrong_and_loss_even_when_correct_total_improves():
    def detail(key, owner):
        return dict(sample_id=key, owner_result=owner, team_result=owner, no_controller_result='excluded')

    before = dict(details=[detail('s1', 'correct'), detail('s2', 'abstain'), detail('s3', 'abstain')],
                  sample_metrics=dict(owner=dict(correct=1), no_controller=dict(false_assignments=0)))
    after = dict(details=[detail('s1', 'wrong'), detail('s2', 'correct'), detail('s3', 'correct')],
                 sample_metrics=dict(owner=dict(correct=2), no_controller=dict(false_assignments=0)))
    transitions = _transition_summary(before, after)
    result = acceptance(before, after, transitions)
    assert result['checks']['more_correct_owners'] is True
    assert result['checks']['no_new_wrong_owners'] is False
    assert result['checks']['no_lost_correct_owners'] is False
    assert transitions['owner']['lost_previously_correct'] == ['s1']
    assert result['passed'] is False
    assert holdout_acceptance(before, after, transitions)['passed'] is False


@pytest.mark.parametrize('target,transition', [
    ('owner', 'new_wrong'), ('team', 'new_wrong'),
    ('owner', 'lost_previously_correct'), ('team', 'lost_previously_correct'),
    ('no_controller', 'new_false_assignments'),
])
def test_holdout_protocol_rejects_each_per_sample_regression(target, transition):
    before = dict(sample_metrics=dict(owner=dict(correct=1), no_controller=dict(false_assignments=0)))
    after = deepcopy(before)
    after['sample_metrics']['owner']['correct'] = 2
    transitions = dict(owner=dict(new_wrong=[], lost_previously_correct=[]),
                       team=dict(new_wrong=[], lost_previously_correct=[]),
                       no_controller=dict(new_false_assignments=[]))
    assert holdout_acceptance(before, after, transitions)['passed'] is True
    transitions[target][transition].append('regressed_sample')
    assert holdout_acceptance(before, after, transitions)['passed'] is False


@pytest.mark.parametrize('target,field,value', [('owner', 'correct', 0),
                                              ('no_controller', 'false_assignments', 1)])
def test_holdout_protocol_checks_noninferior_aggregate_counts(target, field, value):
    before = dict(sample_metrics=dict(owner=dict(correct=1), no_controller=dict(false_assignments=0)))
    after = deepcopy(before)
    after['sample_metrics'][target][field] = value
    transitions = dict(owner=dict(new_wrong=[], lost_previously_correct=[]),
                       team=dict(new_wrong=[], lost_previously_correct=[]),
                       no_controller=dict(new_false_assignments=[]))
    assert holdout_acceptance(before, after, transitions)['passed'] is False


def test_full_run_audit_marks_added_assignment_outside_sample_unscored():
    def frame(n, team, owner):
        return dict(source_frame=n, possession=dict(team=team, track_id=owner, reason='controlled'))

    old = dict(fps=25., frames=[frame(40, 'unknown', None), frame(41, 'unknown', None), frame(42, 'unknown', None)])
    new = dict(fps=25., frames=[frame(40, 'team_a', 'a'), frame(41, 'team_a', 'a'), frame(42, 'team_a', 'a')])
    sample = dict(s40=dict(id='s40', source_id='clip', source_frame=40))
    before = dict(details=[dict(sample_id='s40', owner_result='abstain')])
    after = dict(details=[dict(sample_id='s40', owner_result='correct')])
    audit = change_audit({'clip': (old, new)}, sample, before, after)['sources']['clip']
    assert audit['added_assignment_frames'] == 3
    assert audit['added_assignment_frames_outside_locked_sample'] == 2
    assert len(audit['added_assignment_intervals']) == 1
    assert audit['added_assignment_intervals'][0]['end_frame_inclusive'] == 42
    assert audit['frames'][1]['scoring_status'] == 'unscored_outside_locked_sample'


def test_scorer_preserves_overlapping_geometry_and_no_controller_exclusions(tmp_path):
    data = fixture(tmp_path)
    runtime = deepcopy(data['runtime'])
    runtime['players'][45].append(dict(runtime['players'][45][0], track_id='overlap'))
    labels = dict(control=dict(sample_id='control', source_id='clip', source_frame=45,
                              category='visible_control', team='team_a', owner_point=[20, 40], no_controller=False),
                  unknown=dict(sample_id='unknown', source_id='clip', source_frame=44,
                               category='unclear', team='unknown', owner_point=None, no_controller=False))
    score = score_annotations(labels, {'clip': runtime}, {'clip': True})
    assert score['details'][0]['owner_result'] == 'ambiguous_geometry_excluded'
    assert score['sample_metrics']['owner']['scorable_samples'] == 0
    assert score['sample_metrics']['no_controller']['confirmed_samples'] == 0


def test_default_evaluation_routes_to_the_accepted_continuity_policy(tmp_path):
    from experiments.possession.evaluate_temporal_023 import DEFAULT_CONTROL_POLICY
    data = fixture(tmp_path)
    result = evaluate(data['manifest'], data['review'], data['runs'], tmp_path/'accepted-default')
    assert DEFAULT_CONTROL_POLICY == 'vision.continuity_control:ConfirmedOwnerPossession'
    assert result['code']['candidate']['class_name'] == DEFAULT_CONTROL_POLICY
    assert result['code']['candidate']['sha256'] == control_profile_metadata(25., 'temporal')['policy_code_sha256']


def test_rejected_v2_can_be_replayed_explicitly_but_is_not_the_active_release(tmp_path):
    from vision.control_profiles import validate_timeline_profile
    data = fixture(tmp_path)
    timeline, _ = replay_policy(data['baseline'], data['runtime'], TemporalPossession)
    assert [r['ball'] for r in timeline['frames']] == [r['ball'] for r in data['baseline']['frames']]
    assert timeline['control_profile']['parameters']['version'] == 'bounded_sparse_camera_consensus_v2'
    with pytest.raises(ValueError, match='parameters or code hashes'):
        validate_timeline_profile(timeline)
