"""Synthetic geometry invariants only; these tests do not measure ball accuracy."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from vision.head_attachment import HeadAttachmentFilter


def scene(relative=(.5, .05), track='0:4', origin=(100., 100.), scale=1.):
    x1, y1 = origin
    width, height = 100. * scale, 200. * scale
    player = dict(track_id=track, x1=x1, y1=y1, x2=x1+width, y2=y1+height)
    x, y = x1+relative[0]*width, y1+relative[1]*height
    observation = dict(state='observed', x=x, y=y, confidence=.71,
                       bbox=[x-2*scale, y-2*scale, x+2*scale, y+2*scale],
                       source='unchanged_selected_detector', candidate_count=9)
    return observation, [player]


def fill(policy, start=0, count=None, **scene_options):
    count = policy.required_observations if count is None else count
    return [policy.update(frame, *scene(**scene_options))
            for frame in range(start, start+count)]


def assert_unchanged(output, observation):
    assert output == observation
    assert output is not observation
    assert 'head_attachment_filter' not in output
    assert 'head_attachment_audit' not in output


@pytest.mark.parametrize('fps,required', [(1,3), (10,3), (15,3), (24,5),
                                        (25,5), (29.97,6), (30,6), (60,12)])
def test_frozen_time_window_uses_ceiling_with_three_frame_floor(fps, required):
    policy = HeadAttachmentFilter(fps)
    assert policy.required_observations == required
    results = fill(policy)
    assert all(row['state'] == 'observed' for row in results[:-1])
    assert results[-1]['state'] == 'unknown'


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf'),
                               float('-inf'), None, '25', True])
def test_invalid_fps_is_rejected(fps):
    with pytest.raises(ValueError, match='fps'):
        HeadAttachmentFilter(fps)


def test_profile_is_fresh_json_safe_and_binds_the_isolated_source():
    profile = HeadAttachmentFilter.profile()
    json.dumps(profile, allow_nan=False)
    assert profile['version'] == 'persistent_normalized_head_v1'
    assert profile['status'] == 'research_only_unbenchmarked'
    assert profile['head_x_min'] == .25 and profile['head_x_max'] == .75
    assert profile['head_y_min'] == 0 and profile['head_y_max'] == .18
    assert profile['maximum_relative_x_spread'] == .10
    assert profile['maximum_relative_y_spread'] == .08
    assert HeadAttachmentFilter.policy_dependencies() == ()
    module = Path(__file__).parents[1] / 'vision' / 'head_attachment.py'
    assert profile['implementation_module_sha256'] == hashlib.sha256(module.read_bytes()).hexdigest()
    profile['dependency_module_sha256']['invented'] = 'changed'
    profile['head_x_min'] = -1
    assert HeadAttachmentFilter.profile()['dependency_module_sha256'] == {}
    assert HeadAttachmentFilter.profile()['head_x_min'] == .25


def test_persistent_impostor_is_withheld_only_from_fifth_current_observation():
    policy = HeadAttachmentFilter(25)
    observation, players = scene()
    before = deepcopy((observation, players))
    for frame in range(73, 80):
        output = policy.update(frame, observation, players)
        if frame < 77:
            assert_unchanged(output, observation)
        else:
            assert output['state'] == 'unknown'
            assert all(output[key] is None for key in ('x', 'y', 'confidence', 'bbox'))
            assert output['source'] == observation['source']
            assert output['candidate_count'] == 9
            evidence = output['head_attachment_filter']
            assert evidence['applied'] is True and evidence['research_only'] is True
            assert evidence['reason'] == 'persistent_head_attachment_suspect'
            assert evidence['track_id'] == '0:4'
            assert evidence['consecutive_head_observations'] == 5
            assert evidence['window_start_source_frame'] == frame-4
            assert evidence['window_end_source_frame'] == frame
            assert output['head_attachment_audit'] == {
                key: observation[key] for key in ('state', 'x', 'y', 'confidence', 'bbox')}
    assert (observation, players) == before
    output['head_attachment_audit']['bbox'][0] = -999
    output['head_attachment_filter']['track_id'] = 'mutated'
    assert observation['bbox'][0] != -999
    assert policy.last['track_id'] == '0:4'


def test_box_translation_and_scale_normalization_preserve_the_same_head_evidence():
    policy = HeadAttachmentFilter(25)
    relatives = [(.49,.04), (.51,.05), (.55,.06), (.52,.05), (.50,.04)]
    for frame, (scale, relative) in enumerate(zip([1.,1.4,.8,2.,1.2], relatives)):
        observation, players = scene(relative=relative, scale=scale,
                                     origin=(100.+37*frame, 100.+13*frame))
        output = policy.update(frame, observation, players)
        assert output['state'] == ('unknown' if frame == 4 else 'observed')
    assert policy.last['relative_x_spread'] == pytest.approx(.06)
    assert policy.last['relative_y_spread'] == pytest.approx(.02)


def test_brief_real_ball_head_pass_is_preserved_and_leaves_no_ttl_memory():
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    observation, players = scene(relative=(.8,.2))
    assert_unchanged(policy.update(4, observation, players), observation)
    assert policy.last['consecutive_head_observations'] == 0
    for frame in range(5, 9):
        observation, players = scene()
        assert_unchanged(policy.update(frame, observation, players), observation)
    assert policy.update(9, *scene())['state'] == 'unknown'


@pytest.mark.parametrize('relatives', [
    [(.3,.05),(.4,.05),(.5,.05),(.6,.05),(.7,.05)],
    [(.5,.01),(.5,.04),(.5,.07),(.5,.10),(.5,.13)],
])
def test_ball_moving_relative_to_the_head_is_not_withheld(relatives):
    policy = HeadAttachmentFilter(25)
    for frame, relative in enumerate(relatives):
        observation, players = scene(relative=relative)
        assert_unchanged(policy.update(frame, observation, players), observation)
    assert policy.last['reason'] == 'relative_point_movement_exceeds_spread'
    # The required window slides; an old moving point cannot poison new evidence.
    for frame in range(5, 9):
        output = policy.update(frame, *scene(relative=relatives[-1]))
    assert output['state'] == 'unknown'


@pytest.mark.parametrize('relative', [(.25,0.), (.75,.18)])
@pytest.mark.parametrize('moving_box', [False, True])
def test_head_region_boundaries_are_inclusive(relative, moving_box):
    policy = HeadAttachmentFilter(25)
    for frame, scale in enumerate([1., 1.3, .8, 2., 1.2]):
        options = dict(relative=relative)
        if moving_box:
            options.update(scale=scale, origin=(100.+37*frame, 100.+13*frame))
        output = policy.update(frame, *scene(**options))
    assert output['state'] == 'unknown'


@pytest.mark.parametrize('relative', [(.2499,.05), (.7501,.05), (.5,-.0001), (.5,.1801)])
def test_point_just_outside_head_region_is_preserved(relative):
    policy = HeadAttachmentFilter(25)
    for frame in range(7):
        observation, players = scene(relative=relative)
        assert_unchanged(policy.update(frame, observation, players), observation)


@pytest.mark.parametrize('relatives,withheld', [
    ([(.45,.04),(.55,.12),(.5,.08),(.5,.08),(.5,.08)], True),
    ([(.45,.04),(.55001,.12),(.5,.08),(.5,.08),(.5,.08)], False),
    ([(.45,.04),(.55,.12001),(.5,.08),(.5,.08),(.5,.08)], False),
])
def test_relative_spread_boundaries_are_inclusive(relatives, withheld):
    policy = HeadAttachmentFilter(25)
    for frame, relative in enumerate(relatives):
        output = policy.update(frame, *scene(relative=relative))
    assert (output['state'] == 'unknown') is withheld


@pytest.mark.parametrize('interruption', [
    'missing', 'invalid_current', 'ambiguous', 'duplicate', 'duplicate_invalid',
    'duplicate_elsewhere', 'missing_track', 'invalid_track', 'new_track',
])
def test_current_person_ambiguity_or_absence_clears_the_run(interruption):
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    observation, players = scene()
    if interruption == 'missing':
        players = []
    elif interruption == 'invalid_current':
        players[0]['x2'] = players[0]['x1']
    elif interruption == 'ambiguous':
        players.append(dict(players[0], track_id='other'))
    elif interruption == 'duplicate':
        players.append(deepcopy(players[0]))
    elif interruption == 'duplicate_invalid':
        players.append(dict(players[0], x2=players[0]['x1']))
    elif interruption == 'duplicate_elsewhere':
        players.append(dict(players[0], x1=700, x2=800))
    elif interruption == 'missing_track':
        players[0].pop('track_id')
    elif interruption == 'invalid_track':
        players[0]['track_id'] = []
    else:
        players[0]['track_id'] = 'another_current_track'
    assert_unchanged(policy.update(4, observation, players), observation)
    # A changed ID can start a new run, but never inherits the prior ID's evidence.
    for frame in range(5, 9):
        observation, players = scene()
        assert_unchanged(policy.update(frame, observation, players), observation)
    assert policy.update(9, *scene())['state'] == 'unknown'


def test_overlapping_untracked_head_also_makes_the_current_match_ambiguous():
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    observation, players = scene()
    players.append(dict(players[0], track_id=None))
    assert_unchanged(policy.update(4, observation, players), observation)
    assert policy.last['reason'] == 'ambiguous_current_head_matches'


def test_zero_track_id_is_valid_and_unrelated_people_do_not_prevent_unique_matching():
    policy = HeadAttachmentFilter(25)
    for frame in range(5):
        observation, players = scene(track=0)
        players += [dict(track_id='unrelated', x1=700, y1=100, x2=800, y2=300),
                    dict(track_id='invalid_other', x1=None)]
        output = policy.update(frame, observation, players)
    assert output['state'] == 'unknown'
    assert output['head_attachment_filter']['track_id'] == 0


@pytest.mark.parametrize('kind', ['cut', 'source_gap'])
def test_cut_or_source_frame_gap_starts_a_fresh_actual_frame_window(kind):
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    start = 4 if kind == 'cut' else 97
    for offset in range(5):
        observation, players = scene()
        output = policy.update(start+offset, observation, players,
                               cut=kind == 'cut' and offset == 0)
        if offset < 4:
            assert_unchanged(output, observation)
        else:
            assert output['state'] == 'unknown'
    assert policy.last['window_start_source_frame'] == start


@pytest.mark.parametrize('state', ['pending', 'unknown', None, 'unexpected'])
def test_nonobserved_raw_baseline_values_are_unchanged_and_reset_history(state):
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    observation, players = scene()
    observation.update(state=state, x='raw pending x', confidence=-12)
    assert_unchanged(policy.update(4, observation, players), observation)
    for frame in range(5, 9):
        observation, players = scene()
        assert_unchanged(policy.update(frame, observation, players), observation)
    assert policy.update(9, *scene())['state'] == 'unknown'


@pytest.mark.parametrize('change', [
    {'x': None}, {'x': -1}, {'x': float('nan')}, {'y': float('inf')},
    {'x': True}, {'x': '150'}, {'bbox': []}, {'bbox': [1,2,3]},
    {'bbox': [1,2,1,4]}, {'bbox': [0,0,float('inf'),500]},
    {'bbox': [700,700,710,710]},
])
def test_invalid_ball_geometry_is_raw_pass_through_and_clears_history(change):
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    observation, players = scene()
    observation.update(change)
    output = policy.update(4, observation, players)
    # NaN is preserved by object identity rather than an invented replacement.
    assert output.keys() == observation.keys()
    assert all(output[key] is value for key, value in observation.items())
    assert policy.last['reason'] == 'preserve_invalid_ball_geometry'
    for frame in range(5, 9):
        observation, players = scene()
        assert_unchanged(policy.update(frame, observation, players), observation)


def test_optional_box_and_confidence_are_not_required_and_no_confidence_gate_is_added():
    policy = HeadAttachmentFilter(25)
    for frame in range(5):
        observation, players = scene()
        observation.pop('bbox')
        observation.pop('confidence')
        output = policy.update(frame, observation, players)
    assert output['state'] == 'unknown'
    assert output['head_attachment_audit']['bbox'] is None
    low = HeadAttachmentFilter(25)
    for frame in range(5):
        observation, players = scene()
        observation['confidence'] = .00001
        output = low.update(frame, observation, players)
    assert output['state'] == 'unknown'
    assert output['head_attachment_audit']['confidence'] == .00001


@pytest.mark.parametrize('frame', [3, 2, 0, -1, 4., True, '4', float('nan')])
def test_nonmonotonic_or_invalid_source_frames_raise_and_cannot_bridge_history(frame):
    policy = HeadAttachmentFilter(25)
    fill(policy, count=4)
    with pytest.raises(ValueError, match='source_frame'):
        policy.update(frame, *scene(), cut=True)
    for actual in range(4, 8):
        observation, players = scene()
        assert_unchanged(policy.update(actual, observation, players), observation)
    assert policy.update(8, *scene())['state'] == 'unknown'
    with pytest.raises(ValueError, match='increase globally'):
        policy.update(0, *scene(), cut=True)


def test_missing_player_rows_are_an_empty_current_frame_and_never_a_stale_match():
    policy = HeadAttachmentFilter(25)
    fill(policy)
    observation, _ = scene()
    assert_unchanged(policy.update(5, observation, None), observation)
    assert policy.last['consecutive_head_observations'] == 0


def test_output_is_prefix_causal_and_no_past_output_is_rewritten():
    stream = [(frame, *scene(relative=(.5,.05))) for frame in range(7)]
    stream += [(7, *scene(relative=(.9,.3))), (11, *scene()), (12, *scene(track='new'))]
    def replay(rows):
        policy = HeadAttachmentFilter(25)
        outputs = [policy.update(frame, deepcopy(observation), deepcopy(players))
                   for frame, observation, players in rows]
        snapshot = deepcopy(outputs)
        assert outputs == snapshot
        return outputs
    for length in range(1, len(stream)+1):
        assert replay(stream[:length]) == replay(stream)[:length]
