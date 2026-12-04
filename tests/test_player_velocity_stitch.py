import copy
import json
import pytest

from vision.player_velocity_stitch import VelocityPlayerStitcher


def row(native='A', x=20, confidence=.8, team='team_a', support=.8, **extra):
    return dict(track_id=native, x1=x, y1=10, x2=x+40, y2=110,
                detection_confidence=confidence, raw_team=team,
                shirt_support=support, **extra)


def history(tracker, native='A', count=5, dx=0):
    for frame in range(count):
        tracker.update(frame, [row(native, x=20+dx*frame)])


def test_causal_velocity_crosses_real_gaps_and_preserves_measured_rows():
    tracker = VelocityPlayerStitcher(25)
    history(tracker, dx=5)
    assert tracker.update(5, []) == []
    assert tracker.update(6, []) == []
    measured = [row('B', x=55, source_frame='7', note={'manual': False}),
                row('C', x=300)]
    original = copy.deepcopy(measured)
    output = tracker.update(7, measured)
    assert [value['track_id'] for value in output] == ['A', 'C']
    assert measured == original and output[0] is not measured[0]
    for actual, expected in zip(output, original):
        assert {key:value for key,value in actual.items() if key != 'track_id'} == {
            key:value for key,value in expected.items() if key != 'track_id'}
    assert tracker.stitch_count == 1 and tracker.split_count == 0
    event = tracker.events[-1]
    assert event['gap_frames'] == 3 and event['history_observations'] == 5
    assert event['projected_iou'] == pytest.approx(1)
    assert all(value is None or isinstance(value, (str, int, float, bool))
               for event in tracker.events for value in event.values())
    json.dumps(tracker.summary())
    json.dumps(tracker.events)


def test_native_ids_are_kept_despite_large_motion_and_integer_representation():
    tracker = VelocityPlayerStitcher(25)
    assert tracker.update(0, [row(7)])[0]['track_id'] == 7
    assert tracker.update(1, [row(7, x=1000)])[0]['track_id'] == 7
    assert tracker.stitch_count == 0


@pytest.mark.parametrize('gap,expected', [(10, 'A'), (11, 'B')])
def test_gap_boundary_expires_geometry_but_keeps_seen_native_registry(gap, expected):
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    for frame in range(5, 4+gap):
        assert tracker.update(frame, []) == []
    assert tracker.update(4+gap, [row('B')])[0]['track_id'] == expected
    assert len(tracker._history) <= 2


def test_old_id_seen_before_expiry_is_never_reconsidered_as_a_birth():
    tracker = VelocityPlayerStitcher(25)
    tracker.update(0, [row('B', x=400)])
    for frame in range(1, 16):
        tracker.update(frame, [row('A')])
    assert tracker.update(16, [row('B')])[0]['track_id'] == 'B'
    assert tracker.stitch_count == 0


def test_existing_native_overlap_blocks_a_birth_forever():
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    assert [r['track_id'] for r in tracker.update(5, [row('A'), row('B')])] == ['A', 'B']
    assert tracker.update(6, [row('B')])[0]['track_id'] == 'B'
    assert tracker.stitch_count == 0


@pytest.mark.parametrize('count,confidence,expected', [(4, .8, 'B'), (5, .399, 'B'), (5, .4, 'A')])
def test_minimum_history_and_birth_confidence_are_frozen(count, confidence, expected):
    tracker = VelocityPlayerStitcher(25)
    history(tracker, count=count)
    assert tracker.update(count, [row('B', confidence=confidence)])[0]['track_id'] == expected


@pytest.mark.parametrize('support,expected', [(.6, 'B'), (.599, 'A')])
def test_strong_raw_kit_disagreement_only(support, expected):
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    assert tracker.update(5, [row('B', team='team_b', support=support)])[0]['track_id'] == expected


def test_equally_plausible_lost_ids_are_ambiguous():
    tracker = VelocityPlayerStitcher(25)
    for frame in range(5):
        tracker.update(frame, [row('A', x=10), row('B', x=30)])
    assert tracker.update(5, [row('C', x=20)])[0]['track_id'] == 'C'
    assert tracker.stitch_count == 0


def test_shape_and_projected_center_gates_reject_far_boxes():
    for changed in [dict(x1=100, x2=140), dict(y2=40), dict(y2=230)]:
        tracker = VelocityPlayerStitcher(25)
        history(tracker)
        candidate = row('B')
        candidate.update(changed)
        assert tracker.update(5, [candidate])[0]['track_id'] == 'B'


def test_original_native_owner_wins_reappearance_collision_and_split_persists():
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    tracker.update(5, [])
    assert tracker.update(6, [row('B')])[0]['track_id'] == 'A'
    output = tracker.update(7, [row('B'), row('A', x=200)])
    split, owner = [value['track_id'] for value in output]
    assert owner == 'A' and split.startswith('stitch0:split')
    assert tracker.update(8, [row('B')])[0]['track_id'] == split
    assert tracker.split_count == 1 and tracker.events[-1]['kept_native_id'] == 'A'


def test_oldest_alias_wins_when_original_native_owner_is_absent():
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    tracker.update(5, [])
    assert tracker.update(6, [row('B')])[0]['track_id'] == 'A'
    tracker.update(7, [])
    assert tracker.update(8, [row('C')])[0]['track_id'] == 'A'
    output = tracker.update(9, [row('C'), row('B', x=200)])
    assert output[1]['track_id'] == 'A'
    assert output[0]['track_id'].startswith('stitch0:split')
    assert len({value['track_id'] for value in output}) == 2


def test_duplicate_native_rows_keep_count_and_unique_ids_without_double_history():
    tracker = VelocityPlayerStitcher(25)
    measured = [row('A'), row('A', x=200)]
    output = tracker.update(0, measured)
    assert len(output) == 2 and len({value['track_id'] for value in output}) == 2
    assert output[0]['track_id'] == 'A'
    assert tracker._history['A'].count == 1
    assert tracker.update(1, [row('A')])[0]['track_id'] == 'A'


def test_duplicate_newborns_still_cannot_emit_duplicate_canonical_ids():
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    output = tracker.update(5, [row('B'), row('B', x=200)])
    assert output[0]['track_id'] == 'A'
    assert len({value['track_id'] for value in output}) == 2


@pytest.mark.parametrize('cut,next_frame', [(True, 5), (False, 7)])
def test_cuts_and_frame_discontinuities_clear_association(cut, next_frame):
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    assert tracker.update(next_frame, [row('B')], cut=cut)[0]['track_id'] == 'B'
    assert tracker.reset_count == 1 and tracker.segment == 1
    assert tracker.stitch_count == 0 and tracker.summary()['seen_native_count'] == 1


def test_aliases_survive_long_normal_absences_but_not_cuts():
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    assert tracker.update(5, [row('B')])[0]['track_id'] == 'A'
    for frame in range(6, 21):
        tracker.update(frame, [])
    assert tracker.summary()['active_histories'] == 0
    assert tracker.update(21, [row('B')])[0]['track_id'] == 'A'
    assert tracker.update(22, [row('B')], cut=True)[0]['track_id'] == 'B'


@pytest.mark.parametrize('fps', [True, 0, -1, float('nan'), float('inf'), '25'])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):
        VelocityPlayerStitcher(fps)


@pytest.mark.parametrize('frame', [True, -1, 1.0, float('nan')])
def test_invalid_frame(frame):
    tracker = VelocityPlayerStitcher(25)
    with pytest.raises(ValueError):
        tracker.update(frame, [])
    assert tracker.last_frame is None


@pytest.mark.parametrize('changed', [dict(x2=20), dict(y2=9), dict(x1=float('nan')),
                                    dict(y1=float('inf')), dict(track_id=True),
                                    dict(track_id=1.2), dict(source_frame=1)])
def test_invalid_batch_is_transactional(changed):
    tracker = VelocityPlayerStitcher(25)
    candidate = row()
    candidate.update(changed)
    with pytest.raises(ValueError):
        tracker.update(0, [row('valid'), candidate])
    assert tracker.last_frame is None and tracker.events == []
    assert tracker.update(0, [row()])[0]['track_id'] == 'A'
    with pytest.raises(ValueError, match='increase'):
        tracker.update(0, [])


@pytest.mark.parametrize('missing', [None, float('nan'), '', 'nan'])
def test_measured_rows_without_native_ids_pass_through_without_identity_state(missing):
    tracker = VelocityPlayerStitcher(25)
    history(tracker)
    candidate = row(missing)
    output = tracker.update(5, [candidate])[0]
    assert set(output) == set(candidate)
    for key in candidate:
        assert output[key] is candidate[key] or output[key] == candidate[key]
    assert tracker.stitch_count == 0 and tracker.summary()['seen_native_count'] == 1
    without_key = row()
    del without_key['track_id']
    assert tracker.update(6, [without_key])[0] == without_key
    assert 'track_id' not in tracker.update(7, [without_key])[0]
