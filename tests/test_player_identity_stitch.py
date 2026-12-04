import copy

import numpy as np
import pytest

from vision.player_identity_stitch import NativeFlowStitcher


def row(identity, x=0, frame=None):
    result = dict(track_id=identity, x1=x, y1=10, x2=x+10, y2=30,
                  raw_team='team_a', team='unknown', shirt_support=.8)
    if frame is not None:
        result['source_frame'] = frame
    return result


def step(tracker, frame, native, flow, **kwargs):
    return tracker.update_rows(frame, [row(n, x=i*20) for i,n in enumerate(native)],
                               [row(n, x=i*20) for i,n in enumerate(flow)], **kwargs)


def mature(tracker, native='a', flow='f', start=0):
    for frame in range(start, start+3):
        step(tracker, frame, [native], [flow])


def test_stitches_new_id_only_after_three_preceding_observations():
    tracker = NativeFlowStitcher()
    mature(tracker)
    result = step(tracker, 3, ['b'], ['f'])
    assert result[0]['track_id'] == 'a'
    assert tracker.stitch_events == 1
    assert step(tracker, 4, ['b'], ['elsewhere'])[0]['track_id'] == 'a'


def test_preserves_every_nonidentity_field_and_input_rows():
    tracker = NativeFlowStitcher()
    mature(tracker)
    native, flow = [row('b', frame=3)], [row('f', frame=3)]
    before = copy.deepcopy(native)
    result = tracker.update_rows(3, native, flow)
    assert native == before
    assert result[0] is not native[0]
    assert {k:v for k,v in result[0].items() if k != 'track_id'} == {
        k:v for k,v in native[0].items() if k != 'track_id'}


@pytest.mark.parametrize('observations', [0, 1, 2])
def test_does_not_stitch_without_mature_history(observations):
    tracker = NativeFlowStitcher()
    for frame in range(observations):
        step(tracker, frame, ['a'], ['f'])
    assert step(tracker, observations, ['b'], ['f'])[0]['track_id'] == 'b'
    assert tracker.stitch_events == 0


def test_flow_must_belong_to_same_native_through_history():
    tracker = NativeFlowStitcher()
    step(tracker, 0, ['a'], ['f'])
    step(tracker, 1, ['b'], ['f'])
    step(tracker, 2, ['b'], ['f'])
    assert step(tracker, 3, ['c'], ['f'])[0]['track_id'] == 'c'


def test_existing_native_ids_keep_identity_during_flow_crossing():
    tracker = NativeFlowStitcher()
    for frame in range(3):
        step(tracker, frame, ['a', 'b'], ['f', 'g'])
    result = step(tracker, 3, ['a', 'b'], ['g', 'f'])
    assert [r['track_id'] for r in result] == ['a', 'b']
    assert tracker.stitch_events == 0


def test_prior_native_present_blocks_stitch_even_with_mature_flow():
    tracker = NativeFlowStitcher()
    mature(tracker)
    result = step(tracker, 3, ['b', 'a'], ['f', 'g'])
    assert [r['track_id'] for r in result] == ['b', 'a']


def test_native_owner_wins_when_alias_reappears_simultaneously():
    tracker = NativeFlowStitcher()
    mature(tracker)
    assert step(tracker, 3, ['b'], ['f'])[0]['track_id'] == 'a'
    result = step(tracker, 4, ['b', 'a'], ['f', 'g'])
    assert [r['track_id'] for r in result] == ['b', 'a']
    assert tracker.splits == 1
    assert [r['track_id'] for r in step(tracker, 5, ['b', 'a'], ['g', 'f'])] == ['b', 'a']


def test_earliest_alias_wins_when_owner_absent():
    tracker = NativeFlowStitcher()
    mature(tracker)
    for frame in range(3, 6):
        assert step(tracker, frame, ['b'], ['f'])[0]['track_id'] == 'a'
    assert step(tracker, 6, ['c'], ['f'])[0]['track_id'] == 'a'
    result = step(tracker, 7, ['c', 'b'], ['f', 'g'])
    assert [r['track_id'] for r in result] == ['c', 'a']
    assert len({r['track_id'] for r in result}) == 2
    assert tracker.splits == 1


def test_reserved_alias_canonical_cannot_be_claimed_by_new_native():
    tracker = NativeFlowStitcher()
    mature(tracker)
    for frame in range(3, 6):
        step(tracker, frame, ['b'], ['f'])
    # Flow f suggests the same old canonical, but b remains a current native.
    result = step(tracker, 6, ['b', 'c'], ['g', 'f'])
    assert [r['track_id'] for r in result] == ['a', 'c']


@pytest.mark.parametrize('reset', ['cut', 'gap', 'empty'])
def test_reset_or_interruption_prevents_stitch(reset):
    tracker = NativeFlowStitcher()
    mature(tracker)
    if reset == 'cut':
        result = step(tracker, 3, ['b'], ['f'], cut=True)
    elif reset == 'gap':
        result = step(tracker, 4, ['b'], ['f'])
    else:
        step(tracker, 3, [], [])
        result = step(tracker, 4, ['b'], ['f'])
    assert result[0]['track_id'] == 'b'
    assert tracker.stitch_events == 0


def test_missing_native_identity_stays_missing():
    tracker = NativeFlowStitcher()
    mature(tracker)
    assert step(tracker, 3, [None], ['f'])[0]['track_id'] is None
    assert step(tracker, 4, [np.nan], ['f'])[0]['track_id'] is None
    assert tracker.stitch_events == 0


def test_numeric_native_identity_representation_is_preserved():
    tracker = NativeFlowStitcher()
    assert step(tracker, 0, [12], ['f'])[0]['track_id'] == 12


@pytest.mark.parametrize('frame', [-1, 1.0, True, float('nan')])
def test_invalid_frame_rejected(frame):
    with pytest.raises(ValueError, match='Frame numbers'):
        step(NativeFlowStitcher(), frame, ['a'], ['f'])


def test_repeated_or_reversed_frames_are_rejected_even_on_cut():
    tracker = NativeFlowStitcher()
    step(tracker, 4, ['a'], ['f'])
    for frame in (4, 3):
        with pytest.raises(ValueError, match='strictly increase'):
            step(tracker, frame, ['b'], ['f'], cut=True)


@pytest.mark.parametrize('bad_flow', [[], [row('f', 2)], [row('f'), row('g', 20)]])
def test_misaligned_flow_is_rejected(bad_flow):
    with pytest.raises(ValueError, match='identical measured boxes'):
        NativeFlowStitcher().update_rows(0, [row('a')], bad_flow)


@pytest.mark.parametrize('rows', [[row('a'), row('a', 20)], [row(True)]])
def test_invalid_or_duplicate_native_identity_rejected(rows):
    with pytest.raises(ValueError):
        NativeFlowStitcher().update_rows(0, rows, [row(str(i), i*20) for i in range(len(rows))])


def test_duplicate_flow_identity_rejected():
    with pytest.raises(ValueError, match='Duplicate track ID'):
        step(NativeFlowStitcher(), 0, ['a', 'b'], ['f', 'f'])


def test_mismatched_source_frame_and_invalid_geometry_rejected():
    tracker = NativeFlowStitcher()
    with pytest.raises(ValueError, match='source_frame'):
        tracker.update_rows(0, [row('a', frame=1)], [row('f')])
    invalid = row('a')
    invalid['x2'] = invalid['x1']
    with pytest.raises(ValueError, match='positive boxes'):
        tracker.update_rows(0, [invalid], [row('f')])


@pytest.mark.parametrize('history', [0, 1, 2, 3.0, True])
def test_history_cannot_relax_three_frame_requirement(history):
    with pytest.raises(ValueError):
        NativeFlowStitcher(history)
