import json

import pandas as pd
import pytest

from vision.player_tracking_metrics import evaluate


def gt(frame=0, person='p', box=(0, 0, 10, 10), **extra):
    return dict(source_frame=frame, person_id=person,
                **dict(zip(('x1', 'y1', 'x2', 'y2'), box)), **extra)


def pred(frame=0, track='a', box=(0, 0, 10, 10), **extra):
    return dict(source_frame=frame, track_id=track,
                **dict(zip(('x1', 'y1', 'x2', 'y2'), box)), **extra)


def test_gated_assignment_preserves_two_matches_where_greedy_only_finds_one():
    annotations = [gt(person='left'), gt(person='right', box=(3, 0, 13, 10))]
    predictions = pd.DataFrame([pred(track='shared', box=(1, 0, 11, 10)),
                                pred(track='left_only', box=(-2, 0, 8, 10))])
    result = evaluate(predictions, annotations)
    assert result['matched_boxes'] == 2
    assert result['missed_boxes'] == result['unmatched_predictions'] == 0
    assert {(r['person_id'], r['track_id']) for r in result['details']} == {
        ('left', 'left_only'), ('right', 'shared')}



def test_iou_gating_is_part_of_assignment_not_a_post_filter():
    # Unrestricted sum IoU prefers 1 + .47, losing one match at threshold .5.
    # The valid two-match assignment has .667 + .667 and must win instead.
    annotations = [gt(person='p'), gt(person='q', box=(2, 0, 12, 10))]
    predictions = [pred(track='exact'), pred(track='other', box=(0, 2, 10, 12))]
    result = evaluate(predictions, annotations)
    assert result['matched_boxes'] == 2
    assert {(r['person_id'], r['track_id']) for r in result['details']} == {
        ('p', 'other'), ('q', 'exact')}

def test_no_overlap_and_rectangular_assignment_have_correct_denominators():
    result = evaluate([pred(box=(30, 0, 40, 10))], [gt(), gt(person='q', box=(20, 0, 30, 10))])
    assert result['ground_truth_boxes'] == 2
    assert result['matched_boxes'] == 0
    assert result['missed_boxes'] == 2 and result['unmatched_predictions'] == 1
    assert result['detection_recall'] == result['detection_precision'] == 0
    result = evaluate([pred()], [gt(), gt(person='q', box=(20, 0, 30, 10))])
    assert result['matched_boxes'] == 1 and result['missed_boxes'] == 1
    assert result['detection_recall'] == .5 and result['detection_precision'] == 1


def test_switches_count_identity_changes_while_ground_truth_stays_visible():
    result = evaluate([pred(n, track=track) for n, track in enumerate(('a', 'a', 'b'))],
                      [gt(n) for n in range(3)])
    assert result['id_switches'] == 1
    assert result['identity_transitions_checked'] == 2
    assert result['identity_switch_rate'] == .5
    assert result['fragments'] == 0
    assert result['identity_purity'] == 1


def test_visible_missed_run_counts_one_fragment_and_switch_after_recovery():
    result = evaluate([pred(0), pred(3, track='b')], [gt(n) for n in range(4)])
    assert result['matched_boxes'] == 2 and result['missed_boxes'] == 2
    assert result['detection_gap_episodes'] == 1
    assert result['detection_gap_frames'] == 2 and result['fragments'] == 1
    assert result['id_switches'] == 1 and result['identity_transitions_checked'] == 1
    assert result['identity_gap_frames'] == 2 and result['identity_gap_recoveries'] == 1


def test_initial_misses_and_unrecovered_tail_are_not_fragments():
    result = evaluate([pred(1)], [gt(n) for n in range(4)])
    assert result['detection_gap_episodes'] == 2
    assert result['fragments'] == 0
    assert result['id_switches'] == 0


def test_gt_absence_resets_continuity_even_without_a_camera_cut():
    result = evaluate([pred(0), pred(2, track='b')], [gt(0), gt(2)],
                      evaluated_frames=[0, 1, 2])
    assert result['matched_boxes'] == 2
    assert result['id_switches'] == result['identity_transitions_checked'] == 0
    assert result['fragments'] == result['identity_gap_recoveries'] == 0


def test_cut_resets_continuity_and_scopes_reused_prediction_ids():
    annotations = [gt(0, person='old'), gt(1, person='new')]
    predictions = [pred(0, track='reused'), pred(1, track='reused')]
    assert evaluate(predictions, annotations)['identity_collisions'] == 1
    result = evaluate(predictions, annotations, scene_cuts=[1])
    assert result['identity_collisions'] == 0
    assert result['identity_scope_count'] == 2
    assert result['identity_purity'] == 1
    same_person = evaluate([pred(0), pred(1, track='b')], [gt(0), gt(1)], scene_cuts=[1])
    assert same_person['id_switches'] == same_person['identity_transitions_checked'] == 0


def test_sparse_mask_never_assumes_unannotated_frames_are_negatives_or_continuous():
    predictions = [pred(0), pred(1, track='unreviewed'), pred(2, track='b')]
    result = evaluate(predictions, [gt(0), gt(2)])
    assert result['evaluated_frames'] == [0, 2]
    assert result['ignored_prediction_boxes'] == 1
    assert result['unmatched_predictions'] == 0
    assert result['id_switches'] == 0 and result['identity_scope_count'] == 2
    dense = evaluate(predictions, [gt(0), gt(2)], evaluated_frames=[0, 1, 2])
    assert dense['unmatched_predictions'] == 1
    assert dense['detection_precision'] == pytest.approx(2/3)


def test_explicit_reviewed_empty_frames_enable_absent_person_false_positive_counts():
    default = evaluate([pred()], [])
    assert default['evaluated_frame_count'] == 0
    assert default['ignored_prediction_boxes'] == 1
    assert default['detection_precision'] is None
    explicit = evaluate([pred()], [], evaluated_frames=[0])
    assert explicit['prediction_boxes'] == explicit['unmatched_predictions'] == 1
    assert explicit['detection_precision'] == 0
    assert explicit['detection_recall'] is None


def test_empty_prediction_ids_are_detection_matches_but_never_fake_identity_evidence():
    annotations = [gt(0), gt(1), gt(2)]
    result = evaluate([pred(0), pred(1, track=None), pred(2, track='b')], annotations)
    assert result['matched_boxes'] == 3 and result['fragments'] == 0
    assert result['unidentified_matched_boxes'] == 1
    assert result['identified_matched_boxes'] == 2
    assert result['identity_gap_frames'] == 1 and result['identity_gap_recoveries'] == 1
    assert result['id_switches'] == 1
    multiple = evaluate([pred(track=''), pred(track=None, box=(20, 0, 30, 10))],
                        [gt(), gt(person='q', box=(20, 0, 30, 10))])
    assert multiple['matched_boxes'] == 2 and multiple['matched_prediction_tracks'] == 0
    assert multiple['identity_purity'] is None


def test_reused_ids_across_people_are_reported_even_when_detection_is_perfect():
    annotations = [gt(n, person=person, box=box) for n in range(2)
                   for person, box in (('p', (0, 0, 10, 10)), ('q', (20, 0, 30, 10)))]
    predictions = [pred(0, 'a'), pred(0, 'b', (20, 0, 30, 10)),
                   pred(1, 'b'), pred(1, 'a', (20, 0, 30, 10))]
    result = evaluate(predictions, annotations)
    assert result['detection_precision'] == result['detection_recall'] == 1
    assert result['id_switches'] == 2
    assert result['identity_collisions'] == 2
    assert result['identity_collision_assignments'] == 2
    assert result['identity_purity'] == .5
    json.dumps(result, allow_nan=False)


def test_optional_team_and_role_details_do_not_force_unknown_team_mapping():
    annotations = [gt(0, team='team_a', role='player'), gt(1, team='team_a'), gt(2)]
    predictions = [pred(0, team='unknown'), pred(1, team='team_a'), pred(2)]
    result = evaluate(predictions, annotations)
    assert result['team_annotated_matched_boxes'] == 2
    assert result['correct_team_labels'] == 1
    assert result['team_accuracy_on_matched'] == .5
    assert result['assigned_team_labels'] == 1 and result['assigned_team_accuracy'] == 1
    assert result['details'][0]['expected_role'] == 'player'


@pytest.mark.parametrize('kind', ['gt_id', 'prediction_id', 'frame_mask'])
def test_duplicates_are_rejected(kind):
    if kind == 'gt_id':
        with pytest.raises(ValueError, match='Duplicate person_id'):
            evaluate([pred()], [gt(), gt()])
    elif kind == 'prediction_id':
        with pytest.raises(ValueError, match='Duplicate track_id'):
            evaluate([pred(), pred()], [gt()])
    else:
        with pytest.raises(ValueError, match='Duplicate evaluated frame'):
            evaluate([pred()], [gt()], evaluated_frames=[0, 0])


@pytest.mark.parametrize('box', [(0, 0, float('nan'), 10), (0, 0, 10, float('inf')),
                                  (0, 0, 0, 10), (10, 0, 0, 10)])
def test_invalid_boxes_are_rejected_in_both_inputs(box):
    with pytest.raises(ValueError, match='finite'):
        evaluate([pred(box=box)], [gt()])
    with pytest.raises(ValueError, match='finite'):
        evaluate([pred()], [gt(box=box)])


def test_frame_mask_cannot_silently_drop_existing_ground_truth():
    with pytest.raises(ValueError, match='outside evaluated_frames'):
        evaluate([pred()], [gt()], evaluated_frames=[1])


@pytest.mark.parametrize('threshold', [0, -1, 1.1, float('nan'), float('inf'), True])
def test_invalid_iou_threshold(threshold):
    with pytest.raises(ValueError, match='threshold'):
        evaluate([], [], threshold=threshold)
