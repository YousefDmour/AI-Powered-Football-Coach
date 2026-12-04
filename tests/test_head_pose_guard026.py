"""Synthetic current-pose guards, not measured heading or held-ball accuracy."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from tests.test_head_attachment026 import scene
from vision.head_attachment import HeadAttachmentFilter
from vision.head_pose_guard import HeadPoseGuard, POSE_MODEL_SHA256


def pose_scene(frame, **options):
    observation, players = scene(**options)
    player = players[0]
    x, y = observation['x'], observation['y']
    scale = (player['x2']-player['x1']) / 100.
    points = [[x, y+100*scale] for _ in range(17)]
    for index, (dx, dy) in enumerate([(0,0),(-5,-2),(5,-2),(-8,2),(8,2)]):
        points[index] = [x+dx*scale, y+dy*scale]
    for index, (dx, dy) in {7:(-20,80),8:(20,80),9:(-35,100),10:(35,100)}.items():
        points[index] = [x+dx*scale, y+dy*scale]
    pose = dict(bbox=[player[key] for key in ('x1','y1','x2','y2')],
                confidence=.9, keypoints_xy=points, keypoints_conf=[.9]*17)
    track = player['track_id']
    record = dict(source_frame=frame, track_id=track, model_sha256=POSE_MODEL_SHA256,
                  poses=[pose])
    return observation, players, {track:record}


def pose_item(records):
    return next(iter(records.values()))['poses'][0]


def run(policy, start=0, count=None, mutate=None, **options):
    count = policy.required_observations if count is None else count
    results = []
    for frame in range(start, start+count):
        observation, players, records = pose_scene(frame, **options)
        if mutate:
            mutate(frame, observation, players, records)
        results.append(policy.update(frame, observation, players, records))
    return results


def unchanged(output, observation):
    assert output.keys() == observation.keys()
    assert all(output[key] is value for key, value in observation.items())
    assert output is not observation


def test_profile_binds_own_v1_and_pinned_observer_source_and_is_fresh():
    profile = HeadPoseGuard.profile()
    json.dumps(profile, allow_nan=False)
    root = Path(__file__).parents[1]
    assert profile['implementation_module_sha256'] == hashlib.sha256(
        (root/'vision/head_pose_guard.py').read_bytes()).hexdigest()
    assert profile['dependency_module_sha256'] == {'vision/head_attachment.py':
        hashlib.sha256((root/'vision/head_attachment.py').read_bytes()).hexdigest()}
    assert profile['pose_checkpoint_sha256'] == '869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
    assert profile['geometry_profile'] == HeadAttachmentFilter.profile()
    assert profile['pose_box_confidence_minimum'] == .25
    profile['geometry_profile']['head_x_min'] = -1
    profile['dependency_module_sha256'].clear()
    assert HeadPoseGuard.profile()['geometry_profile'] == HeadAttachmentFilter.profile()
    assert len(HeadPoseGuard.profile()['dependency_module_sha256']) == 1


@pytest.mark.parametrize('fps,required', [(1,3), (25,5), (29.97,6)])
def test_pose_warmup_starts_on_first_v1_head_match_and_uses_its_window(fps, required):
    policy = HeadPoseGuard(fps)
    assert policy.required_observations == required
    outputs = run(policy)
    assert all(row['state'] == 'observed' for row in outputs[:-1])
    assert outputs[-1]['state'] == 'unknown'
    evidence = outputs[-1]['head_pose_guard']
    assert evidence['consecutive_anatomical_observations'] == required
    assert evidence['pose_window_start_source_frame'] == 0
    assert evidence['v1_applied'] is True and evidence['applied'] is True


def test_positive_result_preserves_v1_audit_and_inputs_and_separates_diagnostics():
    policy = HeadPoseGuard(25)
    run(policy, count=4)
    observation, players, records = pose_scene(4)
    snapshot = deepcopy((observation, players, records))
    output = policy.update(4, observation, players, records)
    assert output['state'] == 'unknown'
    assert all(output[key] is None for key in ('x','y','confidence','bbox'))
    assert output['source'] == observation['source']
    assert output['head_attachment_filter']['applied'] is True
    assert output['head_attachment_audit'] == {key:observation[key]
        for key in ('state','x','y','confidence','bbox')}
    assert output['head_pose_guard']['pose_evidence']['model_sha256'] == POSE_MODEL_SHA256
    assert (observation, players, records) == snapshot
    output['head_pose_guard']['pose_evidence']['confident_face_indices'].clear()
    output['head_attachment_audit']['bbox'][0] = -999
    assert policy.last['pose_evidence']['confident_face_indices'] == [0,1,2,3,4]
    assert observation['bbox'][0] != -999


@pytest.mark.parametrize('wrist', [9,10])
@pytest.mark.parametrize('distance,protected', [(0.,True),(30.,True),(30.001,False)])
def test_current_confident_wrist_protects_ball_with_inclusive_person_height_radius(wrist,distance,protected):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        pose['keypoints_xy'][wrist] = [observation['x']+distance, observation['y']]
        pose['keypoints_conf'][wrist] = .5
    outputs = run(policy, mutate=mutate)
    assert (outputs[-1]['state'] == 'observed') is protected
    if protected:
        assert policy.last['v1_applied'] is True
        assert policy.last['reason'] == 'current_wrist_protects_ball'
        assert policy.last['pose_evidence']['protecting_wrist'] == wrist
        assert 'head_attachment_filter' not in outputs[-1]


@pytest.mark.parametrize('elbow,wrist', [(7,9),(8,10)])
@pytest.mark.parametrize('kind,protected', [('weak_wrist',True),('missing_wrist',True),
    ('elbow_at_face',False),('weak_elbow',False),('reliable_distant_wrist',False)])
def test_raised_elbow_uncertainty_uses_strict_face_y_and_correct_wrist_pair(elbow,wrist,kind,protected):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        pose['keypoints_xy'][elbow] = [observation['x']-10, observation['y']-1]
        pose['keypoints_conf'][wrist] = .499
        if kind == 'missing_wrist':
            pose['keypoints_xy'][wrist] = None
            pose['keypoints_conf'][wrist] = .9
        elif kind == 'elbow_at_face':
            pose['keypoints_xy'][elbow][1] = observation['y']
        elif kind == 'weak_elbow':
            pose['keypoints_conf'][elbow] = .499
        elif kind == 'reliable_distant_wrist':
            pose['keypoints_conf'][wrist] = .5
    output = run(policy, mutate=mutate)[-1]
    assert (output['state'] == 'observed') is protected
    if protected:
        assert policy.last['reason'] == 'raised_elbow_without_reliable_wrist'
        assert policy.last['pose_evidence']['protecting_elbow'] == elbow
        assert policy.last['pose_evidence']['unreliable_wrist'] == wrist


@pytest.mark.parametrize('indices,span,confidence,accepted', [
    ([0],12.,.9,False), ([1,3],12.,.9,False), ([0,1],12.,.9,False),
    ([1,2],6.,.499,False), ([1,2],5.999,.5,False),
    ([1,2],6.,.5,True), ([3,4],6.,.5,True),
])
def test_bilateral_face_accepts_ears_only_and_enforces_point_confidence_and_span(indices,span,confidence,accepted):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        pose['keypoints_conf'][:5] = [0.]*5
        for offset,index in enumerate(indices):
            pose['keypoints_conf'][index] = confidence
            pose['keypoints_xy'][index] = [observation['x']+(offset-.5)*span,observation['y']]
    output = run(policy, mutate=mutate)[-1]
    assert (output['state'] == 'unknown') is accepted


def test_face_centroid_and_span_include_all_confident_facial_points():
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        pose['keypoints_conf'][:5] = [.9,.9,.9,0.,0.]
        for index,dx in enumerate([12.,-3.,3.]):
            pose['keypoints_xy'][index] = [observation['x']+dx,observation['y']]
    run(policy, mutate=mutate)
    evidence = policy.last['pose_evidence']
    assert evidence['face_centroid_xy'] == pytest.approx((154.,110.))
    assert evidence['face_span_pixels'] == 15.


@pytest.mark.parametrize('distance,accepted', [(24.,True),(24.001,False)])
def test_selected_point_must_be_within_declared_face_span_radius(distance,accepted):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        for index in range(5):
            pose['keypoints_xy'][index][0] += distance
    output = run(policy, mutate=mutate)[-1]
    assert (output['state'] == 'unknown') is accepted


@pytest.mark.parametrize('kind', [
    'missing_mapping','wrong_key','stale_frame','future_frame','float_frame','bool_frame',
    'wrong_track','wrong_model','empty_poses','missing_poses','invalid_pose',
    'invalid_box','weak_box','nan_box_conf','short_xy','short_conf','nan_conf',
    'nan_face','ambiguous_poses','no_iou','local_keypoints',
])
def test_missing_unbound_ambiguous_or_invalid_pose_never_exposes_v1_unknown(kind):
    policy = HeadPoseGuard(25)
    for frame in range(7):
        observation, players, records = pose_scene(frame)
        record = records['0:4']
        pose = pose_item(records)
        if kind == 'missing_mapping': records = None
        elif kind == 'wrong_key': records = {'other':record}
        elif kind == 'stale_frame': record['source_frame'] = frame-1
        elif kind == 'future_frame': record['source_frame'] = frame+1
        elif kind == 'float_frame': record['source_frame'] = float(frame)
        elif kind == 'bool_frame': record['source_frame'] = bool(frame)
        elif kind == 'wrong_track': record['track_id'] = 'other'
        elif kind == 'wrong_model': record['model_sha256'] = '0'*64
        elif kind == 'empty_poses': record['poses'] = []
        elif kind == 'missing_poses': record.pop('poses')
        elif kind == 'invalid_pose': record['poses'] = [None]
        elif kind == 'invalid_box': pose['bbox'] = [1,2,1,4]
        elif kind == 'weak_box': pose['confidence'] = .24999
        elif kind == 'nan_box_conf': pose['confidence'] = float('nan')
        elif kind == 'short_xy': pose['keypoints_xy'].pop()
        elif kind == 'short_conf': pose['keypoints_conf'].pop()
        elif kind == 'nan_conf': pose['keypoints_conf'][0] = float('nan')
        elif kind == 'nan_face': pose['keypoints_xy'][0] = [float('nan'),110.]
        elif kind == 'ambiguous_poses': record['poses'].append(deepcopy(pose))
        elif kind == 'no_iou': pose['bbox'] = [0.,0.,100.,200.]
        elif kind == 'local_keypoints':
            pose['keypoints_xy'] = [[x-100,y-100] for x,y in pose['keypoints_xy']]
        unchanged(policy.update(frame,observation,players,records),observation)
    assert policy.last['v1_applied'] is True
    assert policy.last['consecutive_anatomical_observations'] == 0


@pytest.mark.parametrize('height,accepted', [(100.,True),(99.98,False)])
def test_unique_current_pose_iou_boundary_is_inclusive(height,accepted):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose_item(records)['bbox'] = [100.,100.,200.,100.+height]
        pose_item(records)['confidence'] = .25
    output = run(policy,mutate=mutate)[-1]
    assert (output['state'] == 'unknown') is accepted


def test_best_pose_is_not_selected_when_another_pose_also_reaches_iou_half():
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        other = deepcopy(pose)
        other['bbox'] = [100.,100.,200.,200.]
        records['0:4']['poses'].append(other)
    assert run(policy,mutate=mutate)[-1]['state'] == 'observed'
    assert policy.last['reason'] == 'ambiguous_current_pose_matches'


def test_pose_that_also_matches_a_second_current_person_is_ambiguous():
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        players.append(dict(track_id='other',x1=100.,y1=140.,x2=200.,y2=340.))
    assert run(policy,mutate=mutate)[-1]['state'] == 'observed'
    assert policy.last['v1_applied'] is True
    assert policy.last['reason'] == 'pose_matches_multiple_current_people'


@pytest.mark.parametrize('kind', ['missing','stale','wrist','elbow','weak_face',
                                 'ambiguous','unknown','invalid_ball','changed_track'])
def test_each_interruption_breaks_the_pose_run_without_old_pose_carry(kind):
    policy = HeadPoseGuard(25)
    run(policy,count=4)
    observation,players,records = pose_scene(4)
    pose = pose_item(records)
    if kind == 'missing': records = {}
    elif kind == 'stale': records['0:4']['source_frame'] = 3
    elif kind == 'wrist': pose['keypoints_xy'][9] = [observation['x'],observation['y']]
    elif kind == 'elbow':
        pose['keypoints_xy'][7][1] = observation['y']-1
        pose['keypoints_conf'][9] = 0.
    elif kind == 'weak_face': pose['keypoints_conf'][:5] = [0.]*5
    elif kind == 'ambiguous': records['0:4']['poses'].append(deepcopy(pose))
    elif kind == 'unknown': observation['state'] = 'unknown'
    elif kind == 'invalid_ball': observation['x'] = float('nan')
    else:
        observation,players,records = pose_scene(4,track='new')
    unchanged(policy.update(4,observation,players,records),observation)
    assert all(row['state'] == 'observed' for row in run(policy,start=5,count=4))
    assert policy.update(9,*pose_scene(9))['state'] == 'unknown'


@pytest.mark.parametrize('kind', ['cut','source_gap'])
def test_cut_and_source_gap_restart_both_windows_on_current_frame(kind):
    policy = HeadPoseGuard(25)
    run(policy,count=4)
    start = 4 if kind == 'cut' else 97
    for offset in range(5):
        observation,players,records = pose_scene(start+offset)
        output = policy.update(start+offset,observation,players,records,
                               cut=kind == 'cut' and offset == 0)
        if offset < 4: unchanged(output,observation)
        else: assert output['state'] == 'unknown'
    assert policy.last['pose_window_start_source_frame'] == start


def test_nonincreasing_frame_exception_clears_pose_window_and_global_bound_survives_cut():
    policy = HeadPoseGuard(25)
    run(policy,count=4)
    with pytest.raises(ValueError,match='increase globally'):
        policy.update(3,*pose_scene(3),cut=True)
    assert all(row['state'] == 'observed' for row in run(policy,start=4,count=4))
    assert policy.update(8,*pose_scene(8))['state'] == 'unknown'
    with pytest.raises(ValueError,match='increase globally'):
        policy.update(0,*pose_scene(0),cut=True)


def test_current_global_pose_coordinates_follow_camera_translation_and_scale():
    policy = HeadPoseGuard(25)
    for frame,scale in enumerate([1.,1.3,.8,2.,1.2]):
        observation,players,records = pose_scene(frame,scale=scale,
            origin=(400.+37*frame,200.+13*frame))
        output = policy.update(frame,observation,players,records)
    assert output['state'] == 'unknown'
    assert policy.last['pose_evidence']['face_centroid_xy'] == pytest.approx(
        (observation['x'],observation['y']))


def test_brief_real_header_pass_under_window_is_always_preserved():
    policy = HeadPoseGuard(25)
    run(policy,count=4)
    observation,players,records = pose_scene(4,relative=(.8,.3))
    unchanged(policy.update(4,observation,players,records),observation)
    assert all(row['state'] == 'observed' for row in run(policy,start=5,count=4))


def test_final_veto_is_always_a_subset_of_v1_and_cannot_override_v1_movement_preservation():
    policy = HeadPoseGuard(25)
    baseline = HeadAttachmentFilter(25)
    for frame,relative in enumerate([(.3,.05),(.4,.05),(.5,.05),(.6,.05),(.7,.05)]+[(.7,.05)]*7):
        observation,players,records = pose_scene(frame,relative=relative)
        if frame == 9:
            pose_item(records)['keypoints_xy'][10] = [observation['x'],observation['y']]
        geometry = baseline.update(frame,observation,players)
        output = policy.update(frame,observation,players,records)
        if output['state'] == 'unknown':
            assert geometry['state'] == 'unknown'
            assert baseline.last['applied'] is True
        else:
            unchanged(output,observation)
        if frame == 4:
            assert policy.last['consecutive_anatomical_observations'] == 5
            assert policy.last['v1_applied'] is False
            assert output['state'] == 'observed'


def test_raw_nonobserved_values_and_optional_box_confidence_are_preserved_exactly():
    policy = HeadPoseGuard(25)
    run(policy)
    observation,players,records = pose_scene(5)
    observation.update(state='pending',x='raw x',y=-12,confidence=object())
    observation.pop('bbox')
    unchanged(policy.update(5,observation,players,records),observation)
    assert policy.last['consecutive_anatomical_observations'] == 0


def test_zero_track_id_binds_to_current_record_without_truthiness_error():
    policy = HeadPoseGuard(25)
    assert run(policy,track=0)[-1]['state'] == 'unknown'
    assert policy.last['track_id'] == 0


def test_decisions_are_prefix_causal_and_future_inputs_do_not_rewrite_outputs():
    stream = [(frame,*pose_scene(frame)) for frame in range(7)]
    stream += [(7,*pose_scene(7,relative=(.9,.3))), (11,*pose_scene(11)),
               (12,*pose_scene(12,track='new'))]
    def replay(rows):
        policy = HeadPoseGuard(25)
        outputs = []
        for frame,observation,players,records in deepcopy(rows):
            outputs.append(policy.update(frame,observation,players,records))
        return outputs
    expected = replay(stream)
    for length in range(1,len(stream)+1):
        assert replay(stream[:length]) == expected[:length]


@pytest.mark.parametrize('extent', [1.e308, 8.e307])
def test_finite_keypoints_with_overflowed_derived_geometry_cannot_supply_evidence(extent):
    policy = HeadPoseGuard(25)
    def mutate(frame, observation, players, records):
        pose = pose_item(records)
        pose['keypoints_conf'][:5] = [0.,.9,.9,0.,0.]
        pose['keypoints_xy'][1] = [-extent,110.]
        pose['keypoints_xy'][2] = [extent,110.]
    output = run(policy,mutate=mutate)[-1]
    assert output['state'] == 'observed'
    assert policy.last['reason'] == 'invalid_derived_face_geometry'
    assert policy.last['consecutive_anatomical_observations'] == 0
