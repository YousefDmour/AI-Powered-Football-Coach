import copy
import json

import pytest

from vision.ball_patch_recovery import ScoredBallRecovery


def candidate(box=(20,20,30,30),confidence=.4,score=.99):
    return dict(bbox=list(box),confidence=confidence,appearance_score=score)


def run(model,first=None,second=None,start=0,count=3):
    first=[candidate()] if first is None else first
    second=[candidate(confidence=.3)] if second is None else second
    return [model.update(n,first,second) for n in range(start,start+count)]


def test_causal_warmup_emits_original_stronger_raw_model_measurement():
    model=ScoredBallRecovery(.97)
    first=[candidate((20,20,30,30),.3,.999)];second=[candidate((21,20,31,30),.5,.98)]
    original=copy.deepcopy((first,second));results=run(model,first,second)
    assert [r['state'] for r in results]==['unknown','unknown','observed']
    assert results[-1]['bbox']==second[0]['bbox']
    assert results[-1]['confidence']==.5 and results[-1]['appearance_score']==.98
    assert (results[-1]['x'],results[-1]['y'])==(26.,25.)
    assert first==original[0] and second==original[1]
    assert all(r['x'] is None and r['bbox'] is None for r in results[:2])
    json.dumps(model.last,allow_nan=False)


@pytest.mark.parametrize('first,second',[(.099,.9),(.9,.099),(.199,.199),(float('nan'),.3),(1.01,.3)])
def test_both_raw_scores_and_one_stronger_score_are_required(first,second):
    results=run(ScoredBallRecovery(.97),[candidate(confidence=first)],[candidate(confidence=second)])
    assert all(r['state']=='unknown' for r in results)


def test_raw_and_appearance_threshold_boundaries_are_inclusive():
    model=ScoredBallRecovery(.97)
    assert run(model,[candidate(confidence=.1,score=.97)],[candidate(confidence=.2,score=.97)])[-1]['state']=='observed'


@pytest.mark.parametrize('score',[.969,float('nan'),float('inf'),1.001,-1,True])
def test_each_model_must_supply_valid_appearance_score(score):
    results=run(ScoredBallRecovery(.97),[candidate(score=score)],[candidate()])
    assert all(r['state']=='unknown' for r in results)


@pytest.mark.parametrize('box',[(20,20,20,30),(20,20,30,19),(20,20,float('nan'),30),(20,20,float('inf'),30),(20,20,30)])
def test_invalid_geometry_cannot_build_confirmation(box):
    assert run(ScoredBallRecovery(.97),[candidate(box)],[candidate(box)])[-1]['state']=='unknown'


@pytest.mark.parametrize('first,second',[
    ((20,20,30,30),(25,20,35,30)),
    ((20,20,50,50),(29,20,59,50)),
])
def test_iou_and_absolute_center_agreement_are_both_required(first,second):
    assert run(ScoredBallRecovery(.97),[candidate(first)],[candidate(second)])[-1]['state']=='unknown'


def test_appearance_ranks_pairs_before_raw_confidence():
    first=[candidate(confidence=.9,score=.92),candidate((80,20,90,30),.3,.99)]
    second=[candidate(confidence=.8,score=.93),candidate((80,20,90,30),.2,.99)]
    result=run(ScoredBallRecovery(.9),first,second)[-1]
    assert result['state']=='observed' and result['bbox']==first[1]['bbox']


def test_raw_confidence_breaks_equal_appearance_ties_within_one_position_region():
    first=[candidate(confidence=.4),candidate((40,20,50,30),.9)]
    second=[candidate(confidence=.3),candidate((40,20,50,30),.2)]
    result=run(ScoredBallRecovery(.97),first,second)[-1]
    assert result['state']=='observed' and result['bbox']==first[1]['bbox'] and result['confidence']==.9


def test_competing_positions_with_similar_appearance_are_ambiguous():
    model=ScoredBallRecovery(.9)
    first=[candidate(score=.99),candidate((80,20,90,30),score=.95)]
    second=[candidate(score=.99),candidate((80,20,90,30),score=.96)]
    assert run(model,first,second)[-1]['state']=='unknown'
    assert model.last['reason']=='ambiguous_pairs'


def test_duplicate_scale_proposals_near_same_point_are_not_ambiguity():
    model=ScoredBallRecovery(.97)
    first=[candidate(),candidate((21,20,31,30),.3)]
    second=[candidate(),candidate((19,20,29,30),.2)]
    assert run(model,first,second)[-1]['state']=='observed'
    assert model.last['pair_count']==4


def test_missing_measurement_never_emits_a_predicted_coordinate_and_resets():
    model=ScoredBallRecovery(.97);run(model)
    missing=model.update(3,[],[])
    assert missing['state']=='unknown' and missing['x'] is None and missing['bbox'] is None
    assert [r['state'] for r in run(model,start=4)]==['unknown','unknown','observed']


def test_cut_and_nonconsecutive_frame_reset_confirmation():
    model=ScoredBallRecovery(.97);run(model)
    assert model.update(3,[candidate()],[candidate()],cut=True)['state']=='unknown'
    assert model.last['reset'] and model.last['streak']==1
    assert run(model,start=4,count=2)[-1]['state']=='observed'
    assert model.update(7,[candidate()],[candidate()])['state']=='unknown'
    assert model.last['reset'] and model.last['streak']==1


def test_source_step_limit_is_measured_and_inclusive():
    model=ScoredBallRecovery(.97)
    for n,offset in enumerate((0,85,170)):
        point=candidate((20+offset,20,30+offset,30))
        result=model.update(n,[point],[point])
    assert result['state']=='observed'
    far=candidate((400,20,410,30))
    assert model.update(3,[far],[far])['state']=='unknown' and model.last['streak']==1


@pytest.mark.parametrize('threshold',[-.1,1.1,float('nan'),float('inf'),True,'0.97'])
def test_invalid_constructor_threshold(threshold):
    with pytest.raises(ValueError):ScoredBallRecovery(threshold)


def test_nonincreasing_or_invalid_frames_do_not_rewrite_prior_diagnostics():
    model=ScoredBallRecovery(.97);run(model,count=1);before=copy.deepcopy(model.last)
    with pytest.raises(ValueError,match='increase'):model.update(0,[],[])
    assert model.last==before
    for n in [-1,1.5,True]:
        with pytest.raises(ValueError):model.update(n,[],[])
