"""Synthetic metric/provenance checks; no neural models or external labels."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest
from experiments.ball import evaluate_acceptance028 as scorer
from vision.anchored_candidate_recovery028 import AnchoredCandidateRecovery

FIELDS = ['source_frame','time_seconds','state','x','y','confidence','origin',
          'head_filter_applied','head_filter_reason']
EXTRA = ['candidate_recovery028_applied','candidate_recovery028_reason']


def unknown(n):
    return dict(source_frame=n,time_seconds=n/25,state='unknown',x='',y='',
                confidence='',origin='',head_filter_applied='0',head_filter_reason='')


def candidate(row, point=None):
    result = dict(row,candidate_recovery028_applied='0',candidate_recovery028_reason='')
    if point is not None:
        result.update(state='observed',x=point[0],y=point[1],confidence=.8,
                      origin='anchored_current_pair028',candidate_recovery028_applied='1',
                      candidate_recovery028_reason='anchored_current_primary_pair')
    return result


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def write_csv(path,fields,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


@pytest.fixture
def build_case(tmp_path):
    def build(baseline_rows,candidate_rows,labels,*,combined=False):
        source=tmp_path/'source.bin'; source.write_bytes(b'synthetic source identity; no media decoding')
        baseline=tmp_path/'baseline/ball_tracks.csv'; baseline.parent.mkdir()
        actual=tmp_path/'candidate/ball_tracks.csv'; actual.parent.mkdir()
        write_csv(baseline,FIELDS,baseline_rows); write_csv(actual,FIELDS+EXTRA,candidate_rows)
        freeze=tmp_path/'freeze.json'
        write_json(freeze,{'schema':'FINAL028V1','candidate_profile':
            json.loads(json.dumps(AnchoredCandidateRecovery.profile())),'files':{},'models':{}})
        common=dict(source=str(source),source_sha256=scorer.record(source)['sha256'],
                    source_start_frame=0,processed_frames=len(baseline_rows),source_fps=25)
        baseline_meta=dict(common,ball_tracks_sha256=scorer.record(baseline)['sha256'])
        candidate_meta=dict(common,ball_tracks_sha256=scorer.record(actual)['sha256'],
            postprocess=dict(status='verified_derivation',candidate_freeze=scorer.record(freeze),
                input_files={'filtered_ball_csv':scorer.record(baseline)},
                profile=json.loads(json.dumps(AnchoredCandidateRecovery.profile()))))
        write_json(baseline.with_name('summary.json'),baseline_meta)
        write_json(actual.with_name('summary.json'),candidate_meta)
        reference=tmp_path/'reference.json'
        if combined:
            document={'sources':[{'id':'selected','source_sha256':common['source_sha256']},
                                 {'id':'other','source_sha256':'f'*64}],
                      'annotations':deepcopy(labels)}
        else:document={'source_sha256':common['source_sha256'],'frames':deepcopy(labels)}
        write_json(reference,document)
        return dict(baseline=baseline,actual=actual,reference=reference,document=document,
                    freeze=freeze,output=tmp_path/'score.json',combined=combined)
    return build


def evaluate(case,sha=None):
    return scorer.evaluate('synthetic',case['baseline'],case['actual'],case['reference'],
        sha or scorer.record(case['reference'])['sha256'],case['output'],
        reference_source_id='selected' if case['combined'] else None)


def test_visible_new_correct_new_wrong_missing_and_protected_correct_counts(build_case):
    baseline=[unknown(n) for n in range(4)]
    baseline[3].update(state='observed',x=100,y=100,confidence=.9,origin='primary_model')
    actual=[candidate(baseline[0],(100,100)),candidate(baseline[1],(140,100)),
            candidate(baseline[2]),candidate(baseline[3])]
    labels=[dict(source_frame=n,visibility='visible',center=[100,100]) for n in range(4)]
    report=evaluate(build_case(baseline,actual,labels))
    assert report['before']['correct']==1 and report['before']['missing']==3
    assert {k:report['after'][k] for k in ('correct','wrong','missing')}==dict(correct=2,wrong=1,missing=1)
    assert report['newly_correct_frames']==[0]
    assert report['newly_wrong_frames']==[1]
    assert report['lost_correct_frames']==[] and report['unreviewed_added_frames']==[]
    assert report['all_protected_baseline_rows_unchanged'] is True
    assert report['all_changes_reviewed'] is True
    assert report['passed_nonregression'] is False


def test_twenty_pixel_tolerance_is_inclusive_and_fixed(build_case):
    baseline=[unknown(0),unknown(1)]
    actual=[candidate(baseline[0],(120,100)),candidate(baseline[1],(120.000001,100))]
    labels=[dict(source_frame=n,visibility='visible',center=[100,100]) for n in range(2)]
    report=evaluate(build_case(baseline,actual,labels))
    assert report['tolerance_pixels']==20
    assert report['newly_correct_frames']==[0] and report['newly_wrong_frames']==[1]
    assert report['details'][0]['after_error_pixels']==20
    assert report['details'][1]['after_error_pixels']>20


def test_explicit_absence_added_observation_is_new_false_presence(build_case):
    baseline=[unknown(0)]
    report=evaluate(build_case(baseline,[candidate(baseline[0],(100,100))],
        [dict(source_frame=0,visibility='not_visible',center=None)]))
    assert report['before']['absent_unknown']==1
    assert report['after']['false_presence']==1
    assert report['newly_wrong_frames']==[0] and report['newly_correct_frames']==[]
    assert report['after']['missing']==0 and report['passed_nonregression'] is False


def test_combined_reference_source_window_and_unclear_are_not_absence(build_case):
    baseline=[unknown(0),unknown(1)]
    labels=[dict(source_id='other',source_frame=0,visibility='visible',center=[1000,1000]),
            dict(source_id='selected',source_frame=0,visibility='unclear',center=None),
            dict(source_id='selected',source_frame=99,visibility='visible',center=[100,100])]
    report=evaluate(build_case(baseline,[candidate(baseline[0],(100,100)),
        candidate(baseline[1],(100,100))],labels,combined=True))
    assert len(report['details'])==1 and report['details'][0]['visibility']=='uncertain'
    assert report['before']['uncertain']==report['after']['uncertain']==1
    assert report['after']['false_presence']==report['after']['absent_unknown']==0
    assert report['newly_wrong_frames']==report['newly_correct_frames']==[]
    assert report['unreviewed_added_frames']==[0,1]
    assert report['all_changes_reviewed'] is False
    assert 'Scored references only' in report['nonregression_scope']


@pytest.mark.parametrize('violation',[
    'combined_source','reference_sha','protected_observation','baseline_lineage',
    'freeze_hash','reference_changed_during_read'])
def test_wrong_bindings_protected_changes_and_mutation_reject_before_publish(build_case,monkeypatch,violation):
    baseline=[unknown(0)]
    if violation=='protected_observation':
        baseline[0].update(state='observed',x=100,y=100,confidence=.9,origin='primary_model')
    actual=[candidate(baseline[0])]
    if violation=='protected_observation':actual[0]['x']=101
    labels=[dict(source_frame=0,visibility='visible',center=[100,100])]
    combined=violation=='combined_source'
    if combined:labels[0]['source_id']='selected'
    case=build_case(baseline,actual,labels,combined=combined)
    sha=None
    if violation=='combined_source':
        case['document']['sources'][0]['source_sha256']='0'*64
        write_json(case['reference'],case['document'])
    elif violation=='reference_sha':sha='0'*64
    elif violation=='baseline_lineage':
        meta=scorer.read(case['actual'].with_name('summary.json'))
        meta['postprocess']['input_files']['filtered_ball_csv']['sha256']='0'*64
        write_json(case['actual'].with_name('summary.json'),meta)
    elif violation=='freeze_hash':
        freeze=scorer.read(case['freeze']);freeze['changed_after_candidate_creation']=True
        write_json(case['freeze'],freeze)
    elif violation=='reference_changed_during_read':
        old_read=scorer.read
        def mutate_then_read(path):
            if Path(path).resolve()==case['reference'].resolve():
                changed=deepcopy(case['document']);changed['frames'][0]['center']=[1000,1000]
                write_json(path,changed)
            return old_read(path)
        monkeypatch.setattr(scorer,'read',mutate_then_read)
    with pytest.raises(ValueError):evaluate(case,sha)
    assert not case['output'].exists()
