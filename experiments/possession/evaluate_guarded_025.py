"""Compare a veto-only control candidate with frozen V4 on measured caches."""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import inspect
import json
from pathlib import Path

from experiments.possession.evaluate_temporal_023 import (
    _transition_summary, _nonregression_checks, _runtime_for_timeline,
    _timeline_summary, replay_policy, change_audit, policy_class,
)
from vision.continuity_control import ConfirmedOwnerPossession
from vision.evaluate_control_review import (
    _frozen, _locked, _record, _check, digest, read_json, score_annotations, write_new,
)


def acceptance(before, after, transitions, *, require_improvement):
    checks = _nonregression_checks(before, after, transitions)
    old = before['sample_metrics']; new = after['sample_metrics']
    checks['correct_owner_count_not_decreased'] = new['owner']['correct'] >= old['owner']['correct']
    improved = (new['owner']['correct'] > old['owner']['correct'] or
                new['no_controller']['false_assignments'] < old['no_controller']['false_assignments'])
    if require_improvement:
        checks['more_correct_or_fewer_false_assignments'] = improved
    return dict(passed=all(checks.values()), checks=checks, strict_sample_improvement=improved)


def evaluate(manifest, review, predictions, output, *, role='development',
             candidate='vision.guarded_control:GuardedControl'):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous comparisons; choose a new output directory')
    if role not in ('development','regression','sequence_holdout'):raise ValueError('Invalid evaluation role')
    selected=policy_class(candidate)
    _,sources,samples,binding,runtimes=_frozen(manifest,predictions)
    reference=read_json(review)
    labels=_locked(reference,sources,samples,digest(manifest),binding['created_at'])
    records=[_record(p) for p in (manifest,review,predictions,__file__,inspect.getsourcefile(selected))]
    for path in selected.policy_dependencies():records.append(_record(path))
    before_runs={};after_runs={};timelines={};provenance=[]
    for sid,runtime in runtimes.items():
        frozen=dict(source='processed_video_replay',fps=sources[sid]['source_fps'],
                    frames=[runtime['frames'][n] for n in sorted(runtime['frames'])],
                    source_sha256=sources[sid]['source_sha256'],possession_method='causal_visible_foot_control')
        before,before_time=replay_policy(frozen,runtime,ConfirmedOwnerPossession)
        after,after_time=replay_policy(frozen,runtime,selected)
        for old,new in zip(before['frames'],after['frames']):
            a,b=old['possession'],new['possession']
            assert old['ball']==new['ball']
            if b['team']!='unknown':
                if (a['team'],a['track_id'])!=(b['team'],b['track_id']):
                    raise ValueError('Candidate acquired or changed an owner; this protocol is veto-only')
        before_runs[sid]=_runtime_for_timeline(runtime,before)
        after_runs[sid]=_runtime_for_timeline(runtime,after)
        timelines[sid]=(before,after)
        provenance.append(dict(id=sid,files={k:_record(p) for k,p in runtime['files'].items()},models=runtime['models'],
            baseline=dict(_timeline_summary(before),**before_time),candidate=dict(_timeline_summary(after),**after_time)))
    scored_before=score_annotations(labels,before_runs,reference['team_mapping_verified'])
    scored_after=score_annotations(labels,after_runs,reference['team_mapping_verified'])
    transitions=_transition_summary(scored_before,scored_after)
    verdict=acceptance(scored_before,scored_after,transitions,require_improvement=role=='development')
    audit=change_audit(timelines,samples,scored_before,scored_after)
    for record in records:_check(record)
    for source in provenance:
        for record in [*source['files'].values(),*source['models']]:_check(record)
    for sid,pair in timelines.items():
        for name,timeline in zip(('baseline','candidate'),pair):
            write_new(output/'timelines'/sid/name/'data.json',timeline)
    write_new(output/'full_run_changes.json',audit)
    result=dict(schema='veto_control_comparison025',created_at=datetime.now(timezone.utc).isoformat(),role=role,
        baseline='vision.continuity_control:ConfirmedOwnerPossession',candidate=candidate,
        before=scored_before,after=scored_after,transitions=transitions,acceptance=verdict,
        code_and_input_records=records,sources=provenance,reviewer=reference['reviewer'],
        reference_is_human=reference['reviewer']['type']=='human',
        labels_used_for_policy_updates=role=='development',neural_inference_run=False,
        global_match_accuracy_established=False,official_possession_accuracy_established=False,
        measured_ball_coordinates_changed=False,full_run_changes_sha256=digest(output/'full_run_changes.json'),
        limits='Assistant/nonindependent reviewed samples. Regression is not a new holdout. Sequence holdout from the same games is not unseen-match validation. A veto-only candidate cannot increase assignment recall; reduced false assignments must not hide lost correct controllers. Cache replay timing excludes detection and video encoding.')
    write_new(output/'evaluation.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','review','predictions','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--role',choices=('development','regression','sequence_holdout'),default='development')
    p.add_argument('--candidate',default='vision.guarded_control:GuardedControl')
    a=p.parse_args();r=evaluate(a.manifest,a.review,a.predictions,a.output,role=a.role,candidate=a.candidate)
    print(json.dumps(dict(output=str(a.output),acceptance=r['acceptance'],before=r['before']['sample_metrics'],after=r['after']['sample_metrics'])))
if __name__=='__main__':main()
