"""Frozen018 regression on existing cases, then reserved192 only if qualified."""
from pathlib import Path

import pandas as pd

from experiments.ball import run_ball_pilot as p
from experiments.integrated.harvest_airborne_017 import harvest
from experiments.integrated.score_patch_018 import score
from experiments.integrated.evaluate_patch_018 import run as evaluate_recovery

ROOT=p.ROOT/'outputs/vision/patch_018'
REGRESSION=ROOT/'regression'
TRAINING=p.WORK/'patch_018/training'
VARIANT='component_fp_one_percent'



def compare_saved_positions(baseline_file,trial_file,added):
    """Compare identical CSV parsers; preserve literal no-addition baselines.

    pandas parse/dump can perturb a coordinate by a few ulps. Keep the initial
    serialization for audit, and copy original CSV bytes only when no recovery
    was emitted and the measured difference is below1e-9sourcepixels.
    """
    baseline_file,trial_file=map(Path,(baseline_file,trial_file))
    before=pd.read_csv(baseline_file);after=pd.read_csv(trial_file)
    keys=['source_frame','state','x','y']
    difference=(before[['x','y']]-after[['x','y']]).abs().max().max()
    maximum=float(difference) if pd.notna(difference) else 0.
    initial=before[keys].equals(after[keys]);audit=None
    if not initial and not added:
        if (not before.source_frame.equals(after.source_frame)
                or not before.state.equals(after.state)
                or not before[['x','y']].isna().equals(after[['x','y']].isna())
                or maximum>1e-9):raise AssertionError('Unexpected no-addition state/position change')
        archive=trial_file.with_name('trial_pandas_serialized.csv')
        if archive.exists():raise FileExistsError('Serialized-trial audit preserved')
        audit=dict(path=str(archive.resolve()),sha256=p.digest(trial_file))
        trial_file.rename(archive)
        with trial_file.open('xb') as output:output.write(baseline_file.read_bytes())
        after=pd.read_csv(trial_file)
    exact=before[keys].equals(after[keys])
    difference=(before[['x','y']]-after[['x','y']]).abs().max().max()
    return dict(state_position_identical=exact,
        initial_saved_csv_state_position_identical=initial,
        maximum_coordinate_difference_before_preservation=maximum,
        maximum_coordinate_difference=float(difference) if pd.notna(difference) else 0.,
        serialized_trial_audit=audit,
        literal_baseline_csv_preserved=bool(audit))

def assess_case(name,baseline,labels,folder,sparse=False,no_reference=False):
    baseline,labels,folder=map(Path,(baseline,labels,folder))
    folder.mkdir(parents=True,exist_ok=False)
    metadata=p.read_json(baseline/'summary.json')
    source=Path(metadata['source']);before_hash=p.digest(baseline/'ball_tracks.csv')
    if p.digest(source)!=metadata['source_sha256']:raise ValueError('Baseline source changed')
    harvest(baseline,folder/'raw.json',no_person_inference=True)
    score(folder/'raw.json',TRAINING,folder/'scored.json')
    trial_report=evaluate_recovery(folder/'scored.json',labels,folder/VARIANT,VARIANT)
    if p.digest(baseline/'ball_tracks.csv')!=before_hash:raise AssertionError('Baseline modified')
    comparison=compare_saved_positions(baseline/'ball_tracks.csv',folder/VARIANT/'trial.csv',trial_report['added_frames'])
    identical=comparison['state_position_identical']
    references=p.read_json(labels)['frames']
    visible={row['source_frame'] for row in references if row['visibility']=='visible'}
    scored={row['source_frame'] for row in references if row['visibility'] in ('visible','not_visible')}
    added=trial_report['added_frames']
    unscored=[frame for frame in added if frame not in scored]
    a,b=trial_report['scores']['baseline'],trial_report['scores']['trial']
    passed=trial_report['no_scored_error_increase'] and trial_report['correct_gain']>=0
    if no_reference and not identical and not added:
        raise AssertionError('Unexplained local325position change')
    summary=dict(case=name,source_sha256=metadata['source_sha256'],source=str(source.resolve()),
        model_sha256=metadata['model_sha256'],fusion_model_sha256=metadata['fusion_model_sha256'],
        baseline_tracks_sha256=before_hash,raw_sha256=p.digest(folder/'raw.json'),
        scored_sha256=p.digest(folder/'scored.json'),annotations_sha256=p.digest(labels),
        trial_tracks_sha256=p.digest(folder/VARIANT/'trial.csv'),
        correct_before=a['correct_centers'],correct_after=b['correct_centers'],
        correct_gain=trial_report['correct_gain'],reviewed_visible_frames=len(visible),
        wrong_before=a['wrong_centers_on_visible_frames'],wrong_after=b['wrong_centers_on_visible_frames'],
        false_absence_before=a['false_visible_on_not_visible_frames'],
        false_absence_after=b['false_visible_on_not_visible_frames'],
        added_frames=added,unscored_additions=unscored,
        state_position_identical=identical,saved_csv_comparison=comparison,baseline_observed_outputs_unchanged=True,
        passed_scored_safety_checks=passed,
        pending_visual_review=bool(unscored) and (sparse or no_reference),
        no_dense_accuracy_reference=no_reference,
        report=str((folder/VARIANT/'report.json').resolve()))
    if no_reference:summary['limits']='No dense GT. Added outputs require visual review; no accuracy claim.'
    elif sparse:summary['limits']='31sparse reviewed positives,1uncertain frame. Additions elsewhere are unscored.'
    print({key:summary[key] for key in ['case','correct_gain','wrong_before','wrong_after',
        'false_absence_before','false_absence_after','added_frames','unscored_additions',
        'state_position_identical','passed_scored_safety_checks','pending_visual_review']},flush=True)
    return summary


def local_labels(name,baseline):
    metadata=p.read_json(baseline/'summary.json');source=Path(metadata['source'])
    if p.digest(source)!=metadata['source_sha256']:raise ValueError('Local source changed')
    if name=='local325':
        frames=[];provenance=dict(limits='No independent/dense labels. Empty list is not a negative annotation.')
    else:
        cache_path=p.WORK/'recovery_007/medium_cached.json';cached=p.read_json(cache_path)
        if cached['provenance']['local_video_sha256']!=metadata['source_sha256']:
            raise ValueError('Local reviewed cache belongs to different source')
        frames=[row['label'] for row in cached['datasets']['local']['cache'] if row.get('label') is not None]
        if sum(row['visibility']=='visible' for row in frames)!=31:
            raise ValueError('Expected31reviewed local positives')
        provenance=dict(cache_sha256=p.digest(cache_path),
            reviewed_source_sha256=cached['provenance']['local_video_sha256'],
            limits='Sparse assistant/user-reviewed31positive centers; uncertain frame does not establish absence.')
    target=REGRESSION/(name+'_labels.json')
    p.write_json(target,dict(source_sha256=metadata['source_sha256'],frames=frames,**provenance))
    return target


def run_reserved192():
    from vision.team_tracking import run as run_people
    from vision.track_ball import run as run_ball
    manifest=p.read_json(p.ROOT/'outputs/vision/provider_validation_192/manifest.json')
    source=p.ROOT/'outputs/vision/provider_validation_192/source.mp4'
    if p.digest(source)!=manifest['source_sha256'] or len(manifest['frames'])!=300:
        raise ValueError('Reserved192source differs from frozen300frames')
    root=ROOT/'reserved192'
    if root.exists():raise FileExistsError('Reserved192outputs preserved')
    root.mkdir()
    baseline=root/'baseline';players=baseline/'players';ball=baseline/'ball'
    run_people(video=source,output=players,max_frames=300,imgsz=1280,
               identity_stitch=True,pitch_filter=True)
    # Optional patch integration, if present, retains its None/off default here.
    run_ball(video=source,output=ball,model=p.WORK/'pilot_007_medium/training/weights/best.pt',
        max_frames=300,players_csv=players/'tracks.csv',search='association_verified',
        ball_class=0,imgsz=960,recover_closeups=True,
        fusion_model=p.WORK/'pilot_010_medium_expanded/training/weights/best.pt',
        fusion_policy='demand',quality_recovery=True,quality_mode='edge')
    return assess_case('reserved192',ball,
        p.ROOT/'outputs/vision/provider_validation_192/labels.json',root/'evaluation')


def main():
    summary_path=ROOT/'remaining_summary.json'
    if REGRESSION.exists() or summary_path.exists():raise FileExistsError('Remaining regression outputs preserved')
    selection=p.read_json(ROOT/'selection.json');hard=p.read_json(ROOT/'hard/summary.json')
    calibration=p.read_json(TRAINING/'calibration_variants.json')
    if (selection['variant']!=VARIANT
            or selection['threshold']!=calibration['variants'][VARIANT]['threshold']
            or selection['checkpoint_sha256']!=calibration['checkpoint_sha256']):
        raise ValueError('Frozen operating point changed')
    if hard['status']!='hard_cases_passed_pending_other_regressions':
        raise ValueError('Known hard-negative cases must pass first')
    selection_hash=p.digest(ROOT/'selection.json')
    result=dict(selection_sha256=selection_hash,training_checkpoint_sha256=selection['checkpoint_sha256'],
        training_result_sha256=p.digest(TRAINING/'result.json'),
        calibration_sha256=p.digest(TRAINING/'calibration_variants.json'),
        hard_summary_sha256=p.digest(ROOT/'hard/summary.json'),
        variant=VARIANT,appearance_threshold=selection['threshold'],
        cases={},status='running',production_enabled=False,
        limits='Per-case scored safety is mandatory. Unscored local additions require visual review. No GT enters inference.')
    REGRESSION.mkdir(parents=True);p.cv2.setNumThreads(2)
    p.write_json(summary_path,result)
    known=[('187',p.ROOT/'outputs/vision/player_tracking_015/provider/integrated_ball',
            p.ROOT/'outputs/vision/provider_validation_187/labels.json',False,False),
        ('149',p.ROOT/'outputs/vision/player_tracking_015/reserved/integrated_ball',
            p.ROOT/'outputs/vision/provider_validation_149/labels.json',False,False),
        ('116',p.ROOT/'outputs/vision/player_tracking_015/fresh/integrated_ball',
            p.ROOT/'outputs/vision/provider_validation_116/labels.json',False,False)]
    local325=p.ROOT/'outputs/vision/player_tracking_015/local/integrated_fast_ball'
    local600=p.ROOT/'outputs/vision/accuracy_013/local_minute'
    known.extend([('local325',local325,local_labels('local325',local325),False,True),
                  ('local600',local600,local_labels('local600',local600),True,False)])
    for name,baseline,labels,sparse,none in known:
        if p.digest(ROOT/'selection.json')!=selection_hash:raise ValueError('Selection changed during regression')
        result['cases'][name]=assess_case(name,baseline,labels,REGRESSION/name,sparse,none)
        p.write_json(summary_path,result)
        if not result['cases'][name]['passed_scored_safety_checks']:
            result.update(status='rejected',rejected_at=name,reserved192_run=False)
            p.write_json(summary_path,result)
            return result
    pending=[name for name,row in result['cases'].items() if row['pending_visual_review']]
    if pending:
        result.update(status='pending_visual_review',pending_cases=pending,reserved192_run=False)
        p.write_json(summary_path,result)
        print('Reserved192held for local visual review',pending,flush=True)
        return result
    result['cases']['reserved192']=run_reserved192()
    passed=result['cases']['reserved192']['passed_scored_safety_checks']
    result.update(status='remaining_regressions_passed' if passed else 'rejected',
                  reserved192_run=True)
    if not passed:result['rejected_at']='reserved192'
    p.write_json(summary_path,result)
    return result


if __name__=='__main__':main()
