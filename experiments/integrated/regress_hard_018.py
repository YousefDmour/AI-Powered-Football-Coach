"""Hard-negative regression of the frozen018 operating point; no production edits."""
import csv
from pathlib import Path

import numpy as np

from experiments.ball import run_ball_pilot as p
from experiments.ball.run_grass_filter_001 import load_data
from experiments.integrated.harvest_airborne_017 import harvest
from experiments.integrated.score_patch_018 import score
from experiments.integrated.evaluate_patch_018 import run as evaluate_recovery

ROOT=p.ROOT/'outputs/vision/patch_018'
OUTPUT=ROOT/'hard'
TRAINING=p.WORK/'patch_018/training'
VARIANT='component_fp_one_percent'


def _shift_csv(source,destination,offset,count):
    with source.open(encoding='utf-8',newline='') as stream:
        original=list(csv.reader(stream))
    header=original[0];column=header.index('source_frame');rows=[]
    if [int(row[column]) for row in original[1:]]!=list(range(offset,offset+count)):
        raise ValueError('Historical baseline frame range differs')
    for row in original[1:]:
        changed=list(row);changed[column]=str(int(row[column])-offset);rows.append(changed)
    with destination.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)
    with destination.open(encoding='utf-8',newline='') as stream:copied=list(csv.reader(stream))
    if copied[0]!=header:raise AssertionError('Baseline columns changed')
    for before,after in zip(original[1:],copied[1:]):
        restored=list(after);restored[column]=str(int(after[column])+offset)
        if restored!=before:raise AssertionError('Historical baseline value changed beyond frame offset')


def stage_200():
    dataset=p.WORK/'continuous_002'
    source=load_data(dataset)
    clip=next(row for row in source['clips'] if row['sequence']=='SNMOT-200')
    images=clip['frames'];offset=420;count=125
    if [row['source_frame'] for row in images]!=list(range(offset,offset+count)):
        raise ValueError('Expected fixed125frame SNMOT-200window')
    folder=OUTPUT/'200';folder.mkdir()
    video=folder/'source.mkv'
    writer=p.cv2.VideoWriter(str(video),p.cv2.VideoWriter_fourcc(*'FFV1'),25.,
                            (clip['width'],clip['height']))
    if not writer.isOpened():
        writer.release();raise RuntimeError('FFV1 codec unavailable; no lossy fallback allowed')
    records=[]
    try:
        for index,row in enumerate(images):
            path=dataset/row['image']
            if p.digest(path)!=row['sha256']:raise ValueError('Source JPEG changed')
            image=p.cv2.imread(str(path))
            if image is None or image.shape[:2]!=(clip['height'],clip['width']):
                raise ValueError('Source JPEG shape differs')
            writer.write(image)
            records.append(dict(staged_frame=index,original_source_frame=row['source_frame'],
                                source_image=str(path.resolve()),sha256=row['sha256']))
    finally:writer.release()
    capture=p.cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened() or abs(capture.get(p.cv2.CAP_PROP_FPS)-25)>1e-3:
            raise RuntimeError('Lossless source cannot decode at25FPS')
        for row in records:
            ok,decoded=capture.read()
            original=p.cv2.imread(row['source_image'])
            if not ok or not np.array_equal(original,decoded):
                raise RuntimeError(f'FFV1 pixel preservation failed atframe{row["staged_frame"]}')
        if capture.read()[0]:raise RuntimeError('Lossless source has extra frames')
    finally:capture.release()
    historical=p.ROOT/'outputs/vision/accuracy_013/regression/SNMOT-200'
    baseline=folder/'ball_baseline';baseline.mkdir()
    _shift_csv(historical/'edge_only.csv',baseline/'ball_tracks.csv',offset,count)
    references=p.read_json(historical/'references.json')
    labels=[dict(row,source_frame=row['source_frame']-offset) for row in references['frames']]
    if len({row['source_frame'] for row in labels})!=len(labels) or any(not 0<=row['source_frame']<count for row in labels):
        raise ValueError('Historical references have invalid frame range')
    source_hash=p.digest(video)
    p.write_json(folder/'labels.json',dict(source_sha256=source_hash,frames=labels,
        original_reference_sha256=p.digest(historical/'references.json'),
        original_frame_offset=offset,coordinate_policy='Only frame numbers shifted; ball reference centers unchanged.'))
    cache_file=p.WORK/'recovery_007/regression_medium.json'
    cache=p.read_json(cache_file)['SNMOT-200']['cache']
    if [row['source_frame'] for row in cache]!=list(range(offset,offset+count)):
        raise ValueError('Cached camera-cut frame range differs')
    cuts=[row['source_frame']-offset for row in cache if row.get('cut')]
    models=[p.WORK/'pilot_007_medium/training/weights/best.pt',
            p.WORK/'pilot_010_medium_expanded/training/weights/best.pt']
    if not all(path.is_file() for path in models):raise FileNotFoundError('Active local checkpoints required')
    provenance=dict(source_kind='losslessFFV1fromverifiedJPEGs',pixel_identical_decoded_frames=count,
        source_sha256=source_hash,source_manifest_sha256=p.digest(dataset/'source_manifest.json'),
        source_negative_review_sha256=p.digest(dataset/'negative_review.json'),
        original_baseline=str((historical/'edge_only.csv').resolve()),
        original_baseline_sha256=p.digest(historical/'edge_only.csv'),
        shifted_baseline_sha256=p.digest(baseline/'ball_tracks.csv'),
        original_reference_sha256=p.digest(historical/'references.json'),
        camera_cut_cache_sha256=p.digest(cache_file),original_frame_offset=offset,images=records)
    p.write_json(folder/'source_provenance.json',provenance)
    p.write_json(baseline/'summary.json',dict(source=str(video.resolve()),source_sha256=source_hash,
        source_fps=25.,source_start_frame=0,processed_frames=count,scene_cuts=cuts,
        model=str(models[0].resolve()),model_sha256=p.digest(models[0]),
        fusion_model=str(models[1].resolve()),fusion_model_sha256=p.digest(models[1]),
        cached_players_csv=None,ball_class=0,imgsz=960,search_mode='association_verified',
        original_frame_offset=offset,pixel_identical_source=True,
        historical_baseline_sha256=provenance['original_baseline_sha256'],
        staging_note='Historical accepted edge-only outputs copied literally except frame number offset. No person inference for scored018gate.'))
    print('SNMOT200losslessstage verified',count,'frames',flush=True)
    return baseline,folder/'labels.json',folder


def assess_case(name,baseline,annotations,folder):
    baseline,annotations,folder=map(Path,(baseline,annotations,folder))
    if not folder.exists():folder.mkdir()
    original_hash=p.digest(baseline/'ball_tracks.csv')
    harvest(baseline,folder/'raw.json',no_person_inference=True)
    score(folder/'raw.json',TRAINING,folder/'scored.json')
    report=evaluate_recovery(folder/'scored.json',annotations,folder/VARIANT,VARIANT)
    if p.digest(baseline/'ball_tracks.csv')!=original_hash:
        raise AssertionError('Baseline was modified during experiment')
    before,after=report['scores']['baseline'],report['scores']['trial']
    summary=dict(case=name,variant=VARIANT,correct_gain=report['correct_gain'],
        added_frames=report['added_frames'],wrong_before=before['wrong_centers_on_visible_frames'],
        wrong_after=after['wrong_centers_on_visible_frames'],
        false_absence_before=before['false_visible_on_not_visible_frames'],
        false_absence_after=after['false_visible_on_not_visible_frames'],
        baseline_observed_outputs_unchanged=report['baseline_observed_outputs_unchanged'],
        passed=report['no_scored_error_increase'] and report['correct_gain']>=0,
        report=str((folder/VARIANT/'report.json').resolve()),
        annotations_sha256=p.digest(annotations),baseline_tracks_sha256=original_hash)
    print(summary,flush=True)
    return summary


def main():
    if OUTPUT.exists():raise FileExistsError('Existing hard-case results preserved')
    selection=p.read_json(ROOT/'selection.json')
    calibration=p.read_json(TRAINING/'calibration_variants.json')
    if (selection['variant']!=VARIANT
            or selection['threshold']!=calibration['variants'][VARIANT]['threshold']
            or selection['checkpoint_sha256']!=calibration['checkpoint_sha256']):
        raise ValueError('Frozen operating-point selection differs')
    OUTPUT.mkdir(parents=True);p.cv2.setNumThreads(2)
    report=dict(selection_sha256=p.digest(ROOT/'selection.json'),
        selection=selection,cases={},status='running',production_enabled=False,
        policy='Per-case zero extra wrong centers or false absence outputs; baseline observed outputs unchanged. Stop after first known hard-case regression; no retuning.')
    p.write_json(OUTPUT/'summary.json',report)
    baseline,labels,folder=stage_200()
    report['cases']['SNMOT-200']=assess_case('SNMOT-200',baseline,labels,folder)
    p.write_json(OUTPUT/'summary.json',report)
    if not report['cases']['SNMOT-200']['passed']:
        report.update(status='rejected',rejected_at='SNMOT-200',remaining_cases_not_run=['absence75','absence94','absence224'])
        p.write_json(OUTPUT/'summary.json',report)
        return report
    for identity in (75,94,224):
        case=f'absence{identity}';baseline=p.ROOT/f'outputs/vision/accuracy_013/absence_{identity}'
        labels=p.ROOT/f'outputs/vision/validation_absence/labels_{identity}.json'
        report['cases'][case]=assess_case(case,baseline,labels,OUTPUT/case)
        p.write_json(OUTPUT/'summary.json',report)
        if not report['cases'][case]['passed']:
            report.update(status='rejected',rejected_at=case)
            p.write_json(OUTPUT/'summary.json',report)
            return report
    report['status']='hard_cases_passed_pending_other_regressions'
    p.write_json(OUTPUT/'summary.json',report)
    return report


if __name__=='__main__':main()
