"""Regression evaluation of the new candidate on prior reviewed continuous clips."""
from . import run_ball_pilot as p
from .run_grass_filter_001 import load_data
from vision.ball_tracking import CrossScaleAssociation,outside_people,center,recover_closeup
from vision.track_ball import detect,run
from vision.evaluate_ball import evaluate
import pandas as pd


def main():
    experiment=p.WORK/'pilot_010_medium_expanded';model=p.YOLO(str(experiment/'training/weights/best.pt'));person=p.YOLO(str(p.BASELINE));report={}
    cached=p.read_json(p.WORK/'recovery_007/regression_medium.json')
    for dataset in ('cone_holdout_001','continuous_002'):
        root=p.WORK/dataset
        for clip in load_data(root)['clips']:
            name=clip['sequence'];baseline=CrossScaleAssociation();candidate=CrossScaleAssociation();old=[];new=[];labels=[]
            cache=cached[name]['cache']
            if p.digest(root/'source_manifest.json')!=cached[name]['source_sha256']:raise ValueError('Source changed')
            for row,previous in zip(clip['frames'],cache):
                n=row['source_frame'];assert n==previous['source_frame']
                if previous['cut']:baseline.reset();candidate.reset()
                old.append(dict(source_frame=n,**baseline.update(*previous['candidates'][:2])))
                image=p.cv2.imread(str(root/row['image']));people=person.predict(image,classes=[0],imgsz=1280,conf=.2,device=0,verbose=False)[0].boxes.xyxy.tolist()
                scales=[];closeups=[[],[]]
                for size,large in zip((960,1280),closeups):
                    cs=detect(model,image,imgsz=size,ball_class=0,closeups=large)
                    for c in cs:c['near_person']=not outside_people(c['bbox'],people)
                    scales.append(cs)
                result=candidate.update(*scales)
                if result['state']!='observed':result=recover_closeup(*closeups) or result
                new.append(dict(source_frame=n,**result));labels.append(dict(source_frame=n,visibility=row['visibility'],center=center(row['bbox']) if row['visibility']=='visible' else None))
            out=experiment/'regression_tables'/name;out.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(old).drop(columns=['bbox'],errors='ignore').to_csv(out/'primary.csv',index=False)
            pd.DataFrame(new).drop(columns=['bbox'],errors='ignore').to_csv(out/'recovery.csv',index=False)
            p.write_json(out/'labels.json',dict(frames=labels,scene_cuts=[r['source_frame'] for r in cache if r['cut']]))
            report[name]=dict(baseline=evaluate(pd.DataFrame(old),labels),candidate=evaluate(pd.DataFrame(new),labels))
            print(name,{key:{m:val[m] for m in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')} for key,val in report[name].items()},flush=True)
            p.write_json(experiment/'regression_report.json',report)
    local=p.ROOT/'outputs/vision/replay_pipeline_full'
    table,meta=run(video=p.ROOT/'outputs/vision/video_dashboard_minute_001/segment.mp4',output=experiment/'evaluation/local_minute',model=experiment/'training/weights/best.pt',max_frames=600,players_csv=local/'players/tracks.csv',search='association_verified',ball_class=0,imgsz=960,recover_closeups=True)
    reviewed=p.read_json(p.WORK/'recovery_007/medium_cached.json')['datasets']['local']['cache']
    labels=[r['label'] for r in reviewed if r['label']]
    report['reviewed_local']=dict(candidate=evaluate(table,labels),baseline=p.read_json(p.WORK/'recovery_007/cross_scale_medium.json')['local'])
    p.write_json(experiment/'regression_report.json',report)
    print('reviewed_local',{key:{m:val[m] for m in ('correct_centers','wrong_centers_on_visible_frames','false_visible_on_not_visible_frames')} for key,val in report['reviewed_local'].items()},flush=True)


if __name__=='__main__':main()
