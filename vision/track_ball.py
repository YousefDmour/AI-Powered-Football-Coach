"""Detect and track the ball on the sample clip; optionally overlay cached people."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from vision.inference_runtime import inference_device
from project_paths import SAMPLE_VIDEO, VISION_OUTPUT_DIR
from vision.ball_tracking import BallTrack, RecentAssociation, MultiDetectorAssociation, CrossScaleAssociation, outside_people, valid_ball, valid_closeup_ball, recover_closeup
from vision.team_colors import PALETTE
from vision.team_tracking import QUALITY_MODEL
from vision.validation import validate_cache
from vision.airborne_recovery import OffPitchRecovery, small_white_ball
from vision.ball_quality import horizontal_box_visible
from vision.ball_fusion import BallFusion, DemandBallFusion


def detect(detector, frame, crop=None, imgsz=1280, ball_class=32, closeups=None, off_pitch=None, edge_guard=False, raw_candidates=None):
    if crop is None:
        image=frame;offset_x,offset_y=0,0
    else:
        offset_x,offset_y,right,bottom=crop
        image=frame[offset_y:bottom,offset_x:right]
    result=detector.predict(image,classes=[ball_class],conf=.05,imgsz=imgsz,verbose=False)[0]
    candidates=[]
    for box,confidence in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
        mapped=[box[0]+offset_x,box[1]+offset_y,box[2]+offset_x,box[3]+offset_y]
        if raw_candidates is not None:
            raw_candidates.append({'bbox':mapped,'confidence':float(confidence),'imgsz':imgsz})
        if edge_guard and not horizontal_box_visible(frame.shape[1],mapped):continue
        if off_pitch is not None and not valid_ball(frame,mapped) and small_white_ball(frame,mapped):
            off_pitch.append({'bbox':mapped,'confidence':confidence})
        if valid_ball(frame,mapped):candidates.append({'bbox':mapped,'confidence':confidence})
        elif closeups is not None and valid_closeup_ball(frame, mapped, confidence):
            closeups.append({'bbox': mapped, 'confidence': confidence})
    return candidates


def run(video=SAMPLE_VIDEO, output=VISION_OUTPUT_DIR/'ball_tracking'/'quality',
        model=QUALITY_MODEL, max_frames=240, players_csv=None, search='full', start_frame=0, ball_class=32, imgsz=1280, frame_timings=None, recovery_model=None, detector_backend="yolo", recover_closeups=False, fusion_model=None, fusion_policy="full", quality_recovery=False, quality_mode="edge", patch_config=None, raw_measurements=None, auxiliary_model=None):
    video,output,model=Path(video),Path(output),Path(model)
    if auxiliary_model is not None and (search!='association_verified' or fusion_model is None or not quality_recovery or quality_mode!='edge' or imgsz!=960 or not Path(auxiliary_model).is_file()):
        raise ValueError('Additional recovery requires local960/1280fusion with the edge guard')
    if patch_config is not None and (search!='association_verified' or fusion_model is None or not quality_recovery or quality_mode!='edge' or imgsz!=960):
        raise ValueError('Patch recovery requires evaluated960/1280fusion with the edge guard')
    if quality_mode not in {'edge','full'}:
        raise ValueError('Unknown quality mode')
    if quality_recovery and search != 'association_verified':
        raise ValueError('Quality recovery requires association_verified')
    if fusion_policy not in {'full','demand'}:
        raise ValueError('Invalid fusion policy')
    if fusion_policy == 'demand' and fusion_model is None:
        raise ValueError('Demand fusion requires a fusion checkpoint')
    if fusion_model is not None and (search != 'association_verified' or not Path(fusion_model).is_file()):
        raise ValueError('Fusion requires association_verified and an existing checkpoint')
    if recover_closeups and search != 'association_verified':
        raise ValueError('Closeup recovery requires association_verified')
    if max_frames<1:raise ValueError('max_frames must be positive')
    if start_frame<0:raise ValueError('start_frame cannot be negative')
    if search not in {'full','adaptive','association','association_dual','association_ensemble','association_verified'}:raise ValueError('Unknown search mode')
    if not video.is_file() or not model.is_file():raise FileNotFoundError('Local video/model is missing')
    if search == 'association_ensemble' and (recovery_model is None or not Path(recovery_model).is_file()):
        raise ValueError('association_ensemble requires a local recovery_model')
    def digest(path):
        with Path(path).open('rb') as source:
            return hashlib.file_digest(source, 'sha256').hexdigest()
    provenance = {'model_sha256': digest(model), 'source_sha256': digest(video)}
    if fusion_model is not None:
        provenance['fusion_model_sha256'] = digest(fusion_model)
    if recovery_model is not None:
        provenance['recovery_model_sha256'] = digest(recovery_model)
    patch_recovery=None
    if patch_config is not None:
        from vision.ball_patch_recovery import PatchRecovery
        patch_recovery=PatchRecovery(patch_config,provenance['model_sha256'],provenance['fusion_model_sha256'])
    additional=None
    if auxiliary_model is not None:
        from vision.ball_additional_recovery import AdditionalBallRecovery
        additional=AdditionalBallRecovery(auxiliary_model,imgsz=imgsz,recover_closeups=recover_closeups)
    players={}
    if players_csv:
        players_csv=Path(players_csv)
        metadata=json.loads((players_csv.parent/'summary.json').read_text(encoding='utf-8'))
        validate_cache(metadata,video,start_frame,max_frames)
        players={int(key):value for key,value in pd.read_csv(players_csv).groupby('source_frame')}
    output.mkdir(parents=True,exist_ok=True)
    if detector_backend == "sst":
        from vision.sst_ball import SSTBallDetector
        detector = SSTBallDetector(str(model))
    elif detector_backend == "yolo":
        detector = YOLO(str(model))
    else:
        raise ValueError("Unknown detector backend")
    if detector.names.get(ball_class) not in {'ball','sports ball'}:
        raise ValueError('Selected model class must be ball or sports ball')
    recovery_detector = YOLO(str(recovery_model)) if search == 'association_ensemble' else None
    recovery_class = None
    if recovery_detector is not None:
        matches = [key for key, name in recovery_detector.names.items() if name.lower() in {'ball', 'sports ball'}]
        if len(matches) != 1:
            raise ValueError('Recovery model must have exactly one ball class')
        recovery_class = matches[0]
    ensemble = MultiDetectorAssociation()
    verified = CrossScaleAssociation()
    airborne = OffPitchRecovery()
    fusion_detector = YOLO(str(fusion_model)) if fusion_model is not None else None
    if fusion_detector is not None and fusion_detector.names.get(ball_class) not in {'ball', 'sports ball'}:
        raise ValueError('Fusion checkpoint ball class does not match primary class')
    fusion_track = CrossScaleAssociation()
    fusion = BallFusion()
    fusion_records = []
    patch_records=[];patch_primary={};patch_outputs={}
    def measure_recovery(number, image, people):
        scales = []
        closeups = [[], []]
        patch_rejected=[]
        raw_scales=[]
        for resolution, large in zip((imgsz, max(1280, imgsz + 320)), closeups):
            raw=[] if raw_measurements is not None else None
            measured = detect(fusion_detector, image, imgsz=resolution, ball_class=ball_class,
                              closeups=large if recover_closeups else None, edge_guard=quality_recovery,
                              off_pitch=patch_rejected if patch_recovery is not None else None,raw_candidates=raw)
            if raw is not None:raw_scales.append(raw)
            for candidate in measured:
                candidate['near_person'] = not outside_people(candidate['bbox'], people)
            scales.append(measured)
        if raw_measurements is not None:
            raw_measurements.append(dict(source_frame=number,first=raw_scales[0],second=raw_scales[1]))
        result = fusion_track.update(*scales)
        if recover_closeups and result['state'] != 'observed':
            result = recover_closeup(*closeups) or result
        if patch_recovery is not None:
            patch_outputs[number]=patch_recovery.update(number,image,patch_primary.get(number,[]),patch_rejected)
            patch_records.append(dict(source_frame=number,**patch_recovery.last))
        fusion_records.append(dict(source_frame=number, primary_scale=scales[0], secondary_scale=scales[1],
                                   closeup_primary=closeups[0], closeup_secondary=closeups[1],
                                   selected_candidates=scales[1] if result['origin']=='large_input' else scales[0]))
        return result
    def reset_recovery_measurement():
        fusion_track.reset()
        if patch_recovery is not None:
            patch_recovery.reset();patch_outputs.clear()
    demand_fusion = DemandBallFusion(measure_recovery, reset_recovery_measurement)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS);width,height=int(cap.get(3)),int(cap.get(4))
    cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
    if fps<=0:
        cap.release();raise ValueError('Source FPS is unavailable')
    writer=cv2.VideoWriter(str(output/'ball_and_teams.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened():
        cap.release();raise OSError('Cannot open output video')
    tracker=BallTrack();association=RecentAssociation();high_resolution=RecentAssociation();rows=[];candidate_log=[];previous_histogram=None;cuts=[]
    started=time.perf_counter()
    try:
        for offset in range(max_frames):
            frame_started = time.perf_counter() if frame_timings is not None else None
            index=start_frame+offset
            ok,frame=cap.read()
            if not ok:break
            thumb=cv2.cvtColor(cv2.resize(frame,(160,90)),cv2.COLOR_BGR2HSV)
            histogram=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256]);cv2.normalize(histogram,histogram)
            if previous_histogram is not None and cv2.compareHist(previous_histogram,histogram,cv2.HISTCMP_BHATTACHARYYA)>.65:
                tracker.reset();association.reset();high_resolution.reset();ensemble.reset();verified.reset();fusion_track.reset();airborne.reset();cuts.append(index)
                if patch_recovery is not None:patch_recovery.reset();patch_outputs.clear()
            previous_histogram=histogram
            crop=None
            # Recovery search uses only previous detections, never annotations.
            if search=='adaptive' and tracker.last_position is not None and index%10!=0 and tracker.last_frame is not None and index-tracker.last_frame<=4:
                x,y=map(int,tracker.last_position)
                crop=(max(0,x-200),max(0,y-200),min(width,x+200),min(height,y+200))
            closeup_primary, closeup_secondary = [], []
            off_pitch_primary, off_pitch_secondary = [], []
            candidates=detect(detector,frame,crop,imgsz=640 if crop else imgsz,ball_class=ball_class,
                              closeups=closeup_primary if recover_closeups else None,
                              off_pitch=off_pitch_primary if (quality_recovery and quality_mode=="full") or patch_recovery is not None else None,edge_guard=quality_recovery)
            boxes = players[index][['x1','y1','x2','y2']].values.tolist() if index in players else []
            if search in {'association', 'association_dual', 'association_ensemble','association_verified'}:
                for candidate in candidates:
                    candidate['near_person'] = not outside_people(candidate['bbox'], boxes)
                observation = association.update(candidates)
                if search in {'association_dual', 'association_ensemble','association_verified'}:
                    extra = detect(detector, frame, imgsz=max(1280, imgsz + 320), ball_class=ball_class,
                                   closeups=closeup_secondary if recover_closeups else None,
                                   off_pitch=off_pitch_secondary if (quality_recovery and quality_mode=="full") or patch_recovery is not None else None,edge_guard=quality_recovery)
                    for candidate in extra:
                        candidate['near_person'] = not outside_people(candidate['bbox'], boxes)
                    secondary = high_resolution.update(extra)
                    if search == 'association_verified':
                        observation = verified.update(candidates, extra)
                        if recover_closeups and observation['state'] != 'observed':
                            observation = recover_closeup(closeup_primary, closeup_secondary) or observation
                        if observation['origin'] == 'large_input':
                            candidates = extra
                    elif search == 'association_ensemble':
                        recovered = detect(recovery_detector, frame, imgsz=1280, ball_class=recovery_class)
                        for candidate in recovered:
                            candidate['near_person'] = not outside_people(candidate['bbox'], boxes)
                        observation = ensemble.update(candidates, extra, recovered)
                        if observation['origin'] == 'large_input':
                            candidates = extra
                        elif observation['origin'] == 'recovery':
                            candidates = recovered
                    elif observation['state'] != 'observed' and secondary['state'] == 'observed':
                        observation, candidates = secondary, extra
            else:
                candidates = [candidate for candidate in candidates if outside_people(candidate['bbox'], boxes)]
                observation = tracker.update(index, candidates, global_search=crop is None)
            if patch_recovery is not None:
                patch_primary[index]=off_pitch_primary+off_pitch_secondary
                for old in list(patch_primary):
                    if old<index-5:patch_primary.pop(old,None);patch_outputs.pop(old,None)
            fusion_measurements = None
            if fusion_detector is not None:
                if fusion_policy == 'demand':
                    observation = demand_fusion.update(index, observation, frame, boxes, index in cuts)
                else:
                    recovered = measure_recovery(index, frame, boxes)
                    observation = fusion.update(index, observation, recovered, index in cuts)
                if fusion_records and fusion_records[-1]['source_frame'] == index:
                    fusion_measurements = fusion_records[-1]
                if observation['origin'] == 'expanded_recovery':
                    candidates = fusion_measurements['selected_candidates']
            if quality_recovery and quality_mode=="full":
                airborne_observation = airborne.update(off_pitch_primary, off_pitch_secondary, frame=index, cut=index in cuts)
                if observation['state'] != 'observed' and airborne_observation['state'] == 'observed':
                    observation = airborne_observation
                    candidates = off_pitch_primary + off_pitch_secondary
            if patch_recovery is not None and observation['state']!='observed':
                patch_result=patch_outputs.get(index,{})
                if patch_result.get('state')=='observed':
                    observation={**patch_result,'model_disagreement':False}
                    current_patch=patch_records[-1]
                    candidates=current_patch['first']+current_patch['second']
            if additional is not None:
                observation=additional.update(index,observation,frame,boxes,cut=index in cuts)
                if additional.last['added']:candidates=additional.last['candidates']
            rows.append({'source_frame':index,'time_seconds':index/fps,**{key:value for key,value in observation.items() if key!='bbox'},'candidate_count':len(candidates),'search':'crop' if crop else search if search.startswith('association') else 'full'})
            candidate_log.append({'source_frame':index,'candidates':candidates, 'closeup_primary':closeup_primary, 'closeup_secondary':closeup_secondary, 'fusion_candidates':fusion_measurements, 'off_pitch_primary':off_pitch_primary, 'off_pitch_secondary':off_pitch_secondary})
            annotated=frame.copy()
            if index in players:
                for player in players[index].itertuples():
                    color=PALETTE.get(player.team,PALETTE['unknown'])
                    cv2.rectangle(annotated,(player.x1,player.y1),(player.x2,player.y2),color,2)
                    cv2.putText(annotated,f'{player.track_id} {player.team}',(player.x1,max(58,player.y1-5)),0,.4,color,1,cv2.LINE_AA)
            if observation['state']=='observed':
                trail = list(tracker.trail) if not search.startswith('association') else []
                for a,b in zip(trail,trail[1:]):cv2.line(annotated,a,b,(0,180,255),2,cv2.LINE_AA)
                point=(int(observation['x']),int(observation['y']))
                cv2.circle(annotated,point,12,(0,180,255),2)
                cv2.putText(annotated,f"BALL {observation['confidence']:.2f}",(point[0]+16,max(60,point[1]-10)),0,.6,(0,180,255),2)
            cv2.rectangle(annotated,(0,0),(width,44),(25,30,25),-1)
            status='OBSERVED' if observation['state']=='observed' else 'NOT RELIABLY VISIBLE'
            cv2.putText(annotated,f'Ball: {status} | frame {index} | no interpolated positions | A: dark, B: white',(15,28),0,.65,(240,240,235),1,cv2.LINE_AA)
            writer.write(annotated)
            if frame_timings is not None:
                frame_timings.append((time.perf_counter() - frame_started) * 1000)
            if offset in {0,15,30,60,90,120,150,180,210,max_frames-1}:
                cv2.imwrite(str(output/f'frame_{index:04}.jpg'),annotated)
            if (offset+1)%30==0:print(f'ball: {offset+1}/{max_frames}',flush=True)
    finally:
        cap.release();writer.release()
    elapsed=time.perf_counter()-started
    table=pd.DataFrame(rows);table.to_csv(output/'ball_tracks.csv',index=False)
    (output/'candidates.json').write_text(json.dumps(candidate_log,indent=2),encoding='utf-8')
    if fusion_detector is not None:
        (output/'fusion_measurements.json').write_text(json.dumps(fusion_records),encoding='utf-8')
    if additional is not None:
        (output/'auxiliary_measurements.json').write_text(json.dumps(additional.measurements),encoding='utf-8')
    if patch_recovery is not None:
        (output/'patch_measurements.json').write_text(json.dumps(patch_records),encoding='utf-8')
    summary={**provenance,'inference_device':inference_device(detector),'source_model_storage_device':str(getattr(detector,'device','unreported')),'source':str(video.resolve()),'model':str(model.resolve()),'ball_class':ball_class,'imgsz':imgsz,'processed_frames':len(rows),'source_fps':fps,'source_start_frame':start_frame,
        'wall_seconds':round(elapsed,3),'processing_fps':round(len(rows)/elapsed,2),
        'state_counts':table.state.value_counts().to_dict(),'scene_cuts':cuts,'search_mode':search,
        'detector_backend':detector_backend, 'recover_closeups':recover_closeups,
        'recovery_model':str(Path(recovery_model).resolve()) if recovery_model else None,
        'fusion_model':str(Path(fusion_model).resolve()) if fusion_model else None,
        'quality_recovery':quality_recovery, 'quality_mode':quality_mode if quality_recovery else None,
        'fusion_policy':fusion_policy if fusion_model else None,
        'fusion_inference_frames':len(fusion_records),
        'fusion_parameters':dict(confidence=.2,confirmations=3,max_step=85) if fusion_model else None,
        'cached_players_csv':str(Path(players_csv).resolve()) if players_csv else None,
        'patch_recovery':patch_recovery.metadata() if patch_recovery is not None else None,
        'additional_recovery':additional.metadata() if additional is not None else None,
        'auxiliary_models':[dict(model=str(additional.model_path),sha256=additional.model_sha256,role='additional_ball_recovery_019')] if additional is not None else [],
        'patch_added_frames':int(table.origin.eq('scored_ball_recovery_018').sum()) if patch_recovery is not None else 0,
        'limits':'Sports-ball detector and heuristic gates; unknown has no position. FPS includes ball inference and cached-person overlay, not person inference. No possession or event statistics.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return table,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,default=SAMPLE_VIDEO)
    parser.add_argument('--model',type=Path,default=QUALITY_MODEL)
    parser.add_argument('--output',type=Path,default=VISION_OUTPUT_DIR/'ball_tracking'/'quality')
    parser.add_argument('--max-frames',type=int,default=240)
    parser.add_argument('--start-frame',type=int,default=0)
    parser.add_argument('--players-csv',type=Path)
    parser.add_argument('--search',choices=['full','adaptive','association','association_dual','association_ensemble','association_verified'],default='full')
    parser.add_argument('--ball-class',type=int,default=32)
    parser.add_argument('--imgsz',type=int,default=1280)
    parser.add_argument('--quality-mode', choices=['edge'], default='edge', help='Validated horizontal boundary guard; off-pitch recovery is research-only')
    parser.add_argument('--quality-recovery',action='store_true')
    parser.add_argument('--fusion-policy',choices=['full','demand'],default='full')
    parser.add_argument('--fusion-model', type=Path, help='Optional second checkpoint for confirmed recovery')
    parser.add_argument('--patch-config',type=Path,help='Explicit evaluated non-green patch recovery configuration')
    parser.add_argument('--auxiliary-model',type=Path,help='Additional local measured recovery model; preserves all current observations')
    parser.add_argument('--recovery-model', type=Path, help='Optional complementary ball detector for association_ensemble')
    parser.add_argument('--recover-closeups', action='store_true', help='Recover large balls using same-frame scale agreement')
    parser.add_argument('--detector-backend', choices=['yolo', 'sst'], default='yolo')
    args=parser.parse_args()
    run(args.video,args.output,args.model,args.max_frames,args.players_csv,args.search,
        args.start_frame,args.ball_class,args.imgsz,recovery_model=args.recovery_model,detector_backend=args.detector_backend,recover_closeups=args.recover_closeups,fusion_model=args.fusion_model,fusion_policy=args.fusion_policy,quality_recovery=args.quality_recovery,quality_mode=args.quality_mode,patch_config=args.patch_config,auxiliary_model=args.auxiliary_model)


if __name__=='__main__':main()
