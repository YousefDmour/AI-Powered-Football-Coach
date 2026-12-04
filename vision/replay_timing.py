"""Source-bound wall-clock stage evidence for complete offline replay processing."""
import hashlib
import json
import math
from pathlib import Path


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def stage_report(video, output, pipeline_wall_seconds, stages, *, ball_profile, control_profile):
    output=Path(output);video=Path(video).resolve()
    wall=_number(pipeline_wall_seconds,'pipeline wall seconds')
    if wall<=0:raise ValueError('Pipeline wall time must be positive')
    if not isinstance(stages,dict) or not stages:raise ValueError('Actual stage times are required')
    stages={str(k):_number(v,f'stage {k}') for k,v in stages.items()}
    if sum(stages.values())>wall+1e-6:raise ValueError('Stage times exceed pipeline wall time')
    people=json.loads((output/'players/summary.json').read_text(encoding='utf-8'))
    timeline_file=output/'bundle/data.json';timeline=json.loads(timeline_file.read_text(encoding='utf-8'))
    with video.open('rb') as stream:source_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    count=people['processed_frames'];fps=people['source_fps'];start=people.get('source_start_frame',0)
    if type(count) is not int or count<1 or isinstance(fps,bool) or not math.isfinite(fps) or fps<=0:raise ValueError('Invalid tracked source duration')
    if (Path(people['source']).resolve()!=video or people.get('source_sha256')!=source_hash
            or timeline.get('source_sha256')!=source_hash or timeline.get('fps')!=fps
            or [r['source_frame'] for r in timeline['frames']]!=list(range(start,start+count))):
        raise ValueError('Timing source/window differs from the completed replay')
    return {'schema':'video_processing_stages024','source':str(video),'source_sha256':source_hash,
            'source_fps':fps,'fps':fps,'source_start_frame':start,'processed_frames':count,
            'clip_duration_seconds':count/fps,'timeline_sha256':hashlib.sha256(timeline_file.read_bytes()).hexdigest(),
            'profiles':{'ball':ball_profile,'control':control_profile},
            'pipeline_wall_seconds':wall,'stages':stages,
            'measurement_mode':'main wall includes profile preflight, model imports, inference, context and media rendering; parent process measures startup and finalization',
            'download_and_manual_review_included':False}


def write_stage_report(video, output, pipeline_wall_seconds, stages, **profiles):
    output=Path(output);destination=output/'timing_internal.json'
    if destination.exists():raise FileExistsError(destination)
    result=stage_report(video,output,pipeline_wall_seconds,stages,**profiles)
    with destination.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    return result
