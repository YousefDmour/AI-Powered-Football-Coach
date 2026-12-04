"""Render a source-bound before/after019 review without reference overlays.

Current measured CSV positions alone enter the pictures. Provider labels are
read only after inference to independently check the saved comparison numbers.
No detector, Torch, tracker or model inference is invoked by this builder.
"""
from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.integrated.evaluate_context_019 import (
    _load_run,digest,read_json,write_new,compare_frames,
)

ROOT=Path(__file__).resolve().parents[2]
BASELINE=ROOT/'outputs/vision/player_tracking_015/provider/integrated_ball'
CANDIDATE=ROOT/'outputs/vision/context_019/runtime_combined_004/187/ball'
COMPARISON=CANDIDATE.parent/'comparison.json'
OUTPUT=ROOT/'outputs/vision/context_019/review187'
BLUE=(255,165,65)
ORANGE=(0,175,255)
MAGENTA=(235,75,255)
PANEL_WIDTH,PANEL_HEIGHT,HEADER=640,360,40


def _verify_inputs(baseline,candidate,comparison):
    before,old,base_meta=_load_run(baseline)
    after,new,new_meta=_load_run(candidate)
    saved=read_json(comparison)
    for name,actual in [('baseline',base_meta),('trial',new_meta)]:
        expected=saved[name]
        for key in ('source','source_sha256','source_start_frame','processed_frames','source_fps',
                    'summary','summary_sha256','tracks','tracks_sha256','models','settings'):
            if actual[key]!=expected[key]:raise ValueError(f'{name} comparison input changed: {key}')
    for key in ('source_sha256','source_start_frame','processed_frames','source_fps'):
        if base_meta[key]!=new_meta[key]:raise ValueError(f'Before/after source or window differs: {key}')
    if before.source_frame.tolist()!=after.source_frame.tolist():raise ValueError('Before/after frame timelines differ')
    labels_path=Path(saved['baseline']['labels']);expected_sha=saved['baseline']['labels_sha256']
    if digest(labels_path)!=expected_sha:raise ValueError('Comparison reference labels changed')
    labels=read_json(labels_path)
    if labels.get('source_sha256')!=base_meta['source_sha256']:raise ValueError('Reference source differs')
    measured=compare_frames(before,after,labels['frames'],mode='additive')
    for key in ('mode','processed_frames','visible_annotated_frames','reviewed_absence_frames',
                'uncertain_frames_excluded','unannotated_frames_excluded','scores','correct_gain',
                'gained_correct_frames','lost_baseline_correct_frames','new_wrong_frames',
                'unscored_addition_frames','baseline_observed_outputs_unchanged','passed'):
        if saved[key]!=measured[key]:raise ValueError(f'Saved comparison does not recompute: {key}')
    hashes={str(Path(comparison).resolve()):digest(comparison),str(labels_path):expected_sha}
    for metadata in (base_meta,new_meta):
        for key,sha in [('source','source_sha256'),('summary','summary_sha256'),('tracks','tracks_sha256')]:
            hashes[metadata[key]]=metadata[sha]
        for key,value in metadata['models'].items():
            for model in value if key=='auxiliary_models' else [value]:hashes[model['path']]=model['sha256']
    additions=after.loc[after.state.eq('observed')&before.state.ne('observed'),'source_frame'].astype(int).tolist()
    stats=dict(processed_frames=measured['processed_frames'],source_start_frame=base_meta['source_start_frame'],
        source_fps=base_meta['source_fps'],duration_seconds=base_meta['processed_frames']/base_meta['source_fps'],
        visible_annotated_frames=measured['visible_annotated_frames'],uncertain_frames_excluded=measured['uncertain_frames_excluded'],
        unannotated_frames_excluded=measured['unannotated_frames_excluded'],reviewed_absence_frames=measured['reviewed_absence_frames'],
        before=measured['scores']['baseline'],after=measured['scores']['trial'],correct_gain=measured['correct_gain'],
        added_observed_frames=additions,addition_count=len(additions),
        baseline_observed_outputs_unchanged=measured['baseline_observed_outputs_unchanged'],
        center_tolerance_pixels=measured['center_tolerance_pixels'],case=saved.get('case'),source_game=saved.get('source_game'),
        prior_exposure=saved.get('prior_exposure'),evaluation_code_sha256=saved.get('evaluation_code_sha256'),
        verified_comparison_passed=measured['passed'])
    return before,after,base_meta,new_meta,stats,hashes


def _panel(image,row,color):
    height,width=image.shape[:2];scale=min(PANEL_WIDTH/width,PANEL_HEIGHT/height)
    target=(round(width*scale),round(height*scale));left=(PANEL_WIDTH-target[0])//2;top=(PANEL_HEIGHT-target[1])//2
    panel=np.zeros((PANEL_HEIGHT,PANEL_WIDTH,3),np.uint8)
    panel[top:top+target[1],left:left+target[0]]=cv2.resize(image,target,interpolation=cv2.INTER_AREA)
    if row['state']=='observed':
        x,y=float(row['x']),float(row['y'])
        if not 0<=x<width or not 0<=y<height:raise ValueError('Observed source position lies outside decoded image')
        point=(round(x*scale)+left,round(y*scale)+top)
        cv2.circle(panel,point,10,color,2,cv2.LINE_AA)
        cv2.circle(panel,point,1,color,-1,cv2.LINE_AA)
    return panel


def _shots(before,after,additions):
    numbers=before.source_frame.astype(int).tolist();choices=[numbers[0],numbers[-1]]
    if additions:
        choices.extend(additions[round(i)] for i in np.linspace(0,len(additions)-1,5))
        chosen=set(additions);origins={}
        for row in after.to_dict('records'):
            if row['source_frame'] in chosen:origins.setdefault(str(row.get('origin')),int(row['source_frame']))
        choices.extend(origins.values())
    return sorted(dict.fromkeys(choices))[:9]


def _page(stats,stills):
    before,after=stats['before'],stats['after'];visible=stats['visible_annotated_frames']
    recall=lambda value:f'{100*value:.2f}%' if value is not None else 'غير مقاس'
    cards=''.join(f'<button class="shot" type="button" data-frame="{item["source_frame"]}"><img src="{escape(item["image"])}" alt="مقارنة الإطار {item["source_frame"]}" loading="lazy"><span>الإطار {item["source_frame"]} · {"رصد إضافي" if item["added"] else "مقارنة"}</span></button>' for item in stills)
    return f'''<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>مقارنة تتبع الكرة قبل وبعد التحسين</title>
<style>*{{box-sizing:border-box}}body{{font:17px system-ui;line-height:1.8;background:#10191e;color:#edf3f4;margin:0;padding:28px 20px}}main{{max-width:1320px;margin:auto}}h1{{font-size:30px;margin:0 0 10px}}p{{max-width:1100px}}.stats,.shots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:14px;margin:22px 0}}.card,.note{{background:#1d303a;padding:16px;border-radius:10px}}.card b{{display:block;font-size:28px}}video{{width:100%;height:auto;background:#000;border-radius:8px}}.legend{{display:flex;flex-wrap:wrap;gap:18px}}.legend i{{width:14px;height:14px;border-radius:50%;display:inline-block;margin-left:6px}}.shot{{border:1px solid #36535e;background:#1d303a;color:#edf3f4;padding:8px;border-radius:8px;cursor:pointer}}.shot img{{display:block;width:100%;height:auto}}.shot span{{display:block;margin:6px}}button:focus-visible,a:focus-visible{{outline:3px solid #89dce0;outline-offset:3px}}a{{color:#89dce0}}small{{color:#c0d0d5}}@media(max-width:600px){{body{{padding:18px 12px}}h1{{font-size:25px}}}}
</style></head><body><main>
<h1>مقارنة تتبع الكرة قبل وبعد التحسين</h1>
<p>مقطع مراجعة مدته <b dir="ltr">{stats['duration_seconds']:g}</b> ثانية، من نفس الفيديو ونفس الإطارات. اليسار قبل التحسين، واليمين بعده. العلامات تمثل قياسات من الإطار الحالي؛ لا تُرسم مواضع متوقعة عندما لا يرصد النظام الكرة.</p>
<div class="stats">
<div class="card">مواضع صحيحة ضمن {stats['center_tolerance_pixels']:g} بكسل من المرجع<b id="correct-counts" dir="ltr">{before['correct_centers']} → {after['correct_centers']} / {visible}</b><small>على الإطارات المرئية ذات التعليم المرجعي فقط</small></div>
<div class="card">استرجاع الكرة على الإطارات المرئية<b id="recall-counts" dir="ltr">{recall(before['visible_frame_recall'])} → {recall(after['visible_frame_recall'])}</b></div>
<div class="card">قياسات أضافتها النسخة الجديدة<b id="addition-count" dir="ltr">+{stats['addition_count']}</b><small>التحسن في المواضع الصحيحة: {stats['correct_gain']}</small></div>
<div class="card">مواضع خاطئة على الإطارات المرئية المعلّمة<b id="wrong-counts" dir="ltr">{before['wrong_centers_on_visible_frames']} → {after['wrong_centers_on_visible_frames']}</b></div>
</div>
<div class="legend"><span><i style="background:rgb(65,165,255)"></i>أزرق: الرصد السابق</span><span><i style="background:rgb(255,175,0)"></i>برتقالي: الرصد الحالي</span><span><i style="background:rgb(255,75,235)"></i>بنفسجي: رصد إضافي</span></div>
<video id="comparison-video" controls preload="metadata" width="1280" height="400" src="comparison.webm" playsinline></video>
<p class="note">استُبعدت <b>{stats['uncertain_frames_excluded']}</b> إطارًا ذات تعليم غير مؤكد من حساب دقة المواضع. هذا مقطع معروف استخدمناه في المراجعة، ولا يثبت دقة مباراة جديدة أو كاملة. لا تُعرض علامات المرجع على الفيديو. هذه الأرقام لا تثبت الاستحواذ الرسمي أو هوية اللاعبين أو صحة التمريرات أو التشغيل المباشر.</p>
<p><small>عدد الإطارات: <span id="frame-count" dir="ltr">{stats['processed_frames']}</span> · المعدل الأصلي: <span dir="ltr">{stats['source_fps']:g} FPS</span> · الإطارات المرجعية لغياب الكرة: {stats['reviewed_absence_frames']}. لا يثبت هذا المقطع الدقة العامة لكشف الكرة.</small></p>
<h2>إطارات للمراجعة</h2><p>اضغط أي صورة للانتقال إلى إطارها في المقارنة.</p><div class="shots">{cards}</div>
<p><a href="comparison_snapshot.json">تقرير المقارنة الموثّق</a> · <a href="manifest.json">ملف التحقق والمصادر</a></p>
<script>document.querySelectorAll('[data-frame]').forEach(button=>button.addEventListener('click',()=>{{const video=document.getElementById('comparison-video');video.currentTime=(Number(button.dataset.frame)-{stats['source_start_frame']}+.1)/{stats['source_fps']};video.scrollIntoView({{behavior:'smooth',block:'center'}});}}));</script>
</main></body></html>'''


def build(baseline=BASELINE,candidate=CANDIDATE,comparison=COMPARISON,output=OUTPUT):
    baseline,candidate,comparison,output=map(lambda path:Path(path).resolve(),(baseline,candidate,comparison,output))
    if output.exists():raise FileExistsError('Preserve previous rendered comparison')
    before,after,base_meta,new_meta,stats,hashes=_verify_inputs(baseline,candidate,comparison)
    builder_sha=digest(Path(__file__));hashes[str(Path(__file__))]=builder_sha
    count=stats['processed_frames'];fps=stats['source_fps'];start=stats['source_start_frame'];added=set(stats['added_observed_frames'])
    selected=set(_shots(before,after,stats['added_observed_frames']))
    source=Path(base_meta['source']);cap=cv2.VideoCapture(str(source))
    writer=None;stills=[];canvas_shape=(HEADER+PANEL_HEIGHT,2*PANEL_WIDTH)
    try:
        if not cap.isOpened() or not math.isclose(cap.get(cv2.CAP_PROP_FPS),fps,abs_tol=.001,rel_tol=0):
            raise ValueError('Decoded source FPS differs from verified comparison')
        if cap.get(cv2.CAP_PROP_FRAME_COUNT)<start+count or not cap.set(cv2.CAP_PROP_POS_FRAMES,start):raise ValueError('Source does not cover requested window')
        output.mkdir(parents=True);(output/'stills').mkdir()
        writer=cv2.VideoWriter(str(output/'comparison.webm'),cv2.VideoWriter_fourcc(*'VP80'),fps,(2*PANEL_WIDTH,HEADER+PANEL_HEIGHT))
        if not writer.isOpened():raise OSError('Cannot open browser-playable VP8 output')
        for old,new in zip(before.to_dict('records'),after.to_dict('records')):
            n=int(old['source_frame']);ok,image=cap.read()
            if not ok:raise ValueError(f'Source ended at frame{n}')
            canvas=np.zeros((*canvas_shape,3),np.uint8);canvas[:HEADER]=(23,28,30)
            canvas[HEADER:,:PANEL_WIDTH]=_panel(image,old,BLUE)
            canvas[HEADER:,PANEL_WIDTH:]=_panel(image,new,MAGENTA if n in added else ORANGE)
            label_before='OBSERVED' if old['state']=='observed' else 'UNKNOWN'
            label_after='OBSERVED +NEW' if n in added else 'OBSERVED' if new['state']=='observed' else 'UNKNOWN'
            cv2.putText(canvas,f'BEFORE | {label_before} | frame {n}',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,BLUE,1,cv2.LINE_AA)
            cv2.putText(canvas,f'AFTER | {label_after} | frame {n}',(PANEL_WIDTH+12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,MAGENTA if n in added else ORANGE,1,cv2.LINE_AA)
            writer.write(canvas)
            if n in selected:
                relative=f'stills/frame_{n:04}.jpg'
                if not cv2.imwrite(str(output/relative),canvas,[cv2.IMWRITE_JPEG_QUALITY,94]):raise OSError('Could not save comparison still')
                stills.append(dict(source_frame=n,image=relative,added=n in added,sha256=digest(output/relative)))
        writer.release();writer=None
    finally:
        cap.release()
        if writer is not None:writer.release()
    encoded=cv2.VideoCapture(str(output/'comparison.webm'))
    try:
        encoded_fps=encoded.get(cv2.CAP_PROP_FPS);encoded_width=encoded.get(cv2.CAP_PROP_FRAME_WIDTH);encoded_height=encoded.get(cv2.CAP_PROP_FRAME_HEIGHT)
        decoded=sum(1 for _ in iter(encoded.grab,False))
    finally:encoded.release()
    if decoded!=count or not math.isclose(encoded_fps,fps,abs_tol=.001,rel_tol=0) or (encoded_width,encoded_height)!=(2*PANEL_WIDTH,HEADER+PANEL_HEIGHT):
        raise ValueError('Rendered video frame count/FPS/dimensions differ')
    for filename,expected in hashes.items():
        if digest(filename)!=expected:raise ValueError(f'Input changed during rendering: {filename}')
    (output/'index.html').write_text(_page(stats,stills),encoding='utf-8')
    write_new(output/'comparison_snapshot.json',read_json(comparison))
    write_new(output/'stats.json',stats)
    if stills:
        thumbnails=[cv2.resize(cv2.imread(str(output/row['image'])),(640,200),interpolation=cv2.INTER_AREA) for row in stills]
        if len(thumbnails)%2:thumbnails.append(np.zeros_like(thumbnails[0]))
        sheet=np.vstack([np.hstack(thumbnails[i:i+2]) for i in range(0,len(thumbnails),2)])
        if not cv2.imwrite(str(output/'contact_sheet.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,93]):raise OSError('Could not save comparison contact sheet')
    manifest=dict(schema='before_after_ball_review019',source=str(source),source_sha256=base_meta['source_sha256'],
        source_start_frame=start,processed_frames=count,source_fps=fps,duration_seconds=count/fps,
        output_width=2*PANEL_WIDTH,output_height=HEADER+PANEL_HEIGHT,codec='VP8',decoded_frames=decoded,
        encoded_fps=encoded_fps,encoded_duration_seconds=decoded/encoded_fps,
        input_sha256=hashes,baseline=base_meta,candidate=new_meta,stats=stats,
        builder_sha256=builder_sha,video_sha256=digest(output/'comparison.webm'),html_sha256=digest(output/'index.html'),
        comparison_snapshot_sha256=digest(output/'comparison_snapshot.json'),stats_sha256=digest(output/'stats.json'),
        contact_sheet_sha256=digest(output/'contact_sheet.jpg') if stills else None,stills=stills,
        ground_truth_overlay=False,positions_are_current_measured_csv_only=True,inference_performed=False,
        limits='Known-game development/regression review. Provider labels check saved metrics only. Uncertain frames excluded. No full-match accuracy, global precision, possession, player identity, or real-time claim.')
    write_new(output/'manifest.json',manifest)
    print(json.dumps(dict(output=str(output),decoded_frames=decoded,fps=encoded_fps,duration_seconds=decoded/encoded_fps,
        correct_before=stats['before']['correct_centers'],correct_after=stats['after']['correct_centers'],added=len(added)),ensure_ascii=False),flush=True)
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--candidate',type=Path,default=CANDIDATE);parser.add_argument('--comparison',type=Path,default=COMPARISON)
    parser.add_argument('--output',type=Path,default=OUTPUT);args=parser.parse_args(argv)
    cv2.setNumThreads(2);build(**vars(args))

if __name__=='__main__':main()
