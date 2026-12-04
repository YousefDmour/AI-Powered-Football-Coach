"""Render a source-bound evaluation review without using reference labels in inference."""
import argparse
from pathlib import Path
from html import escape
import hashlib
import json
import cv2
import pandas as pd


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def percent(n):return f'{n:.1%}' if n is not None else 'غير متاح'


def build(replay, report_file, output, players_csv=None):
    replay,report_file,output=map(lambda p:Path(p).resolve(),(replay,report_file,output))
    if output.exists():raise FileExistsError('Choose a new review destination')
    report=read(report_file);source=Path(report['provenance']['source'])
    if digest(source)!=report['source_sha256']:raise ValueError('Review source changed')
    timeline=read(replay/'bundle/data.json');frames=timeline['frames'];count=report['processed_frames'];fps=report['source_fps']
    if len(frames)!=count or [r['source_frame'] for r in frames]!=list(range(count)):raise ValueError('Incomplete review timeline')
    refs=read(source.parent/'labels.json')
    if refs['source_sha256']!=report['source_sha256']:raise ValueError('Reference source mismatch')
    labels={r['source_frame']:r for r in refs['frames']}
    people_file=Path(players_csv).resolve() if players_csv is not None else replay/'players/tracks.csv'
    expected_people=report['provenance']['tracks_sha256'].get(str(people_file))
    if expected_people!=digest(people_file):raise ValueError('Review people cache differs from assessment')
    expected_bundle=report['provenance'].get('bundle_sha256')
    if expected_bundle and digest(replay/'bundle/data.json')!=expected_bundle:raise ValueError('Review timeline changed')
    tracks=pd.read_csv(people_file);people={int(n):r.to_dict('records') for n,r in tracks.groupby('source_frame')}
    interesting=[]
    details=report['ball']['details']
    bad=[r for r in details if r['visibility']=='visible' and (r['prediction_state']!='observed' or (r['center_error_pixels'] or 0)>20)]
    risks=report['wrong_ball_input_control_risk']['wrong_ball_input_details']
    added=report.get('patch_added_frames',[])
    for item in [{'source_frame':n} for n in added]+risks+bad+[{'source_frame':n} for n in [0,count//4,count//2,3*count//4,count-1]]:
        n=item['source_frame']
        if all(abs(n-old)>=max(1,round(fps)) for old in interesting):interesting.append(n)
        if len(interesting)>=8:break
    interesting=set(interesting);output.mkdir(parents=True)
    cap=cv2.VideoCapture(str(source));writer=cv2.VideoWriter(str(output/'evaluation.webm'),cv2.VideoWriter_fourcc(*'VP80'),fps,(960,580))
    if not cap.isOpened() or not writer.isOpened():cap.release();writer.release();raise OSError('Review video I/O unavailable')
    shots=[]
    try:
        for n,frame in enumerate(frames):
            ok,image=cap.read()
            if not ok:raise ValueError('Source ended early')
            sx,sy=960/image.shape[1],540/image.shape[0]
            canvas=cv2.copyMakeBorder(cv2.resize(image,(960,540)),40,0,0,0,cv2.BORDER_CONSTANT,value=(23,28,30))
            control=frame.get('possession',{});owner=control.get('track_id')
            for row in people.get(n,[]):
                x1,y1,x2,y2=[float(row[k]) for k in ['x1','y1','x2','y2']]
                a=(round(x1*sx),round(y1*sy)+40);b=(round(x2*sx),round(y2*sy)+40)
                active=owner is not None and row['track_id']==owner
                color=(50,240,70) if active else {'team_a':(230,130,50),'team_b':(230,230,230)}.get(row['team'],(140,140,140))
                cv2.rectangle(canvas,a,b,color,3 if active else 1)
                if active:cv2.putText(canvas,'CONTROL '+str(owner),(a[0],max(56,a[1]-4)),0,.43,color,1,cv2.LINE_AA)
            truth=labels[n]
            if truth['visibility']=='visible':cv2.circle(canvas,(round(truth['center'][0]*sx),round(truth['center'][1]*sy)+40),12,(255,255,0),2)
            if frame['ball'] is not None:cv2.circle(canvas,(round(frame['ball']['x']*sx),round(frame['ball']['y']*sy)+40),6,(255,80,255) if n in added else (0,160,255),2)
            cv2.putText(canvas,f'CYAN:REFERENCE (EVALUATION ONLY) | ORANGE:MODEL | GREEN:CONTROL | frame {n}',(10,24),0,.48,(240,240,240),1,cv2.LINE_AA)
            writer.write(canvas)
            if n in interesting:
                filename=f'frame_{n:04}.jpg';cv2.imwrite(str(output/filename),canvas)
                detail=next(r for r in details if r['source_frame']==n)
                shots.append(dict(source_frame=n,image=filename,reason=control.get('reason'),ball_error=detail['center_error_pixels'],ball_state=detail['prediction_state']))
            if (n+1)%150==0:print('review',n+1,'/',count,flush=True)
    finally:cap.release();writer.release()
    check=cv2.VideoCapture(str(output/'evaluation.webm'));decoded=sum(1 for _ in iter(check.grab,False));actual_fps=check.get(cv2.CAP_PROP_FPS);check.release()
    if decoded!=count or abs(actual_fps-fps)>.001:raise ValueError('Encoded video timeline mismatch')
    ball,person,control=report['ball'],report['person'],report['control']
    reasons=control.get('abstention_reasons',control.get('reason_counts',{}))
    reasons={key:value for key,value in reasons.items() if key!='controlled'}
    rows=''.join(f'<tr><td>{escape(str(k))}</td><td>{v}</td></tr>' for k,v in reasons.items())
    cards=''.join(f'<button class="shot" data-frame="{r["source_frame"]}"><img src="{r["image"]}"><span>إطار {r["source_frame"]} · {escape(str(r["reason"]))} · خطأ الكرة {r["ball_error"] if r["ball_error"] is not None else "غير مقاس"}</span></button>' for r in shots)
    stats=[('إطارات المقطع',str(count)),('كشف اللاعبين Recall',percent(person['detection_recall'])),('كشف اللاعبين Precision',percent(person['detection_precision'])),('تبدّل أرقام اللاعبين',str(person['id_switches'])),('الكرة الصحيحة / المرجع المرئي',f'{ball["correct_centers"]} / {ball["visible_annotated_frames"]}'),('Recall الكرة',percent(ball['visible_frame_recall'])),('تغطية حسم السيطرة',percent(control['resolved_control_coverage']))]
    summary=''.join(f'<div><strong>{escape(name)}</strong><b dir="ltr">{escape(value)}</b></div>' for name,value in stats)
    experiment_note='<p class="note">تجربة اختيارية: البنفسجي استرجاع المصنّف الجديد. أضاف خمسة إطارات صحيحة في التطوير، ولم يضف رصدًا في مقطع التحقق الجديد. النسخة الافتراضية بقيت كما هي.</p>' if added else ''
    page='''<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>مراجعة الاختبار المتكامل</title><style>body{font:17px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;background:#10191e;color:#edf3f4;line-height:1.8}a{color:#87dbce}video{width:100%;background:#000}.stats,.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.stats div,.note{background:#1e3038;padding:15px;border-radius:8px}b{display:block;font-size:24px}table{width:100%;border-collapse:collapse}td{padding:8px;border-bottom:1px solid #48616a;direction:ltr;text-align:center}.shot{background:#1e3038;color:white;border:0;padding:8px;cursor:pointer}.shot img{width:100%}h2{margin-top:32px}</style><h1>اختبار النظام على مقطع جديد مدته 30 ثانية</h1><p>مقطع جديد من مباراة سبق استخدامها في التطوير. لا تمثل هذه النتيجة اختبار مباراة كاملة أو مباراة غير مرئية سابقًا.</p><div class="stats">'''+summary+'''</div>'''+experiment_note+'''<h2>فيديو المراجعة</h2><p>السماوي هو مرجع التقييم فقط، والبرتقالي قياس النظام، والأخضر قرار السيطرة التجريبي. المراجع لم تدخل كشف النظام.</p><video id="review" controls preload="metadata" src="evaluation.webm"></video><p class="note">الاقتراب من القدم وتغطية الحسم لا يثبتان الاستحواذ الرسمي أو هوية اللاعب أو صحة التمريرات. مواضع الكرة ذات المرجع غير المؤكد مستبعدة من قياس دقة الكرة. الأرقام الظاهرة معرّفات مؤقتة.</p><h2>حالات تحتاج مراجعة</h2><p>اضغط الصورة للانتقال إلى إطارها في الفيديو.</p><div class="shots">'''+cards+'''</div><h2>أسباب عدم الحسم</h2><table>'''+rows+'''</table><p><a href="../assessment.json">القياسات الكاملة والمصادر</a></p><script>document.querySelectorAll('[data-frame]').forEach(b=>b.onclick=()=>{const v=document.querySelector('video');v.currentTime=Number(b.dataset.frame)/'''+str(fps)+''';v.scrollIntoView({behavior:'smooth',block:'center'});});</script></html>'''
    (output/'index.html').write_text(page,encoding='utf-8')
    manifest=dict(source_sha256=report['source_sha256'],report_sha256=digest(report_file),builder_sha256=digest(Path(__file__)),video_sha256=digest(output/'evaluation.webm'),processed_frames=count,fps=fps,decoded_frames=decoded,review_frames=shots,ground_truth_used_only_for_evaluation_overlay=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('review ready',output,flush=True)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--replay',type=Path,required=True);parser.add_argument('--report',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--players',type=Path);args=parser.parse_args();cv2.setNumThreads(2);build(args.replay,args.report,args.output,args.players)

if __name__=='__main__':main()
