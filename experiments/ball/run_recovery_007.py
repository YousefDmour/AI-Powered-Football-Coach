"""Measure detector recall ceilings and higher-resolution causal association."""
from pathlib import Path
import sys, json, math, time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
p = Path('outputs/ball_training/run_resolution_fallback.py')
exec(compile(p.read_text().split('results={')[0],str(p),'exec'))
out=work/'recovery_007'; out.mkdir(exist_ok=True)

def run_probe(frames, local):
    names=('960','1280','1920','tiles')
    trackers={k:RecentAssociation() for k in names}
    rows={k:[] for k in (*names,'dual','recovery')}; labels=[]; cached=[]; prev=None
    for n,image,label in frames:
        thumb=cv2.cvtColor(cv2.resize(image,(160,90)),cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([thumb],[0,1],None,[24,16],[0,180,0,256]); cv2.normalize(hist,hist)
        cut=prev is not None and cv2.compareHist(prev,hist,cv2.HISTCMP_BHATTACHARYYA)>.65
        if cut:
            for t in trackers.values(): t.reset()
        prev=hist
        boxes=(local_people.get_group(n)[['x1','y1','x2','y2']].values.tolist() if n in local_people.groups else []) if local else people_model.predict(image,classes=[0],conf=.2,imgsz=1280,device=0,verbose=False)[0].boxes.xyxy.tolist()
        raw={}; observations={}; times={}
        for name in names:
            started=time.perf_counter()
            if name=='tiles':
                h,w=image.shape[:2]; side=min(640,h,w)
                xs=sorted(set([0,max(0,w-side),*range(0,max(1,w-side),side//2)]))
                ys=sorted(set([0,max(0,h-side),*range(0,max(1,h-side),side//2)]))
                windows=[(x,y) for y in ys for x in xs]
                pred=model.predict([image[y:y+side,x:x+side] for x,y in windows],classes=[0],conf=.05,imgsz=640,device=0,verbose=False)
            else:
                windows=[(0,0)]; pred=model.predict(image,classes=[0],conf=.05,imgsz=int(name),device=0,verbose=False)
            found=[]
            for (x,y),prediction in zip(windows,pred):
                b=prediction.boxes
                for box,c in zip(b.xyxy.tolist(),b.conf.tolist()):
                    box=[box[0]+x,box[1]+y,box[2]+x,box[3]+y]
                    found.append(dict(bbox=box,confidence=c,near_person=not outside_people(box,boxes),strict=valid_ball(image,box)))
            found.sort(key=lambda c:c['confidence'],reverse=True)
            unique=[]
            for c in found:
                if not any(math.dist(center(c['bbox']),center(d['bbox']))<8 for d in unique):unique.append(c)
            raw[name]=unique
            observations[name]=trackers[name].update([c for c in unique if c['strict']])
            times[name]=(time.perf_counter()-started)*1000
            rows[name].append(dict(source_frame=n,**observations[name]))
        for name,order in [('dual',('960','1280')),('recovery',names)]:
            obs=next((observations[k] for k in order if observations[k]['state']=='observed'),observations['960'])
            rows[name].append(dict(source_frame=n,**obs))
        if label:labels.append(label)
        cached.append(dict(source_frame=n,label=label,cut=cut,candidates=raw,times=times))
        if n%25==0:print('frame',n,flush=True)
    scores={k:evaluate(pd.DataFrame(v),labels) for k,v in rows.items()}
    for k,s in scores.items(): print(k,{a:s[a] for a in ('correct_centers','wrong_centers_on_visible_frames','missed_visible_frames','false_visible_on_not_visible_frames')},flush=True)
    return dict(scores=scores,cache=cached,model_sha256=pilot.digest(weights['baseline']),review_sha256=corr['review_sha256'])
for name,frames,is_local in [('soccer',soccernet(),False),('local',local_frames(),True)]:
    dest=out/(name+'.json')
    if not dest.exists():pilot.write_json(dest,run_probe(frames,is_local))
