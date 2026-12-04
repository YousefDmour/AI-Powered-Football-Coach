"""Lock explicitly nonhuman visual review before comparing frozen predictions."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
from vision.evaluate_control_review import manifest_data, _labels, evaluate, digest, write_new


def finalize(manifest_file, parts, output):
    manifest_file=Path(manifest_file).resolve();output=Path(output)
    if output.exists():raise FileExistsError(output)
    manifest,sources,samples=manifest_data(manifest_file)
    rows={};audits={};part_records=[]
    for filename in parts:
        filename=Path(filename).resolve();part=json.loads(filename.read_text(encoding='utf-8-sig'))
        sid=part['source_id']
        if sid not in sources:raise ValueError('Unknown assistant review source')
        if sid in {r['source_id'] for r in part_records}:raise ValueError('Duplicate review part source')
        expected={key for key,s in samples.items() if s['source_id']==sid}
        annotations=part['annotations'];audit=part['audit']
        if {row['sample_id'] for row in annotations}!=expected or len(annotations)!=len(expected):raise ValueError('Incomplete or duplicated source review')
        if {row['sample_id'] for row in audit}!=expected or len(audit)!=len(expected):raise ValueError('Missing per-frame visual audit')
        for row in annotations:
            if row['sample_id'] in rows or row['source_id']!=sid:raise ValueError('Duplicate or mismatched annotation')
            # Copy actual observations only; no defaults can turn a missing label into absence.
            rows[row['sample_id']]={key:row[key] for key in ('sample_id','source_id','source_frame','category','team','owner_point','no_controller','notes','reviewed_at','blinded_at_label')}
        for item in audit:
            key=item['sample_id'];sample=samples[key];viewed=[]
            if item['confidence'] not in ('high','medium','low'):raise ValueError('Invalid visual confidence')
            for relative in item['viewed_images']:
                path=Path(relative);path=path.resolve() if path.is_absolute() else (manifest_file.parent/path).resolve()
                if not path.is_relative_to(manifest_file.parent) or not path.is_file():raise ValueError('Viewed image outside raw public source')
                viewed.append(path)
            if (manifest_file.parent/sample['image']).resolve() not in viewed:raise ValueError('Sample original must have been visually viewed')
            audits[key]={**item,'viewed_images':[{'path':str(p.relative_to(manifest_file.parent)),'sha256':digest(p)} for p in viewed]}
        part_records.append({'path':str(filename),'source_id':sid,'sha256':digest(filename)})
    _labels(list(rows.values()),samples,sources)
    now=datetime.now(timezone.utc).isoformat()
    review={'schema':'visible_control_review021','review_manifest_sha256':digest(manifest_file),
        'sources':[{'id':sid,'source_sha256':s['source_sha256']} for sid,s in sources.items()],
        'reviewer':{'id':'assistant_blinded_visual022','type':'assistant','independent':False,'blinded':True},
        'review_phase':'blind_locked','locked_at':now,'reveal_exposed_at':None,
        'team_labels':{sid:s['team_labels'] for sid,s in sources.items()},
        'team_mapping_verified':{sid:True for sid in sources},
        'annotations':[rows[key] for key in samples],
        'locked_review_json':None,'locked_review_sha256':None}
    text=json.dumps(review,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    review['locked_review_json']=text;review['locked_review_sha256']=hashlib.sha256(text.encode('utf-8')).hexdigest()
    write_new(output,review)
    audit_file=output.with_name(output.stem+'_audit.json')
    write_new(audit_file,{'schema':'assistant_visual_audit022','review_sha256':digest(output),'parts':part_records,'samples':[audits[key] for key in samples],
        'reference_is_human':False,'independent':False,'model_decisions_seen_before_lock':False,'category_counts':dict(Counter(r['category'] for r in rows.values()))})
    return review


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--parts',type=Path,nargs='+',required=True)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True)
    a=p.parse_args()
    if a.evaluation.exists():raise FileExistsError(a.evaluation)
    review=finalize(a.manifest,a.parts,a.review)
    # Model data may be opened only after the original-frame annotations are committed.
    result=evaluate(a.manifest,a.review,a.predictions,a.evaluation)
    print(json.dumps({'reviewed':len(review['annotations']),'evidence_classification':result['evidence_classification'],'category_counts':result['category_counts'],'sample_metrics':result['sample_metrics']},ensure_ascii=False))

if __name__=='__main__':main()
