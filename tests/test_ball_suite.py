import json
import pytest
from vision.evaluate_ball_suite import digest, run


def setup_case(tmp_path):
    source=tmp_path/'source.mp4';source.write_bytes(b'source')
    model=tmp_path/'model.pt';model.write_bytes(b'model')
    tracks=tmp_path/'ball_tracks.csv'
    tracks.write_text('source_frame,state,x,y\n5,observed,10,20\n6,unknown,,\n7,unknown,,\n')
    meta=dict(source=str(source),source_sha256=digest(source),model=str(model),model_sha256=digest(model),source_start_frame=5,processed_frames=3)
    (tmp_path/'summary.json').write_text(json.dumps(meta))
    labels=tmp_path/'labels.json';labels.write_text(json.dumps(dict(source_sha256=digest(source),frames=[dict(source_frame=5,visibility='visible',center=[10,20]),dict(source_frame=6,visibility='not_visible'),dict(source_frame=7,visibility='uncertain') ])))
    case=dict(name='case',tracks=str(tracks),annotations=str(labels))
    manifest=tmp_path/'suite.json';manifest.write_text(json.dumps(dict(model_sha256=digest(model),cases=[case])))
    return manifest,tracks,labels,source,model


def test_suite_distinguishes_correct_absent_and_uncertain(tmp_path):
    manifest,*_=setup_case(tmp_path);r=run(manifest)
    assert r['totals']['correct_centers']==1
    assert r['totals']['reviewed_not_visible_frames']==1
    assert r['totals']['uncertain_frames_excluded']==1
    assert not r['validation_complete']


@pytest.mark.parametrize('target',['source','model','timeline','labels'])
def test_suite_rejects_stale_inputs_and_duplicate_rows(tmp_path,target):
    manifest,tracks,labels,source,model=setup_case(tmp_path)
    if target=='source':source.write_bytes(b'changed')
    elif target=='model':model.write_bytes(b'changed')
    elif target=='timeline':tracks.write_text(tracks.read_text()+'7,unknown,,\n')
    else:
        data=json.loads(labels.read_text());data['frames'].append(data['frames'][0]);labels.write_text(json.dumps(data))
    with pytest.raises(ValueError):run(manifest)
