import json
import pytest
from vision.evaluate_replay import assess, digest


def fixture(tmp_path):
    (tmp_path/'ball').mkdir()
    source=tmp_path/'video.mp4';source.write_bytes(b'source')
    meta=dict(source=str(source),source_sha256=digest(source),source_start_frame=20,processed_frames=2)
    (tmp_path/'ball/summary.json').write_text(json.dumps(meta))
    labels=tmp_path/'labels.json'
    return meta,labels


def test_evaluator_rejects_unrelated_source_before_scoring(tmp_path):
    meta,labels=fixture(tmp_path)
    labels.write_text(json.dumps(dict(source_sha256='wrong',frames=[])))
    with pytest.raises(ValueError,match='hash'):assess(tmp_path,labels)


def test_evaluator_rejects_duplicate_and_out_of_window_labels(tmp_path):
    meta,labels=fixture(tmp_path)
    for frames,message in [([dict(source_frame=20)]*2,'Duplicate'),([dict(source_frame=19)],'outside')]:
        labels.write_text(json.dumps(dict(source_sha256=meta['source_sha256'],frames=frames)))
        with pytest.raises(ValueError,match=message):assess(tmp_path,labels)


def test_evaluator_rejects_unusable_visible_reference(tmp_path):
    meta,labels=fixture(tmp_path)
    labels.write_text(json.dumps(dict(source_sha256=meta['source_sha256'],frames=[dict(source_frame=20,visibility='visible',center=[float('nan'),1])])) )
    with pytest.raises(ValueError,match='reference'):assess(tmp_path,labels)
