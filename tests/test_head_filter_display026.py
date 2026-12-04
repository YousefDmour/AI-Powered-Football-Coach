"""Optional per-frame head-filter provenance without changing control decisions."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tests.test_control_profile_integration import canonical_digest, moving_replay
from vision.video_dashboard import load_timeline, prepare


REASON = 'persistent_anatomical_head_attachment_suspect'
MARKER = {'method': 'anatomical_head026', 'reason': REASON}


def mark_rows(path, indices=(6,), **changes):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    fields += ['head_filter_applied', 'head_filter_reason']
    for index, row in enumerate(rows):
        row.update(head_filter_applied='0', head_filter_reason='')
        if index in indices:
            row.update(head_filter_applied='1', head_filter_reason=REASON)
            row.update(changes)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize('profile', ['standard', 'temporal', 'guarded'])
def test_optional_marker_preserves_all_control_fields_and_legacy_frames(tmp_path, profile):
    data = moving_replay(tmp_path)
    baseline = load_timeline(data['players'], data['balls'], control_profile=profile)
    mark_rows(data['balls'])
    marked = load_timeline(data['players'], data['balls'], control_profile=profile)
    assert marked['frames'][6]['ball_filter'] == MARKER
    assert marked['frames'][6]['ball'] is None
    assert marked['frames'][6]['possession']['reason'] == 'ball_missing'
    assert all('ball_filter' not in frame for index, frame in enumerate(marked['frames']) if index != 6)
    stripped = deepcopy(marked)
    stripped['frames'][6].pop('ball_filter')
    assert stripped == baseline
    assert set(marked) == set(baseline)


@pytest.mark.parametrize('flag', ['', '0', 'false'])
def test_unmarked_optional_columns_keep_exact_legacy_timeline(tmp_path, flag):
    data = moving_replay(tmp_path)
    baseline = load_timeline(data['players'], data['balls'])
    # An unmarked row does not gain provenance, including an observed row.
    mark_rows(data['balls'], indices=(0,), head_filter_applied=flag)
    assert load_timeline(data['players'], data['balls']) == baseline
    assert canonical_digest(baseline['frames']) == '442e4b5a9d47e077f7d058926647cfbad7d2d0cbae5d7888d69911a4e1ad2504'


@pytest.mark.parametrize('changes', [
    {'state': 'observed', 'x': '100', 'y': '100'},
    {'state': 'pending'},
    {'x': '100'},
    {'y': '100'},
    {'head_filter_reason': 'unrecognized_reason'},
    {'head_filter_reason': ''},
])
def test_marked_contradictions_and_unknown_reasons_are_rejected(tmp_path, changes):
    data = moving_replay(tmp_path)
    mark_rows(data['balls'], **changes)
    with pytest.raises(ValueError, match='Head-filter metadata'):
        load_timeline(data['players'], data['balls'])


def test_marked_timeline_rebuilds_and_renders_the_existing_profile(tmp_path):
    data = moving_replay(tmp_path)
    mark_rows(data['balls'])
    selected = load_timeline(data['players'], data['balls'], control_profile='guarded')
    original = {path: path.read_bytes() for path in (data['source'], data['players'], data['balls'])}
    output = tmp_path / 'head_filter_bundle'
    prepare(data['players'], data['balls'], output, control_profile='guarded')
    delivered = json.loads((output / 'data.json').read_text(encoding='utf-8'))
    overlay = json.loads((output / 'overlay.json').read_text(encoding='utf-8'))
    delivered.pop('video_overlay')
    assert delivered == selected
    assert delivered['frames'][6]['ball_filter'] == MARKER
    assert overlay['timeline_sha256'] == canonical_digest(selected)
    assert (output / 'clip.webm').stat().st_size > 0
    assert original == {path: path.read_bytes() for path in original}


def test_arabic_message_and_export_use_only_current_and_prefix_metadata(tmp_path):
    if shutil.which('node') is None:
        pytest.skip('Node unavailable')
    data = moving_replay(tmp_path)
    # A second marker after the selected frame must not appear in its export.
    mark_rows(data['balls'], indices=(6, 11), state='unknown', x='', y='')
    timeline = load_timeline(data['players'], data['balls'], control_profile='guarded')
    timeline['quality'] = {'all_clip_count': 999}
    timeline['filter_summary'] = {'withheld_frames': 2, 'raw_rejected_xy': [123, 456]}
    fixture = tmp_path / 'ui.json'
    fixture.write_text(json.dumps(timeline), encoding='utf-8')
    script = r'''
const fs=require('node:fs'),vm=require('node:vm');
const bundle=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const nodes={};let exported;
const get=id=>nodes[id]||={textContent:'',hidden:false,value:0,listeners:{},addEventListener(name,fn){this.listeners[name]=fn;}};
get('vision-video').currentTime=0;get('vision-video').duration=bundle.frames.length/bundle.fps;
const context={document:{getElementById:get,createElement:()=>({click(){}})},window:{location:{hash:''}},console,
setTimeout:fn=>fn(),Blob:class{constructor(parts){this.parts=parts;}},
URL:{createObjectURL(blob){exported=JSON.parse(blob.parts[0]);return 'blob:test';},revokeObjectURL(){}},
fetch:async path=>path.includes('quality')?{ok:false,status:404}:{ok:true,status:200,json:async()=>bundle}};
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
setImmediate(()=>setImmediate(()=>{
  get('vision-video').listeners.loadedmetadata();
  const before=get('vision-control-reason').textContent;
  get('vision-export').listeners.click();const firstExport=exported;
  get('vision-video').currentTime=6.01/bundle.fps;get('vision-video').listeners.seeked();
  const withheld=get('vision-control-reason').textContent;
  get('vision-export').listeners.click();const filteredExport=exported;
  get('vision-video').currentTime=7.01/bundle.fps;get('vision-video').listeners.seeked();
  const after=get('vision-control-reason').textContent;
  console.log(JSON.stringify({before,withheld,after,firstExport,filteredExport}));
}));
'''
    asset = Path(__file__).resolve().parents[1] / 'live/web/vision.js'
    result = subprocess.run(['node', '-e', script, str(asset), str(fixture)],
                            capture_output=True, text=True, encoding='utf-8', check=True)
    displayed = json.loads(result.stdout)
    assert 'رأس لاعب' not in displayed['before']
    assert displayed['withheld'] == 'استُبعد رصد غير موثوق قرب رأس لاعب'
    assert 'رأس لاعب' not in displayed['after']
    assert displayed['firstExport']['frames'] == timeline['frames'][:1]
    exported = displayed['filteredExport']
    assert exported['frames'] == timeline['frames'][:7]
    assert exported['frames'][-1]['ball_filter'] == MARKER
    assert exported['frames'][-1]['possession']['reason'] == 'ball_missing'
    assert exported['through_source_frame'] == data['start'] + 6
    assert not {'quality', 'review', 'timing', 'measurement_coverage', 'filter_summary',
                'head_filter', 'raw_rejected_xy', 'withheld_frames'}.intersection(exported)
    assert 'raw_rejected_xy' not in json.dumps(exported)
