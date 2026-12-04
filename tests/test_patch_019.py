"""Safety boundaries for019 context preparation and validation selection, CPU only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments.integrated import prepare_patch_019 as patches
from experiments.integrated.train_patch_019 import operating_point


def black_image():
    return np.zeros((720,1280,3),np.uint8)


@pytest.mark.parametrize('box',[
    [100,100,100,110], [100,100,110,100], [100,100,102.9,110],
    [100,100,137,110], [100,100,103,110], [100,100,float('nan'),110],
    [100,100,float('inf'),110], [-1,100,9,110], [1275,100,1285,110],
    [100,100,110], None,
])
def test_invalid_or_unsupported_proposal_geometry_cannot_be_negative(box):
    image=black_image()
    assert not patches.geometry_valid(box,image.shape)
    assert not patches.negative_candidate(image,box,[[500,500,510,510]])


def test_dark_geometry_valid_distractor_can_be_mined_without_a_white_requirement():
    image=black_image()
    assert patches.negative_candidate(image,[100,100,110,110],[[500,500,510,510]])


def test_missing_gt_never_means_negative_frame():
    assert not patches.negative_candidate(black_image(),[100,100,110,110],[])


def test_every_gt_excludes_nearby_negatives_even_when_another_gt_is_far():
    image=black_image()
    assert not patches.negative_candidate(image,[100,100,110,110],
                                         [[500,500,510,510],[130,100,140,110]])


def test_unsupported_large_gt_still_protects_a_large_exclusion_area():
    # GT size100 is ineligible for classifier positives, yet must protect300px.
    assert not patches.negative_candidate(black_image(),[100,100,110,110],[[200,100,300,200]])


def test_gt_distance_boundary_is_strict_and_forty_pixels_is_not_safe():
    image=black_image();candidate=[100,100,110,110]
    assert not patches.negative_candidate(image,candidate,[[140,100,150,110]])
    assert patches.negative_candidate(image,candidate,[[140.01,100,150.01,110]])


def test_green_pitch_white_ball_candidate_is_not_a_context_negative():
    image=black_image();image[:]=[0,180,0];image[100:111,100:111]=255
    assert not patches.negative_candidate(image,[100,100,110,110],[[500,500,510,510]])


def score_example(negatives=100):
    labels=np.r_[np.zeros(negatives,dtype=np.uint8),np.ones(20,dtype=np.uint8)]
    scores=np.r_[np.full(negatives,.9,dtype=np.float32),np.full(20,.95,dtype=np.float32)]
    return scores,labels,labels==1,np.zeros(len(labels),bool)


def test_zero_fp_threshold_excludes_float32_boundary_ties():
    point=operating_point(*score_example())
    assert point['threshold']>float(np.float32(.9))
    assert point['false_positive']==0
    assert point['nongreen_true_positive']==20 and point['qualified']


def test_exact_score_one_cannot_produce_a_qualified_zero_fp_point():
    scores,labels,ng,other=score_example();scores[:]=1
    point=operating_point(scores,labels,ng,other)
    assert point['threshold']>1 and point['false_positive']==0 and not point['qualified']


def test_one_percent_budget_is_counted_and_threshold_stays_at_least_point_nine():
    scores,labels,ng,other=score_example()
    scores[:100]=np.linspace(.1,.99,100);scores[100:]=.995
    point=operating_point(scores,labels,ng,other,maximum_fp_rate=.01)
    assert point['allowed_false_positives']==1
    assert point['false_positive']<=1 and point['threshold']>=.9


def test_fewer_than_one_hundred_validation_negatives_cannot_qualify():
    assert not operating_point(*score_example(99))['qualified']


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-0.01,1.01])
def test_invalid_scores_cannot_select_an_operating_point(value):
    scores,labels,ng,other=score_example();scores[0]=value
    with pytest.raises(ValueError):operating_point(scores,labels,ng,other)


def test_context_masks_must_be_positive_aligned_and_disjoint():
    scores,labels,ng,other=score_example()
    with pytest.raises(ValueError):operating_point(scores,labels,ng[:-1],other)
    ng[0]=True
    with pytest.raises(ValueError):operating_point(scores,labels,ng,other)
    ng[0]=False;other[-1]=True
    with pytest.raises(ValueError):operating_point(scores,labels,ng,other)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-.01,1.01])
def test_invalid_fp_budget_is_rejected(value):
    with pytest.raises(ValueError):operating_point(*score_example(),maximum_fp_rate=value)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),.899,-1,1.1])
def test_invalid_fixed_threshold_is_rejected(value):
    with pytest.raises(ValueError):operating_point(*score_example(),fixed_threshold=value)


def test_detector_completion_must_bind_exact_checkpoint_and_frozen_source(tmp_path):
    checkpoint=tmp_path/'detector/training/weights/best.pt';checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'local-test-weights')
    completion=tmp_path/'detector/trained_checkpoint.json'
    record=dict(checkpoint='training/weights/best.pt',sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                manifest_sha256=patches.SOURCE_SHA)
    completion.write_text(json.dumps(record))
    plan=patches.mining_plan(checkpoint)
    assert plan['detector_sha256']==record['sha256']
    record['sha256']='0'*64;completion.write_text(json.dumps(record))
    with pytest.raises(ValueError):patches.mining_plan(checkpoint)


def test_importing_preparation_and_trainer_never_imports_torch_or_ultralytics():
    code=('import sys; import experiments.integrated.prepare_patch_019; '
          'import experiments.integrated.train_patch_019; '
          'assert "torch" not in sys.modules; assert "ultralytics" not in sys.modules')
    subprocess.run([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],check=True)


def ablation_example():
    kinds=['hard_negative','green_positive','non_green_white_positive',
           'other_geometry_positive','other_geometry_positive','hard_negative']
    games=[4,4,9,6,9,9];splits=['train','train','val','train','val','val']
    records=[]
    for i,(kind,game,split) in enumerate(zip(kinds,games,splits)):
        records.append(dict(patch_index=i,source_id=f'source{i}',source_image=f'image{i}.jpg',
                            source_sha256=str(i)*64,patch_sha256=str(i)*64,
                            game=game,split=split,label=0 if kind=='hard_negative' else 1,
                            context_type=kind,bbox=[100.,100.,110.,110.]))
    arrays=dict(patches=np.arange(6*96*96*3,dtype=np.uint8).reshape(6,96,96,3),
                labels=np.asarray([r['label'] for r in records],np.uint8),
                games=np.asarray(games,np.uint8),splits=np.asarray([0,0,1,0,1,1],np.uint8),
                kinds=np.asarray([patches.KIND_IDS[k] for k in kinds],np.uint8))
    return arrays,records


def test_white_only_ablation_preserves_every_remaining_pixel_reference_and_negative():
    import copy
    arrays,records=ablation_example();snapshot=copy.deepcopy(records)
    result,retained,description=patches.white_only_subset(arrays,records)
    expected=[0,1,2,5]
    for name in ('patches','labels','games','splits','kinds'):
        assert np.array_equal(result[name],arrays[name][expected])
    assert result['parent_patch_indices'].tolist()==expected
    assert [r['parent_patch_index'] for r in retained]==expected
    assert [r['patch_index'] for r in retained]==list(range(4))
    assert [r['source_id'] for r in retained if r['label']==0]==['source0','source5']
    assert description['removed_by_split']=={'train':1,'val':1}
    for row,parent in zip(retained,expected):
        for name in ('source_id','source_image','source_sha256','patch_sha256','game','split','bbox'):
            assert row[name]==records[parent][name]
    assert records==snapshot


def test_white_only_ablation_rejects_misaligned_parent_labels():
    arrays,records=ablation_example();arrays['labels'][0]=1
    with pytest.raises(ValueError):patches.white_only_subset(arrays,records)


def test_white_only_ablation_rejects_misaligned_parent_split():
    arrays,records=ablation_example();arrays['splits'][0]=1
    with pytest.raises(ValueError):patches.white_only_subset(arrays,records)


def test_white_only_ablation_rejects_misaligned_context_kinds():
    arrays,records=ablation_example();arrays['kinds'][2]=0
    with pytest.raises(ValueError):patches.white_only_subset(arrays,records)


def test_white_only_ablation_cannot_remove_a_negative_as_other():
    arrays,records=ablation_example();records[3]['label']=0;arrays['labels'][3]=0
    with pytest.raises(ValueError):patches.white_only_subset(arrays,records)


def test_ablation_rank_compares_common_tp_and_does_not_reward_extra_other_positives():
    from experiments.integrated.train_patch_019 import ablation_rank
    main=dict(qualified=True,nongreen_true_positive=20,common_true_positive=45,raw_true_positive=79,threshold=.95)
    white=dict(qualified=True,nongreen_true_positive=20,common_true_positive=50,raw_true_positive=50,threshold=.96)
    assert ablation_rank(white)>ablation_rank(main)


def test_ablation_rank_requires_qualification_before_more_recalled_positives():
    from experiments.integrated.train_patch_019 import ablation_rank
    invalid=dict(qualified=False,nongreen_true_positive=100,common_true_positive=200,threshold=.9)
    valid=dict(qualified=True,nongreen_true_positive=20,common_true_positive=40,threshold=.99)
    assert ablation_rank(valid)>ablation_rank(invalid)


def test_adjacent_gt_pruning_protects_previous_or_following_annotation_without_shifting_gt():
    candidate=[100,100,110,110];current=[500,500,510,510]
    assert patches.safe_gt_distance(candidate,[current])
    previous=[130,100,140,110]
    following=[140,100,150,110]
    assert not patches.safe_gt_distance(candidate,[previous,current])
    assert not patches.safe_gt_distance(candidate,[current,following])


def test_adjacent_gt_pruning_does_not_turn_missing_annotations_into_negatives():
    assert not patches.safe_gt_distance([100,100,110,110],[])


def test_adjacent_unsupported_gt_keeps_the_same_three_diameter_safety_margin():
    assert not patches.safe_gt_distance([100,100,110,110],[[500,500,510,510],[200,100,300,200]])
