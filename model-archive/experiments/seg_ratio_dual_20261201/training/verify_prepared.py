"""只核验素材、六组配置和预定读取计划，不运行训练或分类评分。"""
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import json,sys
import numpy as np
from PIL import Image,ImageOps
from pair_contract import TARGETS,sha,assert_isolated,assert_training_views,assert_csv_alignment
from ratio_sampler import validate_sampling_plan

RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
OUT=ROOT/'outputs/三类分割占比预览_双224_20261201'


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    preparation=load(RUN/'preparation.json')
    assert preparation['training_started'] is False and preparation['user_preview_approved'] is False
    sys.path.insert(0,str(RUN/'source_snapshot'))
    from oven_food.augment import prepare_image
    from oven_food.config import load_experiment_config
    from oven_food.manifest import read_manifest
    pairs=load(RUN/'pair_manifest.json');rows=load(RUN/'training.json')
    base=ROOT/'runs/asparagus_half_20261126_172248'
    assert_training_views(rows,pairs,load(base/'training_integrated.json'))
    assert_csv_alignment([asdict(r) for r in read_manifest(RUN/'train_validation.csv')],rows,load(RUN/'validation_original.json'))
    assert load(RUN/'validation_original.json')==load(base/'validation_base.json')
    assert load(RUN/'test_original.json')==load(base/'test_base.json')
    assert load(RUN/'class_names.json')==load(base/'official_class_names.json')
    assert Counter(p['label'] for p in pairs)==dict(薯条=474,鸡翅=235,香肠=183)
    assert len(rows)==7588 and len({r['family_id'] for r in rows})==5590
    for row in rows:
        if row['label'] in TARGETS:assert row['kind'] in ('original','food_masked')
    heldout=load(RUN/'validation_original.json')+load(RUN/'test_original.json')
    fields=load(RUN/'field_images.json')
    assert fields==load(ROOT/'runs/corn_color_dual_20261129/field_images.json')
    available=load(RUN/'field_images_available.json')
    for item in available:
        parent=next(f for f in fields if f['source']==item['historical_source'])
        assert item['label']==parent['label'] and sha(item['source'])==item['sha256']==parent['sha256']
    heldout += [dict(source=f['source'],raw_sha256=f['sha256'],split='field') for f in fields]
    assert_isolated(rows,heldout)
    for pair in pairs:
        for key in ['original_copy','original224','mask_copy','masked_full','masked224']:
            assert sha(pair[key])==pair[key+'_sha256'],pair[key]
        assert sha(pair['source'])==pair['source_sha256']==pair['original_copy_sha256']
        assert sha(pair['source_mask'])==pair['source_mask_sha256']==pair['mask_copy_sha256']
        with Image.open(pair['original_copy']) as im:original=ImageOps.exif_transpose(im).convert('RGB')
        with Image.open(pair['mask_copy']) as im:mask=np.asarray(im.convert('L'))
        with Image.open(pair['masked_full']) as im:masked=im.convert('RGB')
        assert original.size==masked.size and mask.shape==(original.height,original.width)
        assert set(np.unique(mask).tolist()).issubset({0,255})
        assert np.array_equal(np.asarray(original)[mask>0],np.asarray(masked)[mask>0])
        assert (np.asarray(masked)[mask==0]==255).all()
        for image,key in [(original,'original224'),(masked,'masked224')]:
            with Image.open(pair[key]) as im:observed=im.convert('RGB')
            assert observed.size==(224,224)
            expected=prepare_image(image,image_size=224,resize_mode='letterbox')
            assert np.array_equal(np.asarray(observed),np.asarray(expected))
    frozen=load(RUN/'source_fingerprints.json')
    for path,digest in frozen.items():assert sha(path)==digest,path
    for path,digest in load(RUN/'prepared_code_fingerprints.json').items():assert sha(path)==digest,path
    sampler=load(RUN/'sampling_plan.json');assert sha(RUN/'sampling_plan.npz')==sampler['indices_sha256']
    with np.load(RUN/'sampling_plan.npz',allow_pickle=False) as data:plan={r:data[f'S{r}'] for r in (30,50,70)}
    actual=validate_sampling_plan(plan,rows,pairs)
    assert all(actual[k]==sampler[k] for k in actual if k!='all_masks_seen_by_epoch')
    assert {str(k):v for k,v in actual['all_masks_seen_by_epoch'].items()}==sampler['all_masks_seen_by_epoch']
    assert max(actual['all_masks_seen_by_epoch'].values())<=4
    parents=load(RUN/'parent_metadata.json')
    assert parents['A224']['sha256']!=parents['half_asparagus']['sha256']
    for arm,paths in preparation['arms'].items():
        cfg=load_experiment_config(paths['config']);protocol=load(paths['protocol'])
        parent=parents[protocol['parent']]
        assert sha(cfg.checkpoint)==parent['sha256']==protocol['parent_sha256']
        assert cfg.image_size==224 and cfg.augmentation=='oven_geometry'
        assert cfg.learning_rate==.00005 and cfg.backbone_lr_scale==.2 and cfg.batch_size==32
        assert cfg.freeze_backbone is False and cfg.new_classes==() and cfg.distillation_weight==0
        assert cfg.target_fraction is None and cfg.device=='cuda:0'
        assert protocol['training_started'] is False and protocol['allowed_to_train'] is False
        assert not Path(cfg.output_dir).exists(),'unexpected formal training artifacts'
        assert protocol['target_masked_reads_epoch']==protocol['ratio']*4
    preview=load(OUT/'24组预览清单.json')
    assert Counter(p['label'] for p in preview)==dict(薯条=8,鸡翅=8,香肠=8)
    assert len({p['family_id'] for p in preview})==24
    assert all(p in pairs for p in preview)
    # 浏览入口所有本地图片/链接都必须能找到，不要求用户另装依赖。
    import re,urllib.parse
    link_count=0
    for page in ['index.html','全部892组.html']:
        text=(OUT/page).read_text(encoding='utf-8')
        for link in re.findall(r'(?:href|src)="([^"]+)"',text):
            assert (OUT/urllib.parse.unquote(link)).is_file(),link
            link_count+=1
    # 绑定实际会读取的清单及其原始标注源；防止同源整图冒充分割图或CSV偷换输入。
    files=[RUN/name for name in ['training.json','sampling_weights.json','pair_manifest.json','train_validation.csv',
        'class_names.json','validation_original.json','test_original.json','field_images.json','field_images_available.json',
        'missing_optional_field_images.json','field_resolution.json','parent_metadata.json','sampling_plan.json','sampling_plan.npz',
        'source_fingerprints.json','prepared_code_fingerprints.json','preparation.json']]
    files += [ROOT/'runs/integrated_food_20261126_115154/effective_annotation_sources.json',base/'official_class_names.json']
    files += list(OUT.glob('*.html'))+list(OUT.glob('*预览*.jpg'))+[OUT/'24组预览清单.json']
    for paths in preparation['arms'].values():files += [Path(paths['config']),Path(paths['protocol'])]
    identity={str(p):sha(p) for p in files}
    contract=RUN/'input_contract.json'
    if contract.exists():assert load(contract)['files_sha256']==identity,'prepared input manifest changed'
    else:dump(contract,dict(files_sha256=identity,training_view_and_csv_alignment_verified=True,
        immutable_preparation_snapshot=True,approval_must_be_a_separate_record=True))
    result=dict(status='passed',masked_sources=892,preview_source_pairs=24,
        training_views=7588,source_families=5590,protected_files_unchanged=len(frozen),
        original_and_mask_pixels_verified=892,all_masks_seen_by_epoch=sampler['all_masks_seen_by_epoch'],
        planned_epochs=60,planned_reads_per_arm=60*5600,planned_arms=6,
        actual_ratios_verified_from_indices=True,source_order_identical_across_six=True,
        other_eleven_classes_identical_across_six=True,preview_links_checked=link_count,
        strict_parent_cpu_load=True,training_started=False,new_model_created=False,
        pending_user_preview=True,gpu_training_worker_preflight_still_required=True,
        input_contract_sha256=sha(contract),training_view_and_csv_alignment_verified=True,
        missing_optional_field_images=len(load(RUN/'missing_optional_field_images.json')))
    dump(RUN/'verification.json',result);dump(OUT/'素材与配置核验.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
