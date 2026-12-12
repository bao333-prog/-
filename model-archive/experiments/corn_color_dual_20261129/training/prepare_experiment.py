"""冻结两版父模型并准备训练清单；评测压力集始终单列。"""
from pathlib import Path
import json,shutil,hashlib,sys
from collections import Counter,defaultdict

ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
BASE=ROOT/'runs/asparagus_half_20261126_172248';GEO=ROOT/'runs/geometry_upgrade_20261128_092947'
PREVIEW=ROOT/'outputs/玉米色调增强预览_20261128'
sys.path.insert(0,str(RUN))
from color_data_contract import add_color_views,assert_no_eval_sources


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    snapshot=RUN/'source_snapshot'
    if not snapshot.exists():shutil.copytree(GEO/'source_snapshot',snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['family_sampler.py','validation_monitor.py','continuation.py']:
        if name!='family_sampler.py' or not (RUN/name).exists():shutil.copyfile(BASE/name,RUN/name)
    sys.path.insert(0,str(snapshot))
    from oven_food.manifest import ManifestRecord,write_manifest,validate_manifest
    from family_sampler import FamilyCoverageSampler
    preview=load(PREVIEW/'预览清单.json');assert len(preview)==24 and all(r['assistant_visual_review']=='coarse_pass_color_and_contour' for r in preview)
    val=load(BASE/'validation_base.json');test=load(BASE/'test_base.json')
    originals=load(BASE/'training_base.json');original_by_family={r['family_id']:r for r in originals}
    names=load(BASE/'official_class_names.json');dump(RUN/'class_names.json',names)
    dump(RUN/'validation_original.json',val);dump(RUN/'test_original.json',test)
    field_dir=Path('local-data/field')
    fields=[dict(label='吐司',source=str(field_dir/'25848551e449066218cd01e80d26d724.png')),
            dict(label='玉米',source=str(field_dir/'1cd6ba4aa78223c49413ccff0557bc3f.png')),
            dict(label='玉米',source='local-data/field/屏幕截图 2026-11-28 234500.png')]
    for f in fields:f.update(sha256=sha(f['source']),usage='field_development_diagnostic_only')
    dump(RUN/'field_images.json',fields)
    frozen={};variant_rows=[]
    for r in preview:
        parent=original_by_family[r['family_id']]
        assert parent['label']=='玉米' and parent['split']=='train'
        assert sha(r['source'])==r['source_sha256']
        for v in r['variants']:
            assert sha(v['input224'])==v['input224_sha256']
            new={**parent,'kind':'corn_color','actual_input':v['input224'],'input_sha256':v['input224_sha256'],
                 'color_variant':v['name'],'chroma_scale':v['chroma_scale'],'color_parent_id':r['id'],
                 'color_full_output':v['output'],'color_full_output_sha256':v['sha256'],
                 'color_mask':r['mask'],'color_mask_sha256':r['mask_sha256'],
                 'user_authorization':'2026-11-29 request to use this batch for training','split':'train'}
            variant_rows.append(new)
    assert len(variant_rows)==48
    assert_no_eval_sources(variant_rows,val+test)
    for arm,parent,rows_file,profile,expected in [
        ('half_asparagus',BASE/'training/best.pt',BASE/'training_integrated.json','oven_geometry','e2e6c3199fba10dc3ab52df6159f7043b9f05b529aa1009dc5ba1856d7102460'),
        ('A224',GEO/'A224/training/best_raw.pt',GEO/'A224/training.json','oven_preserve','f3084bc947d30ed8c68e7cfaa443c7ec0a77c94db265322d2ff35f0115fd8ed3')]:
        assert sha(parent)==expected
        folder=RUN/arm;folder.mkdir(exist_ok=True)
        old=load(rows_file);weights=load(BASE/'sampling_weights.json')
        rows,new_weights=add_color_views(old,weights,variant_rows,share=.3)
        assert_no_eval_sources(rows,val+test)
        dump(folder/'training.json',rows);dump(folder/'weights.json',new_weights)
        cfg=load(BASE/'train_config.json');cfg.update(experiment_name='corn_color_'+arm,manifest=str(folder/'train_validation.csv'),
          output_dir=str(folder/'training'),checkpoint=str(parent),image_size=224,augmentation=profile,epochs=20,learning_rate=.00005)
        dump(folder/'config.json',cfg)
        def record(r):
            return ManifestRecord(image_path=r['actual_input'],food_label=r['label'],environment=r['environment'],
                session_id=r.get('source_group',r.get('source_session','unknown')),camera_position='fixed_oven_camera',
                lighting_condition='fixed',steam_level='none',occlusion_level='none',split=r['split'])
        records=[record(r) for r in rows+val];validate_manifest(records,check_files=True);write_manifest(folder/'train_validation.csv',records)
        # 预演60轮来源抽样，保证新增视图不是只存在于清单中。
        sampler=FamilyCoverageSampler(rows,new_weights,seed=42,coverage_interval=4);counts=Counter()
        counts20=None
        for epoch in range(1,61):
            counts.update(rows[i]['actual_input'] for i in sampler)
            if epoch==20:counts20=dict(counts)
            if epoch==5:
                assert all(counts.get(r['actual_input'],0)>0 for r in variant_rows)
        assert all(counts20.get(r['actual_input'],0)>0 for r in variant_rows)
        dump(folder/'expected_counts_20.json',counts20)
        dump(folder/'prepare_audit.json',dict(parent_sha256=expected,image_size=224,base_views=len(old),color_views=48,
            train_views=len(rows),source_families=len({r['family_id'] for r in rows}),validation_original=len(val),test_original=len(test),
            all_new_color_views_read_by_epoch20=True,new_color_min_expected_actual_reads=min(counts20[r['actual_input']] for r in variant_rows),
            profile=profile,optimizer_new=True,teacher_used=False,ema_used=False,bn_recalibration=False,
            selection_rule='all48_color_views_seen_then_original_validation_accuracy_then_loss',
            all48_new_color_views_covered_by_epoch5=True,test_or_stress_used_for_selection=False,
            parent_used_only_for_initial_model_parameters=True,color_family_share=.3,all_family_masses_preserved=True))
        for p in [parent,rows_file,folder/'training.json',folder/'weights.json',folder/'config.json',folder/'train_validation.csv']:
            frozen[str(p)]=sha(p)
        for r in rows+val:
            p=r['actual_input']
            if p not in frozen:frozen[p]=sha(p)
    for r in originals+val+test:
        p=r['source']
        if p not in frozen:frozen[p]=sha(p)
    for f in fields:frozen[f['source']]=f['sha256']
    for p in [BASE/'training_base.json',BASE/'validation_base.json',BASE/'test_base.json',PREVIEW/'预览清单.json']:
        frozen[str(p)]=sha(p)
    for p in snapshot.rglob('*.py'):frozen[str(p)]=sha(p)
    dump(RUN/'frozen_files.json',frozen)
    dump(RUN/'preparation.json',dict(status='prepared',arms=['half_asparagus','A224'],training_views_per_arm=7744,
       new_train_color_views=48,original_validation=193,original_test=167,field_images=3,frozen_files=len(frozen),
       original_images_modified=False,training_started=False))
    print(json.dumps(load(RUN/'preparation.json'),ensure_ascii=False))


if __name__=='__main__':main()
