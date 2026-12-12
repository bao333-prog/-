"""将已浏览的280张定向补强候选冻结为新训练清单，保留旧实验全部文件。"""
from pathlib import Path
from collections import Counter
import json,shutil,sys,hashlib
import numpy as np

RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
OLD=ROOT/'runs/seg_ratio_dual_20261201';AUDIT=ROOT/'runs/shuju_s30_supplement_20261202'
SELECT=ROOT/'outputs/shuju筛选_定向补强_每类70张_20261202'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def selected_only(candidates,selection):
    """以来源指纹联结审核清单，拒绝未知/重复来源及未经解释的标签变化。"""
    pool={r['raw_sha256']:r for r in candidates};result=[];seen=set()
    for entry in selection:
        if not entry['selected']:continue
        digest=entry['source_sha256']
        if digest in seen or digest not in pool or pool[digest]['label']!=entry['label']:
            raise ValueError('selected source duplicate, unknown, or label mismatch')
        seen.add(digest);result.append(dict(pool[digest]))
    return result

def main():
    assert not (RUN/'training').exists(),'never rewrite an existing run'
    verification=load(SELECT/'筛选核验.json');assert verification['status']=='verified' and verification['selected']==280
    shutil.copytree(AUDIT/'source_snapshot',RUN/'source_snapshot',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for f in ['pair_contract.py','validation_monitor.py','supplement.py','test_supplement.py']:shutil.copy2(AUDIT/f,RUN/f)
    sys.path[:0]=[str(RUN),str(RUN/'source_snapshot')]
    from pair_contract import assert_isolated,manifest_session
    from supplement import build_plan
    from oven_food.manifest import ManifestRecord,write_manifest,validate_manifest
    selected=load(SELECT/'筛选记录.json');new=selected_only(load(AUDIT/'new_training.json'),selected)
    assert Counter(r['label'] for r in new)=={'芦笋':70,'南瓜':70,'三文鱼':70,'培根':70}
    lookup={r['source_sha256']:r for r in selected if r['selected']}
    (RUN/'prepared_new').mkdir(exist_ok=True)
    protected=load(OLD/'source_fingerprints.json')
    for row in new:
        entry=lookup[row['raw_sha256']];source=Path(entry['selected_copy']);assert sha(source)==row['raw_sha256']
        assert source.read_bytes()==Path(row['source']).read_bytes()
        row['original_extraction_source']=row['source'];row['source']=str(source);row['metadata']=str(source.with_suffix('.json'))
        assert sha(row['metadata'])==row['metadata_sha256']
        destination=RUN/'prepared_new'/(row['raw_sha256']+'.png');shutil.copy2(row['actual_input'],destination)
        assert sha(destination)==row['input_sha256'];row['actual_input']=str(destination)
        row.update(era='shuju70_directional_20261202',review_status='verified',selected_record_sha256=sha(SELECT/'筛选记录.json'))
        for p,d in [(source,row['raw_sha256']),(source.with_suffix('.json'),row['metadata_sha256']),(destination,row['input_sha256']), (Path(row['original_extraction_source']),row['raw_sha256'])]:protected[str(p)]=d
    old=load(OLD/'training.json');val=load(OLD/'validation_original.json');test=load(OLD/'test_original.json');field=load(OLD/'field_images_available.json')
    ev=val+test+[dict(r,split='field',actual_input=r['source'],raw_sha256=r['sha256'],family_id=r['sha256']) for r in field]
    rows=old+new;assert len(rows)==7868;assert_isolated(rows,ev)
    # 全部新会话只留训练；照片与派生图沿用同一family_id，不切入验证/测试。
    assert len({r['source_session'] for r in new})==1
    for f,v in [('new_training.json',new),('training.json',rows),('validation_original.json',val),('test_original.json',test),('field_images_available.json',field),('class_names.json',load(OLD/'class_names.json')),('selected_inventory.json',selected)]:dump(RUN/f,v)
    with np.load(OLD/'sampling_plan.npz') as z:base=z['S30'][:20]
    plan=build_plan(base,old,new);np.savez_compressed(RUN/'sampling_plan.npz',supplement=plan)
    unaffected=[i for i,r in enumerate(old) if r['label'] not in {'芦笋','南瓜','三文鱼','培根'}]
    for epoch,(before,after) in enumerate(zip(base,plan),1):
        for label in load(RUN/'class_names.json'):assert sum(rows[int(i)]['label']==label for i in after)==400
        for label in ['芦笋','南瓜','三文鱼','培根']:assert sum(rows[int(i)]['label']==label and rows[int(i)]['kind']=='new_original' for i in after)==200
        for label in ['薯条','鸡翅','香肠']:assert sum(rows[int(i)]['label']==label and rows[int(i)]['kind']=='food_masked' for i in after)==120
        keep=np.array([old[int(i)]['label'] not in {'芦笋','南瓜','三文鱼','培根'} for i in before]);assert np.array_equal(before[keep],after[keep])
    required={r['actual_input'] for r in rows if r['kind'] in ('new_original','food_masked')};seen=set();first=None
    for epoch,indices in enumerate(plan,1):
        seen.update(rows[int(i)]['actual_input'] for i in indices)
        if first is None and required<=seen:first=epoch
    assert len(required)==1172 and first is not None
    records=[ManifestRecord(image_path=r['actual_input'],food_label=r['label'],environment=r['environment'],session_id=manifest_session(r),camera_position='fixed',lighting_condition='oven-light',steam_level='none',occlusion_level='none',split=r['split']) for r in rows+val]
    validate_manifest(records,check_files=True);write_manifest(RUN/'train_validation.csv',records)
    cfg=load(AUDIT/'config.json');cfg.update(experiment_name='half_asparagus_S30_shuju70',manifest=str(RUN/'train_validation.csv'),output_dir=str(RUN/'training'))
    parent=Path(cfg['checkpoint']);assert sha(parent)=='624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133'
    dump(RUN/'config.json',cfg)
    protocol=dict(parent='half_asparagus_S30',parent_sha256=sha(parent),ratio=30,sampling_key='supplement',new_counts=dict(Counter(r['label'] for r in new)),new_images=280,old_rows=len(old),training_rows=len(rows),epochs=20,reads_per_epoch=5600,new_reads_per_class=200,old_reads_per_affected_class=200,required_views=1172,planned_eligible_epoch=first,selection='all892_masks_and280_newphotos_seen_then_original_validation_accuracy_then_loss',test_or_field_used_for_selection=False,optimizer_new_at_epoch0=True)
    dump(RUN/'protocol.json',protocol)
    worker=(AUDIT/'train_worker.py').read_text(encoding='utf-8')
    worker=worker.replace('half_asparagus_S30_shuju','half_asparagus_S30_shuju70').replace('8171','7868').replace('583','280')
    # 暂停标志属于旧run，不删除；当前明确授权在新run进行训练。
    (RUN/'train_worker.py').write_text(worker,encoding='utf-8')
    protected[str(parent)]=sha(parent)
    original=load(AUDIT/'initial_audit.json');protected[original['archive']]=original['archive_sha256']
    for f in ['筛选记录.json','筛选核验.json','保留清单.csv','筛选训练集_定向补强_四类280张.zip']:protected[str(SELECT/f)]=sha(SELECT/f)
    for r in field:protected[r['source']]=r['sha256']
    dump(RUN/'protected_files.json',protected)
    dump(RUN/'authorization.json',dict(authorized=True,user_request='进行训练',selection=str(SELECT),new_images=280,epochs=20,input_size=224,parent_sha256=sha(parent)))
    print(json.dumps(protocol,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
