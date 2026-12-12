"""独立重算实际采样、选模与逐图指标，核验CPU新进程及模型包每个文件。"""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,math,subprocess,sys,zipfile
import numpy as np
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]

def recompute(predictions,names):
    matrix=np.zeros((len(names),len(names)),np.int64)
    for p in predictions:
        if p['true_label'] not in names or p['predicted_label'] not in names:raise ValueError('unknown class')
        matrix[names.index(p['true_label']),names.index(p['predicted_label'])]+=1
    per={}
    for i,name in enumerate(names):
        total=int(matrix[i].sum());correct=int(matrix[i,i])
        per[name]=dict(correct=correct,total=total,accuracy=correct/total if total else None,misclassified_as={names[j]:int(matrix[i,j]) for j in range(len(names)) if j!=i and matrix[i,j]})
    return dict(correct=int(matrix.trace()),total=len(predictions),accuracy=int(matrix.trace())/len(predictions) if predictions else None,per_class=per,confusion_matrix=matrix.tolist())

def main():
    import torch
    from train_worker import load,dump
    from pair_contract import sha
    from build_delivery import OUT
    final=load(RUN/'final_evaluation.json');assert final['status']=='completed' and final['epochs']==20
    names=load(RUN/'class_names.json');rows=load(RUN/'training.json');new=load(RUN/'new_training.json')
    assert len(rows)==7868 and len(new)==280 and Counter(x['label'] for x in new)=={'芦笋':70,'南瓜':70,'三文鱼':70,'培根':70}
    selection=load(RUN/'selected_inventory.json');assert {x['source_sha256'] for x in selection if x['selected']}=={x['raw_sha256'] for x in new}
    assert not ({x['source_sha256'] for x in selection if not x['selected']} & {x['raw_sha256'] for x in new})
    plan=np.load(RUN/'sampling_plan.npz')['supplement'];assert plan.shape==(20,5600)
    expected=Counter(rows[int(i)]['actual_input'] for i in plan.ravel());counts=Counter(load(RUN/'sample_counts.json'));assert expected==counts
    hist=load(RUN/'training/history.json');classhist=load(RUN/'validation_class_history.json');assert len(hist)==len(classhist)==20
    required={r['actual_input'] for r in rows if r['kind'] in ('new_original','food_masked')};assert len(required)==1172
    seen=set();first=None
    for epoch,(h,ch,ids) in enumerate(zip(hist,classhist,plan),1):
        assert h['epoch']==ch['epoch']==epoch and h['actual_reads']==5600
        assert all(math.isfinite(h[k]) for k in ['train_loss','validation_loss','validation_accuracy'])
        seen.update(rows[int(i)]['actual_input'] for i in ids);eligible=required<=seen
        if first is None and eligible:first=epoch
        assert h['checkpoint_eligible']==ch['checkpoint_eligible']==eligible
        assert h['new_photo_views_seen']==sum(r['actual_input'] in seen for r in new)
        for label in names:assert sum(rows[int(i)]['label']==label for i in ids)==400
        for label in ['薯条','鸡翅','香肠']:assert sum(rows[int(i)]['label']==label and rows[int(i)]['kind']=='food_masked' for i in ids)==120
        for label in ['芦笋','南瓜','三文鱼','培根']:assert sum(rows[int(i)]['label']==label and rows[int(i)]['kind']=='new_original' for i in ids)==200
        assert ch['correct']==sum(v['correct'] for v in ch['per_class'].values()) and sum(v['total'] for v in ch['per_class'].values())==193
    assert first==4 and sum(counts.values())==112000 and all(counts[r['actual_input']]>0 for r in new)
    best=max([h for h in classhist if h['checkpoint_eligible']],key=lambda h:(h['accuracy'],-h['loss']))
    assert final['selected']['epoch']==best['epoch']
    payload=torch.load(final['selected']['path'],map_location='cpu',weights_only=True);last=torch.load(RUN/'training/last.pt',map_location='cpu',weights_only=False)
    assert payload['epoch']==best['epoch'] and last['epoch']==20 and last['history']==hist and last['sample_counts']==dict(counts)
    assert payload['class_names']==names and payload['image_size']==224 and payload['variant']=='raw'
    assert all(torch.isfinite(v).all() for v in payload['model_state'].values() if v.is_floating_point())
    cohorts=dict(validation_original=load(RUN/'validation_original.json'),test_original=load(RUN/'test_original.json'),field_three=[dict(r,actual_input=r['source']) for r in load(RUN/'field_images_available.json')],new_training_fit=new)
    checks=0
    for key,result in final['results'].items():
        for cohort,value in result['cohorts'].items():
            preds=value['predictions'];assert len(preds)==len(cohorts[cohort])
            for row,p in zip(cohorts[cohort],preds):assert row['actual_input']==p['actual_input'] and row['label']==p['true_label']
            recalculated=recompute(preds,names)
            for metric in ['correct','total','accuracy','per_class','confusion_matrix']:assert recalculated[metric]==value[metric],(key,cohort,metric)
            expected_worst=sorted([(name,v) for name,v in value['per_class'].items() if v['total']],key=lambda x:(x[1]['accuracy'],names.index(x[0])))[:3]
            assert value['worst_three']==[dict(label=name,**v) for name,v in expected_worst];checks+=1
    # 所有受保护原始输入与父权重在训练、评分后仍保持原指纹。
    protected=load(RUN/'protected_files.json')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path,digest in zip(protected,pool.map(sha,protected)):assert digest==protected[path],path
    for path,digest in load(RUN/'training_contract.json')['files_sha256'].items():assert sha(path)==digest,path
    index=load(OUT/'交付索引.json');folder=Path(index['model']).parent;assert sha(index['model'])==index['sha256']==final['selected']['sha256']
    child=subprocess.run([sys.executable,str(RUN/'reload_cpu.py'),str(folder)],capture_output=True,text=True,encoding='utf-8',timeout=120)
    assert child.returncode==0,(child.stdout,child.stderr)
    cpu=load(RUN/'fresh_process_cpu.json');assert cpu['class_names']==names and cpu['image_size']==224
    for a,b in zip(cpu['predictions'],final['results']['supplemented']['cohorts']['field_three']['predictions']):
        assert a['label']==b['predicted_label']
        k=names.index(a['label']);assert abs(a['probabilities'][k]-b['confidence'])<1e-4
    manifest=load(folder/'文件指纹.json')
    for relative,digest in manifest.items():assert sha(folder/relative)==digest
    assert sha(index['zip'])==index['zip_sha256'],'ZIP整体指纹与交付索引不一致'
    with zipfile.ZipFile(index['zip']) as z:
        assert z.testzip() is None
        expected_files={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        assert set(z.namelist())==expected_files
        for name in expected_files:assert hashlib.sha256(z.read(name)).hexdigest()==sha(folder/name)
    csvrows=list(csv.DictReader((OUT/'每类验证测试与训练拟合.csv').open(encoding='utf-8-sig')));assert len(csvrows)==84
    for row in csvrows:
        key='parent' if row['模型']=='父版' else 'supplemented';v=final['results'][key]['cohorts'][row['集合']]['per_class'][row['食材']]
        assert int(row['正确数'])==v['correct'] and int(row['总数'])==v['total']
        if v['total']:assert float(row['准确率'])==v['accuracy']
        else:assert row['准确率']==''
    errors=sum(v['cohorts']['test_original']['total']-v['cohorts']['test_original']['correct'] for v in final['results'].values())
    assert (OUT/'全部测试误判.html').read_text(encoding='utf-8').count('<article>')==errors
    record=dict(status='verified',epochs=20,sample_reads=112000,new_images=280,new_images_all_actually_read=True,mask_views=892,selection_eligible_from_epoch=first,selected_epoch=best['epoch'],recomputed_cohorts=checks,protected_files_verified=len(protected),fresh_process_cpu_verified=True,class_names_verified=True,input_size=224,package_members_verified=len(expected_files),csv_rows_verified=84,error_cards_verified=errors,original_sources_and_parent_unchanged=True,test_or_field_used_for_selection=False)
    dump(OUT/'最终核验.json',record);dump(RUN/'final_verification.json',record)
    index['status']='verified';dump(OUT/'交付索引.json',index)
    print('FINAL_VERIFIED',record,flush=True)

if __name__=='__main__':main()
