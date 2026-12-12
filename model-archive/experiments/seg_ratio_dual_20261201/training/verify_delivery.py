"""最终核对实际读数、来源保护、逐图/逐类算术和六个独立预测包。"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math,os,subprocess,sys,zipfile
import numpy as np
import torch
from training_control import ARMS,load,dump,shared_stop
from pair_contract import sha,TARGETS
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
OUT=ROOT/'outputs/双224_三类分割占比训练_20261201'


def check_metrics(value,names,rows):
    predictions=value['predictions'];matrix=np.zeros((14,14),np.int64)
    assert len(predictions)==len(rows)==value['total']
    for p,row in zip(predictions,rows):
        assert p['true_label']==row['label'] and p['actual_input']==row['actual_input']
        assert p['source']==row.get('source',row['actual_input'])
        matrix[names.index(p['true_label']),names.index(p['predicted_label'])]+=1
        assert 0<=p['confidence']<=1 and 0<=p['true_label_probability']<=1
    assert matrix.tolist()==value['confusion_matrix'] and int(matrix.trace())==value['correct']
    assert value['accuracy']==value['correct']/value['total'] and math.isfinite(value['loss'])
    for i,label in enumerate(names):
        item=value['per_class'][label];total=int(matrix[i].sum())
        assert item['total']==total and item['correct']==int(matrix[i,i])
        assert item['accuracy']==(item['correct']/total if total else None)
        assert item['misclassified_as']=={names[j]:int(matrix[i,j]) for j in range(14) if j!=i and matrix[i,j]}
    valid=[(n,value['per_class'][n]) for n in names if value['per_class'][n]['total']]
    expected=[dict(label=n,**v) for n,v in sorted(valid,key=lambda x:(x[1]['accuracy'],names.index(x[0])))[:3]]
    assert value['worst_three']==expected
    targets=[value['per_class'][n]['accuracy'] for n in TARGETS if value['per_class'][n]['total']]
    assert value['target_three_macro_accuracy']==(sum(targets)/len(targets) if targets else None)


def main():
    final=load(RUN/'final_evaluation.json');index=load(OUT/'交付索引.json');names=load(RUN/'class_names.json')
    assert final['status']=='completed' and final['test_or_field_used_for_selection'] is False
    assert load(OUT/'完整评测结果.json')==final and len(index['models'])==6
    contract=load(RUN/'evaluation_contract.json')
    assert sha(RUN/'evaluation_contract.json')==final['evaluation_contract_sha256']
    assert sha(RUN/'evaluate_locked.py')==contract['evaluator_sha256']
    for file in ['input_contract.json','training_contract.json']:
        assert sha(RUN/file)==contract[file.replace('.json','_sha256')]
    for path,digest in load(RUN/'input_contract.json')['files_sha256'].items():assert sha(path)==digest,path
    for path,digest in load(RUN/'prepared_code_fingerprints.json').items():assert sha(path)==digest,path
    for path,digest in load(RUN/'training_contract.json')['code_sha256'].items():assert sha(path)==digest,path
    for path,digest in load(RUN/'source_fingerprints.json').items():assert sha(path)==digest,path
    cohorts=dict(validation_original=load(RUN/'validation_original.json'),test_original=load(RUN/'test_original.json'),
        field_three=[dict(label=f['label'],actual_input=f['source'],source=f['source']) for f in load(RUN/'field_images_available.json')])
    for result in final['results'].values():
        assert result['precision']==contract['precision']
        for name,rows in cohorts.items():check_metrics(result['cohorts'][name],names,rows)
    rows=load(RUN/'training.json');histories={a:load(RUN/a/'training/history.json') for a in ARMS}
    assert shared_stop(histories)==load(RUN/'shared_stop.json') and load(RUN/'shared_stop.json')['stop']
    assert {len(h) for h in histories.values()}=={final['epochs_per_arm']}
    assert len({v['sha256'] for v in final['locked_checkpoints'].values()})==6
    with np.load(RUN/'sampling_plan.npz',allow_pickle=False) as data:plans={r:data[f'S{r}'] for r in (30,50,70)}
    standalone={}
    for model in index['models']:
        arm=model['arm'];selected=final['locked_checkpoints'][arm];protocol=load(RUN/arm/'protocol.json');folder=Path(model['path']).parent
        assert sha(model['path'])==selected['sha256']==model['sha256']
        cp=torch.load(model['path'],map_location='cpu',weights_only=True)
        assert cp['class_names']==names and cp['image_size']==224 and cp['epoch']==selected['epoch']
        assert cp['parent_checkpoint_sha256']==selected['parent_sha256'] and cp['identity']['arm']==arm
        assert cp['segmentation_training']['mask_views_seen_before_selection']==892
        history=histories[arm];expected=max([v for v in history if v['checkpoint_eligible']],key=lambda v:(v['validation_accuracy'],-v['validation_loss']))
        assert expected['epoch']==cp['epoch']
        for h in history:
            assert h['actual_reads']==5600 and all(math.isfinite(h[k]) for k in ['train_loss','validation_loss','validation_accuracy'])
            assert set(h['masked_reads_per_target_class'])==set(TARGETS)
            assert all(n==protocol['ratio']*4 for n in h['masked_reads_per_target_class'].values())
        counts=Counter(load(RUN/arm/'sample_counts.json'))
        expected_counts=Counter(rows[int(i)]['actual_input'] for i in plans[protocol['ratio']][:len(history)].ravel())
        assert counts==expected_counts and sum(counts.values())==len(history)*5600
        for p,digest in load(folder/'文件指纹.json').items():assert sha(folder/p)==digest,p
        assert sha(model['zip'])==model['zip_sha256']
        with zipfile.ZipFile(model['zip']) as archive:
            assert archive.testzip() is None
            required={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
            assert set(archive.namelist())==required
            for name in archive.namelist():assert hashlib.sha256(archive.read(name)).hexdigest()==sha(folder/name)
        for source in (RUN/'source_snapshot').rglob('*.py'):
            assert sha(folder/'code'/source.relative_to(RUN/'source_snapshot'))==sha(source)
        # 新进程只使用包内入口和代码；以保存的现场第二图评分核对，不用于调参。
        env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8');env.pop('PYTHONPATH',None)
        completed=subprocess.run([sys.executable,'-X','utf8','predict.py',cohorts['field_three'][1]['actual_input'],
            '--checkpoint','model.pt','--device','cpu'],cwd=folder,env=env,capture_output=True,text=True,encoding='utf-8',check=True)
        observed=json.loads(completed.stdout);reference=final['results'][arm]['cohorts']['field_three']['predictions'][1]
        assert observed['label']==reference['predicted_label'] and observed['image_size']==224
        assert abs(observed['confidence']-reference['confidence'])<1e-4
        standalone[arm]=dict(label=observed['label'],confidence=observed['confidence'],fresh_cpu_process=True)
    with (OUT/'每类验证与测试.csv').open(encoding='utf-8-sig',newline='') as handle:csv_rows=list(csv.DictReader(handle))
    assert len(csv_rows)==8*2*14
    total_errors=sum(v['cohorts']['test_original']['total']-v['cohorts']['test_original']['correct'] for v in final['results'].values())
    assert (OUT/'全部测试误判.html').read_text(encoding='utf-8').count('<article>')==total_errors
    record=dict(status='passed',models=6,scoring_cohorts=24,input_size=224,epochs_per_arm=final['epochs_per_arm'],
        actual_ratios_verified=True,actual_read_counts_match_frozen_plans=True,
        protected_files_unchanged=len(load(RUN/'source_fingerprints.json')),model_package_hashes_verified=True,
        standalone_cpu=standalone,test_or_field_used_for_selection=False,board_conversion_tested=False,github_uploaded=False)
    dump(OUT/'最终核验.json',record);index.update(status='verified',final_verification=str(OUT/'最终核验.json'));dump(OUT/'交付索引.json',index)
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
