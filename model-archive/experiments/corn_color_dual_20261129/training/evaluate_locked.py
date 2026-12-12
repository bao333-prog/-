"""两版选模完成后统一评分；原始评测、颜色压力集、现场图分别报告。"""
from pathlib import Path
from collections import Counter
import argparse,json,math,sys,copy
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from oven_food.model import build_model
from oven_food.augment import prepare_image
from prepare_experiment import load,dump,sha

CACHE={}


def tensor(path):
    if path not in CACHE:
        with Image.open(path) as im:prepared=prepare_image(im,image_size=224,resize_mode='letterbox')
        pixels=(np.asarray(prepared,dtype=np.float32)/255.-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        CACHE[path]=torch.from_numpy(pixels.transpose(2,0,1).copy())
    return CACHE[path]


def create(cp,device):
    m=build_model(cp['model_name'],num_classes=len(cp['class_names']),pretrained=False)
    m.load_state_dict(cp['model_state'],strict=True)
    return m.to(device).eval()


def lock_evaluation_inputs():
    """评分前锁定实际读取的清单和代码；断点续评也不得换清单或改代码。"""
    base=ROOT/'runs/asparagus_half_20261126_172248'
    for current,original in [('validation_original.json','validation_base.json'),
                             ('test_original.json','test_base.json'),
                             ('class_names.json','official_class_names.json')]:
        assert load(RUN/current)==load(base/original),current
    field_dir=Path('local-data/field')
    expected_fields=[('吐司',field_dir/'25848551e449066218cd01e80d26d724.png'),
                     ('玉米',field_dir/'1cd6ba4aa78223c49413ccff0557bc3f.png'),
                     ('玉米',Path('local-data/field/屏幕截图 2026-11-28 234500.png'))]
    fields=load(RUN/'field_images.json');assert len(fields)==3
    for row,(label,path) in zip(fields,expected_fields):
        assert row['label']==label and Path(row['source']).resolve()==path.resolve()
        assert row['sha256']==sha(path)
        assert row['usage']=='field_development_diagnostic_only'
    files=[RUN/name for name in ['validation_original.json','test_original.json','class_names.json',
           'field_images.json','stress_sources.json','stress_visual_review.json','heldout_selected.json',
           'frozen_files.json','stress_frozen_files.json','preflight.json','locked_checkpoints.json',
           'evaluate_locked.py','prepare_experiment.py']]
    files += [base/name for name in ['validation_base.json','test_base.json','official_class_names.json']]
    identity={str(path):sha(path) for path in files}
    contract=RUN/'evaluation_contract.json'
    if contract.exists():assert load(contract)['files_sha256']==identity,'评测输入或代码已改变，拒绝评分'
    else:dump(contract,dict(files_sha256=identity,selection_locked=True,first_scoring_not_started=True,
                           canonical_parent_lists_verified=True,field_order_labels_and_sha_verified=True))
    return sha(contract)


def evaluate(m,rows,names,device='cuda:0'):
    matrix=np.zeros((len(names),len(names)),dtype=np.int64);predictions=[];loss_sum=0.
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            batch=rows[start:start+32]
            images=torch.stack([tensor(r['actual_input']) for r in batch]).to(device)
            labels=torch.tensor([names.index(r['label']) for r in batch],device=device)
            logits=m(images);assert torch.isfinite(logits).all()
            loss_sum+=float(torch.nn.functional.cross_entropy(logits,labels,reduction='sum'))
            probabilities=logits.softmax(1).cpu();indices=logits.argmax(1).cpu().tolist()
            for row,ix,p in zip(batch,indices,probabilities):
                actual=names.index(row['label']);matrix[actual,ix]+=1
                score,idx=p.topk(3)
                predictions.append(dict(source=row.get('source',row['actual_input']),actual_input=row['actual_input'],
                    family_id=row.get('family_id'),variant=row.get('variant','original'),true_label=row['label'],
                    predicted_label=names[ix],confidence=float(p[ix]),true_label_probability=float(p[actual]),
                    top3=[dict(label=names[int(i)],probability=float(s)) for i,s in zip(idx,score)]))
    per={}
    for i,name in enumerate(names):
        total=int(matrix[i].sum());correct=int(matrix[i,i])
        per[name]=dict(correct=correct,total=total,accuracy=correct/total if total else None,
            misclassified_as={names[j]:int(matrix[i,j]) for j in range(len(names)) if j!=i and matrix[i,j]})
    rated=[(name,v) for name,v in per.items() if v['total']]
    worst=sorted(rated,key=lambda x:(x[1]['accuracy'],names.index(x[0])))[:3]
    result=dict(correct=int(np.trace(matrix)),total=len(rows),accuracy=float(np.trace(matrix))/len(rows),loss=loss_sum/len(rows),
        class_names=names,per_class=per,worst_three=[dict(label=k,**v) for k,v in worst],confusion_matrix=matrix.tolist(),predictions=predictions)
    if rows and all(r.get('variant') in ('浅黄','偏白') for r in rows):
        result['variant_counts']={v:dict(correct=sum(p['predicted_label']==p['true_label'] for p in predictions if p['variant']==v),total=sum(p['variant']==v for p in predictions)) for v in ['浅黄','偏白']}
        families={r['family_id'] for r in rows}
        result['paired_source_count']=len(families)
        result['all_variants_correct_sources']=sum(all(p['predicted_label']==p['true_label'] for p in predictions if p['family_id']==f) for f in families)
        result['variants_are_correlated_not_independent_images']=True
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);assert torch.cuda.is_available()
    names=load(RUN/'class_names.json');preflight=load(RUN/'preflight.json')
    selected={};specs={};checkpoints={}
    for arm in ['half_asparagus','A224']:
        execution=load(RUN/arm/'execution.json');assert execution['status']=='completed'
        cp_path=Path(execution['checkpoint']);assert sha(cp_path)==execution['checkpoint_sha256']
        cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        history=load(RUN/arm/'validation_class_history.json');eligible=[r for r in history if r['checkpoint_eligible']]
        expected=max(eligible,key=lambda r:(r['accuracy'],-r['loss']))
        assert cp['epoch']==expected['epoch'] and cp['parent_checkpoint_sha256']==preflight['parent_sha256'][arm]
        assert cp['color_training']['color_views_seen_before_selection']==48
        assert cp['class_names']==names and cp['image_size']==224
        assert cp['selection_stats']['per_class']==expected['per_class']
        assert all(torch.isfinite(t).all() for t in cp['model_state'].values() if t.is_floating_point())
        selected[arm]=dict(path=str(cp_path),sha256=sha(cp_path),epoch=cp['epoch'],validation_correct=expected['correct'],validation_total=expected['total'],validation_loss=expected['loss'],
            parent_sha256=cp['parent_checkpoint_sha256'],color_views_seen_before_selection=48,selection='all48_color_views_seen_then_original_validation_accuracy_then_loss')
        specs['parent_'+arm]=Path(load(RUN/arm/'config.json')['checkpoint']);specs['new_'+arm]=cp_path
    selected_path=RUN/'locked_checkpoints.json'
    if selected_path.exists():assert load(selected_path)==selected
    else:dump(selected_path,selected)
    contract_sha256=lock_evaluation_inputs()
    for path,digest in load(RUN/'frozen_files.json').items():assert sha(path)==digest,path
    for path,digest in load(RUN/'stress_frozen_files.json').items():assert sha(path)==digest,path
    for key,path in specs.items():
        cp=torch.load(path,map_location='cpu',weights_only=True)
        assert cp['class_names']==names and cp['image_size']==224 and cp['preprocessing']['resize_mode']=='letterbox'
        checkpoints[key]=cp
    fields=[dict(label=r['label'],source=r['source'],actual_input=r['source'],variant='field') for r in load(RUN/'field_images.json')]
    # 在模型已经锁定后核对独立CPU重载和GPU单图输出；不会据现场结果重新选择模型。
    reloads={}
    for key,cp in checkpoints.items():
        if not key.startswith('new_'):continue
        cpu=create(cp,'cpu');gpu=create(cp,'cuda:0');x=tensor(fields[0]['actual_input'])[None]
        with torch.inference_mode():a=cpu(x);b=gpu(x.cuda()).cpu()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        error=float((a-b).abs().max());assert error<.03
        reloads[key]=dict(strict_load=True,class_map_verified=True,image_size=224,cpu_gpu_max_logit_difference=error,cpu_gpu_label_agrees=int(a.argmax(1))==int(b.argmax(1)))
        del cpu,gpu;torch.cuda.empty_cache()
    dump(RUN/'cpu_reload_checks.json',reloads)
    cohorts={'validation_original':load(RUN/'validation_original.json'),'test_original':load(RUN/'test_original.json')}
    stress=load(RUN/'stress_sources.json')
    for split in ['val','test']:
        cohorts['validation_color' if split=='val' else 'test_color']=[dict(label='玉米',source=r['source'],actual_input=v['path'],family_id=r['family_id'],variant=v['name']) for r in stress if r['split']==split for v in r['variants']]
    cohorts['field_three']=fields
    marker=RUN/'EVALUATION_STARTED.json'
    identity={key:sha(path) for key,path in specs.items()}
    if marker.exists():
        if not args.resume:raise RuntimeError('本轮已开始最终评分；只允许--resume复用保存结果')
        assert load(marker)['checkpoint_sha256']==identity
        assert load(marker)['evaluation_contract_sha256']==contract_sha256
    else:dump(marker,dict(checkpoint_sha256=identity,evaluation_contract_sha256=contract_sha256,
                         selection_locked=True,test_used_for_selection=False))
    results={}
    result_dir=RUN/'evaluation';result_dir.mkdir(exist_ok=True)
    for key,cp in checkpoints.items():
        path=result_dir/(key+'.json');completed=load(path) if path.exists() else dict(checkpoint_sha256=identity[key],cohorts={})
        assert completed['checkpoint_sha256']==identity[key]
        m=create(cp,'cuda:0')
        for cohort,rows in cohorts.items():
            if cohort not in completed['cohorts']:
                completed['cohorts'][cohort]=evaluate(m,rows,names)
                if key.startswith('new_') and cohort=='validation_original':
                    expected=selected[key[4:]];actual=completed['cohorts'][cohort]
                    assert actual['correct']==expected['validation_correct'] and actual['total']==193
                    assert math.isclose(actual['loss'],expected['validation_loss'],rel_tol=5e-4,abs_tol=1e-4)
                dump(path,completed)
            value=completed['cohorts'][cohort]
            print(key,cohort,value['correct'],'/',value['total'],flush=True)
        results[key]=completed;del m;torch.cuda.empty_cache()
    dump(RUN/'final_evaluation.json',dict(status='completed',image_size=224,locked_checkpoints=selected,results=results,
        original_validation_count=193,original_test_count=167,color_stress_validation_sources=6,color_stress_test_sources=6,color_variants_per_source=2,
        field_images=3,field_or_stress_used_for_selection=False,test_is_new_blind_set=False,physical_individual_independence_proven=False))


if __name__=='__main__':main()
