"""全部六组完成并锁定后统一评分；原验证、原测试、现场图分开，不重新选模。"""
from pathlib import Path
import argparse,hashlib,math,sys
import numpy as np
from PIL import Image
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from training_control import ARMS,load,dump
from pair_contract import sha,TARGETS
from train_worker import set_runtime
from oven_food.model import build_model
from oven_food.augment import prepare_image

CACHE={}


def tensor(path):
    if path not in CACHE:
        with Image.open(path) as im:prepared=prepare_image(im,image_size=224,resize_mode='letterbox')
        pixels=(np.asarray(prepared,dtype=np.float32)/255.-np.asarray([.485,.456,.406],np.float32))/np.asarray([.229,.224,.225],np.float32)
        CACHE[path]=torch.from_numpy(pixels.transpose(2,0,1).copy())
    return CACHE[path]


def create(payload,device):
    model=build_model(payload['model_name'],num_classes=14,pretrained=False)
    model.load_state_dict(payload['model_state'],strict=True)
    return model.to(device).eval()


def evaluate(model,rows,names):
    matrix=np.zeros((14,14),np.int64);predictions=[];loss_sum=0.
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            batch=rows[start:start+32]
            x=torch.stack([tensor(r['actual_input']) for r in batch]).cuda()
            y=torch.tensor([names.index(r['label']) for r in batch],device='cuda')
            logits=model(x);assert torch.isfinite(logits).all()
            loss_sum+=float(torch.nn.functional.cross_entropy(logits,y,reduction='sum'))
            probabilities=logits.softmax(1).cpu();indices=logits.argmax(1).cpu().tolist()
            for row,index,p in zip(batch,indices,probabilities):
                actual=names.index(row['label']);matrix[actual,index]+=1
                score,ids=p.topk(3)
                predictions.append(dict(source=row.get('source',row['actual_input']),actual_input=row['actual_input'],
                    family_id=row.get('family_id'),true_label=row['label'],predicted_label=names[index],confidence=float(p[index]),
                    true_label_probability=float(p[actual]),top3=[dict(label=names[int(i)],probability=float(s)) for i,s in zip(ids,score)]))
    per={}
    for i,name in enumerate(names):
        total=int(matrix[i].sum());correct=int(matrix[i,i])
        per[name]=dict(correct=correct,total=total,accuracy=correct/total if total else None,
            misclassified_as={names[j]:int(matrix[i,j]) for j in range(14) if j!=i and matrix[i,j]})
    rated=[(name,per[name]) for name in names if per[name]['total']]
    targets=[per[name] for name in TARGETS if per[name]['total']]
    return dict(correct=int(matrix.trace()),total=len(rows),accuracy=int(matrix.trace())/len(rows),loss=loss_sum/len(rows),
        class_names=names,per_class=per,confusion_matrix=matrix.tolist(),predictions=predictions,
        macro_accuracy=sum(v['accuracy'] for _,v in rated)/len(rated),
        target_three_macro_accuracy=sum(v['accuracy'] for v in targets)/len(targets) if targets else None,
        worst_three=[dict(label=name,**v) for name,v in sorted(rated,key=lambda x:(x[1]['accuracy'],names.index(x[0])))[:3]])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    assert load(RUN/'running_state.json')['status']=='completed'
    set_runtime();names=load(RUN/'class_names.json');parents=load(RUN/'parent_metadata.json')
    epochs=set();selected={};specs={}
    for parent,meta in parents.items():specs['parent_'+parent]=Path(meta['path'])
    for arm in ARMS:
        ex=load(RUN/arm/'execution.json');assert ex['status']=='completed';epochs.add(ex['epochs'])
        path=Path(ex['checkpoint']);assert sha(path)==ex['checkpoint_sha256']
        cp=torch.load(path,map_location='cpu',weights_only=True);protocol=load(RUN/arm/'protocol.json')
        history=load(RUN/arm/'validation_class_history.json');eligible=[h for h in history if h['checkpoint_eligible']]
        expected=max(eligible,key=lambda h:(h['accuracy'],-h['loss']))
        assert cp['epoch']==expected['epoch'] and cp['selection_stats']==expected
        assert cp['identity']['arm']==arm and cp['identity']['ratio']==protocol['ratio']
        assert cp['parent_checkpoint_sha256']==parents[protocol['parent']]['sha256']
        assert cp['segmentation_training']['mask_views_seen_before_selection']==892
        assert cp['image_size']==224 and cp['class_names']==names and cp['variant']=='raw'
        assert all(torch.isfinite(v).all() for v in cp['model_state'].values() if v.is_floating_point())
        selected[arm]=dict(path=str(path),sha256=sha(path),epoch=cp['epoch'],parent_sha256=cp['parent_checkpoint_sha256'],
            ratio=protocol['ratio'],validation_correct=expected['correct'],validation_total=193,validation_loss=expected['loss'])
        specs[arm]=path
    assert len(epochs)==1 and next(iter(epochs))>=20
    lock=RUN/'locked_checkpoints.json'
    if lock.exists():assert load(lock)==selected
    else:dump(lock,selected)
    # 首次测试评分前，绑定权重、代码、完整输入协议和精度；恢复不能换清单。
    identity=dict(checkpoint_sha256={k:sha(p) for k,p in specs.items()},input_contract_sha256=sha(RUN/'input_contract.json'),
        training_contract_sha256=sha(RUN/'training_contract.json'),locked_sha256=sha(lock),evaluator_sha256=sha(__file__),
        precision=dict(cudnn_tf32=False,matmul_tf32=False,deterministic=True),test_used_for_selection=False)
    contract=RUN/'evaluation_contract.json'
    if contract.exists():assert load(contract)==identity
    else:dump(contract,identity)
    for path,digest in load(RUN/'input_contract.json')['files_sha256'].items():assert sha(path)==digest,path
    for path,digest in load(RUN/'prepared_code_fingerprints.json').items():assert sha(path)==digest,path
    for path,digest in load(RUN/'source_fingerprints.json').items():assert sha(path)==digest,path
    marker=RUN/'EVALUATION_STARTED.json'
    if marker.exists():
        assert args.resume,'已开始评分，只允许--resume恢复已保存结果'
        assert load(marker)['evaluation_contract_sha256']==sha(contract)
    else:dump(marker,dict(evaluation_contract_sha256=sha(contract),selection_locked=True))
    cohorts=dict(validation_original=load(RUN/'validation_original.json'),test_original=load(RUN/'test_original.json'))
    cohorts['field_three']=[dict(label=r['label'],source=r['source'],actual_input=r['source']) for r in load(RUN/'field_images_available.json')]
    assert [len(v) for v in cohorts.values()]==[193,167,3]
    results={};reload_checks={};directory=RUN/'evaluation';directory.mkdir(exist_ok=True)
    for key,path in specs.items():
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['class_names']==names and payload['image_size']==224
        resultfile=directory/(key+'.json')
        completed=load(resultfile) if resultfile.exists() else dict(checkpoint_sha256=sha(path),precision=identity['precision'],cohorts={})
        assert completed['checkpoint_sha256']==sha(path) and completed['precision']==identity['precision']
        model=create(payload,'cuda:0')
        if key in ARMS:
            cpu=create(payload,'cpu');x=tensor(cohorts['field_three'][0]['actual_input'])[None]
            with torch.inference_mode():a=cpu(x);b=model(x.cuda()).cpu()
            difference=float((a-b).abs().max());assert difference<.001
            reload_checks[key]=dict(strict_cpu_load=True,class_map_verified=True,image_size=224,
                cpu_gpu_max_logit_error=difference,prediction_agrees=int(a.argmax(1))==int(b.argmax(1)))
            del cpu
        for cohort,rows in cohorts.items():
            if cohort not in completed['cohorts']:
                value=evaluate(model,rows,names)
                if key in selected and cohort=='validation_original':
                    expected=selected[key]
                    assert value['correct']==expected['validation_correct']
                    assert math.isclose(value['loss'],expected['validation_loss'],rel_tol=1e-5,abs_tol=2e-6)
                completed['cohorts'][cohort]=value;dump(resultfile,completed)
            value=completed['cohorts'][cohort]
            print(key,cohort,f"{value['correct']}/{value['total']}",flush=True)
        results[key]=completed;del model,payload;torch.cuda.empty_cache()
    dump(RUN/'cpu_reload_checks.json',reload_checks)
    dump(RUN/'final_evaluation.json',dict(status='completed',epochs_per_arm=next(iter(epochs)),image_size=224,
        locked_checkpoints=selected,results=results,evaluation_contract_sha256=sha(contract),
        input_contract_sha256=sha(RUN/'input_contract.json'),test_or_field_used_for_selection=False,
        new_blind_test=False,physical_individual_independence_proven=False))


if __name__=='__main__':main()
