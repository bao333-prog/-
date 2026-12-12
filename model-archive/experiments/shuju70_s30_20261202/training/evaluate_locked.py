"""20轮结束、验证选模锁定后比较父版与新版。测试和现场结果不反向改变选模。"""
from pathlib import Path
import json,math,sys
import torch
from evaluate_core import evaluate,create,tensor
from train_worker import RUN,load,dump,set_runtime,verify_runtime_contract
from pair_contract import sha

def main():
    ex=load(RUN/'execution.json');assert ex['status']=='completed' and ex['epochs']==20
    verify_runtime_contract();set_runtime()
    cfg=load(RUN/'config.json');names=load(RUN/'class_names.json');best=Path(ex['checkpoint'])
    assert sha(best)==ex['checkpoint_sha256']
    cp=torch.load(best,map_location='cpu',weights_only=True)
    hist=load(RUN/'validation_class_history.json');eligible=[h for h in hist if h['checkpoint_eligible']]
    chosen=max(eligible,key=lambda x:(x['accuracy'],-x['loss']))
    assert cp['epoch']==chosen['epoch'] and cp['selection_stats']==chosen
    assert cp['image_size']==224 and cp['class_names']==names and cp['variant']=='raw'
    assert cp['parent_checkpoint_sha256']==sha(cfg['checkpoint'])==ex['parent_sha256']
    assert cp['new_data_supplement']['images']==cp['new_data_supplement']['seen_before_selection']==280
    assert cp['segmentation_training']['mask_views_seen_before_selection']==892
    assert all(torch.isfinite(v).all() for v in cp['model_state'].values() if v.is_floating_point())
    selected=dict(path=str(best),sha256=sha(best),epoch=cp['epoch'],parent_sha256=ex['parent_sha256'],validation_correct=chosen['correct'],validation_loss=chosen['loss'])
    lock=RUN/'locked_checkpoint.json'
    if lock.exists():assert load(lock)==selected
    else:dump(lock,selected)
    identity=dict(parent_sha256=sha(cfg['checkpoint']),new_sha256=sha(best),lock_sha256=sha(lock),
        training_contract_sha256=sha(RUN/'training_contract.json'),evaluator_sha256=sha(__file__),core_sha256=sha(RUN/'evaluate_core.py'),
        test_or_field_used_for_selection=False,precision=dict(cudnn_tf32=False,matmul_tf32=False,deterministic=True))
    path=RUN/'evaluation_contract.json'
    if path.exists():assert load(path)==identity
    else:dump(path,identity)
    cohorts=dict(validation_original=load(RUN/'validation_original.json'),test_original=load(RUN/'test_original.json'),
        field_three=[dict(r,actual_input=r['source']) for r in load(RUN/'field_images_available.json')],
        new_training_fit=load(RUN/'new_training.json'))
    assert [len(v) for v in cohorts.values()]==[193,167,3,280]
    results={};checks={}
    for label,weight in [('parent',Path(cfg['checkpoint'])),('supplemented',best)]:
        payload=torch.load(weight,map_location='cpu',weights_only=True)
        assert payload['class_names']==names and payload['image_size']==224
        model=create(payload,'cuda:0');result=dict(checkpoint_sha256=sha(weight),cohorts={})
        for cohort,rows in cohorts.items():
            value=evaluate(model,rows,names);result['cohorts'][cohort]=value
            if label=='supplemented' and cohort=='validation_original':
                assert value['correct']==chosen['correct']
                assert math.isclose(value['loss'],chosen['loss'],rel_tol=1e-5,abs_tol=2e-6)
            print(label,cohort,f"{value['correct']}/{value['total']}",flush=True)
        # 三张现场图逐一比较CPU与GPU。正式交付还会在独立新进程重新加载。
        if label=='supplemented':
            cpu=create(payload,'cpu');errors=[]
            with torch.inference_mode():
                for row in cohorts['field_three']:
                    x=tensor(row['actual_input'])[None];a=cpu(x);b=model(x.cuda()).cpu()
                    delta=float((a-b).abs().max());assert delta<.001 and a.argmax(1).item()==b.argmax(1).item();errors.append(delta)
            checks=dict(strict_cpu_load=True,class_map_verified=True,input_size=224,cpu_gpu_max_logit_errors=errors)
            del cpu
        results[label]=result;dump(RUN/(label+'_evaluation.json'),result)
        del model,payload;torch.cuda.empty_cache()
    dump(RUN/'final_evaluation.json',dict(status='completed',epochs=20,selected=selected,results=results,cpu_gpu_checks=checks,
        evaluation_contract_sha256=sha(path),new_data_is_training_only=True,new_blind_test=False,physical_individual_independence_proven=False))

if __name__=='__main__':main()
