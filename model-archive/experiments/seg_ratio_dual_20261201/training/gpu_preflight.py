"""正式训练前的GPU、真实数据反传及优化器/随机状态恢复核验。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,sys
import numpy as np
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from training_control import load,dump,ARMS
from pair_contract import sha,assert_training_views,assert_csv_alignment,assert_isolated
from ratio_sampler import validate_sampling_plan
from train_worker import set_runtime,build_components,capture_rng,restore_rng
from oven_food.config import load_experiment_config
from oven_food.dataset import FoodImageDataset
from oven_food.manifest import read_manifest
from dataclasses import asdict


def main():
    assert torch.cuda.is_available(),'GPU unavailable; no CPU fallback'
    approval=load(RUN/'approval.json');contract=load(RUN/'training_contract.json')
    assert approval['approved'] and approval['arms']==list(ARMS)
    assert sha(RUN/'input_contract.json')==approval['input_contract_sha256']==contract['input_contract_sha256']
    for path,digest in load(RUN/'input_contract.json')['files_sha256'].items():assert sha(path)==digest,path
    for path,digest in contract['code_sha256'].items():assert sha(path)==digest,path
    frozen=load(RUN/'source_fingerprints.json')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path,actual in zip(frozen,pool.map(sha,frozen)):assert actual==frozen[path],path
    rows=load(RUN/'training.json');pairs=load(RUN/'pair_manifest.json');val=load(RUN/'validation_original.json')
    assert_training_views(rows,pairs,load(ROOT/'runs/asparagus_half_20261126_172248/training_integrated.json'))
    records=read_manifest(RUN/'train_validation.csv');assert_csv_alignment([asdict(r) for r in records],rows,val)
    assert_isolated(rows,val+load(RUN/'test_original.json'))
    with np.load(RUN/'sampling_plan.npz',allow_pickle=False) as data:plan={r:data[f'S{r}'] for r in (30,50,70)}
    audit=validate_sampling_plan(plan,rows,pairs)
    parents=load(RUN/'parent_metadata.json');names=load(RUN/'class_names.json')
    for arm in ARMS:
        cfg=load_experiment_config(RUN/arm/'config.json');protocol=load(RUN/arm/'protocol.json')
        assert protocol['parent'] in parents and arm==f"{protocol['parent']}_S{protocol['ratio']}"
        assert cfg.checkpoint==parents[protocol['parent']]['path'] and sha(cfg.checkpoint)==protocol['parent_sha256']
        assert Path(cfg.manifest)==RUN/'train_validation.csv' and Path(cfg.output_dir)==RUN/arm/'training'
        assert protocol['sampling_key']==f"S{protocol['ratio']}" and Path(protocol['common_sampling_plan'])==RUN/'sampling_plan.npz'
        assert cfg.image_size==224 and cfg.resize_mode=='letterbox' and cfg.augmentation=='oven_geometry'
        assert cfg.batch_size==32 and cfg.num_workers==0 and cfg.device=='cuda:0' and cfg.seed==42
        assert cfg.learning_rate==.00005 and cfg.backbone_lr_scale==.2 and cfg.weight_decay==.0001
        assert cfg.label_smoothing==.05 and cfg.epochs==20 and cfg.lr_schedule=='cosine'
        assert cfg.target_fraction is None and not cfg.freeze_backbone and not cfg.new_classes and cfg.distillation_weight==0
    checks={};train_records=[r for r in records if r.split=='train']
    indices=[next(i for i,r in enumerate(rows) if r['kind']=='food_masked'),
             next(i for i,r in enumerate(rows) if r['kind']=='original' and r['label']=='香肠')]
    for parent in ('half_asparagus','A224'):
        cfg=load_experiment_config(RUN/(parent+'_S30')/'config.json');set_runtime()
        ds=FoodImageDataset(train_records,data_root=ROOT,class_names=names,augmentation_profile=cfg.augmentation,
            image_size=224,seed=42,resize_mode='letterbox')
        tg=torch.Generator().manual_seed(42);vg=torch.Generator().manual_seed(42)
        model,opt,sched=build_components(cfg,names)
        cp=torch.load(cfg.checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(cp['model_state'],strict=True);del cp
        criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
        def step(m,o):
            batch=[ds[i] for i in indices];x=torch.stack([b[0] for b in batch]).cuda();y=torch.tensor([b[1] for b in batch],device='cuda')
            m.train();o.zero_grad(set_to_none=True);logits=m(x);loss=criterion(logits,y)
            assert torch.isfinite(loss);loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            o.step();return logits.detach().cpu(),float(loss.detach())
        _,first_loss=step(model,opt);sched.step()
        buffer=io.BytesIO()
        torch.save(dict(model_state=model.state_dict(),optimizer_state=opt.state_dict(),scheduler_state=sched.state_dict(),rng=capture_rng(ds,tg,vg)),buffer)
        expected_logits,_=step(model,opt)
        expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        resumed,ropt,rsched=build_components(cfg,names);buffer.seek(0)
        saved=torch.load(buffer,map_location='cpu',weights_only=False)
        resumed.load_state_dict(saved['model_state'],strict=True);ropt.load_state_dict(saved['optimizer_state']);rsched.load_state_dict(saved['scheduler_state'])
        restore_rng(saved['rng'],ds,tg,vg);observed_logits,_=step(resumed,ropt)
        logit_error=float((expected_logits-observed_logits).abs().max())
        param_error=max(float((expected[k]-v.detach().cpu()).abs().max()) for k,v in resumed.state_dict().items() if v.is_floating_point())
        assert logit_error<1e-5 and param_error<1e-6,(logit_error,param_error)
        assert sha(cfg.checkpoint)==parents[parent]['sha256']
        checks[parent]=dict(first_loss=first_loss,finite_gradients=True,resumed_next_step_logit_max_error=logit_error,
            resumed_next_step_parameter_max_error=param_error,parent_unchanged=True,temporary_model_only=True)
        del model,resumed,opt,ropt,sched,rsched,saved,buffer;torch.cuda.empty_cache()
    result=dict(status='passed',gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,input_size=224,
        training_contract_sha256=sha(RUN/'training_contract.json'),input_contract_sha256=sha(RUN/'input_contract.json'),
        protected_files_verified=len(frozen),plan=audit,resume_checks=checks,train_test_source_overlap=0,
        formal_training_started=False,precision=dict(cudnn_tf32=False,matmul_tf32=False,deterministic=True))
    dump(RUN/'gpu_preflight.json',result)
    print('GPU_PREFLIGHT_PASSED',checks,flush=True)


if __name__=='__main__':main()
