"""正式训练前核验来源文件、GPU真实反传及优化器/随机状态恢复。临时步骤不写父权重。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import io,sys
import numpy as np
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from train_worker import set_runtime,build_components,capture_rng,restore_rng,load,dump
from pair_contract import sha,assert_isolated,assert_csv_alignment
from oven_food.config import load_experiment_config
from oven_food.dataset import FoodImageDataset
from oven_food.manifest import read_manifest

def freeze():
    paths=[RUN/f for f in ['config.json','protocol.json','authorization.json','train_validation.csv','training.json','new_training.json','validation_original.json','test_original.json','field_images_available.json','class_names.json','sampling_plan.npz','selected_inventory.json','protected_files.json','train_worker.py','supplement.py','pair_contract.py','validation_monitor.py','prepare_training.py','gpu_preflight.py']]
    paths+=list((RUN/'source_snapshot').rglob('*.py'))
    contract=dict(files_sha256={str(p):sha(p) for p in paths},input_size=224,new_images=280,epochs=20)
    path=RUN/'training_contract.json'
    if path.exists():assert load(path)==contract,'frozen training contract changed'
    else:dump(path,contract)
    return contract

def main():
    assert torch.cuda.is_available(),'GPU unavailable; stop, no automatic CPU fallback'
    contract=freeze();assert load(RUN/'authorization.json')['authorized']
    protected=load(RUN/'protected_files.json')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path,digest in zip(protected,pool.map(sha,protected)):assert digest==protected[path],path
    cfg=load_experiment_config(RUN/'config.json');names=load(RUN/'class_names.json');rows=load(RUN/'training.json')
    records=read_manifest(cfg.manifest);assert_csv_alignment([asdict(r) for r in records],rows,load(RUN/'validation_original.json'))
    assert_isolated(rows,load(RUN/'validation_original.json')+load(RUN/'test_original.json'))
    assert cfg.image_size==224 and cfg.augmentation=='oven_geometry' and cfg.resize_mode=='letterbox'
    assert cfg.epochs==20 and cfg.batch_size==32 and cfg.num_workers==0 and cfg.learning_rate==5e-5
    assert cfg.backbone_lr_scale==.2 and not cfg.freeze_backbone and cfg.target_fraction is None
    set_runtime();ds=FoodImageDataset([r for r in records if r.split=='train'],data_root=ROOT,class_names=names,augmentation_profile='oven_geometry',image_size=224,seed=42,resize_mode='letterbox')
    tg=torch.Generator().manual_seed(42);vg=torch.Generator().manual_seed(42)
    model,opt,sched=build_components(cfg,names)
    cp=torch.load(cfg.checkpoint,map_location='cpu',weights_only=True)
    assert cp['class_names']==names and cp['image_size']==224 and cp['variant']=='raw'
    model.load_state_dict(cp['model_state'],strict=True);del cp
    ids=[next(i for i,r in enumerate(rows) if r['kind']=='new_original'),next(i for i,r in enumerate(rows) if r['kind']=='food_masked'),next(i for i,r in enumerate(rows) if r['kind']=='original' and r['label']=='香肠')]
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
    def step(m,o):
        samples=[ds[i] for i in ids];x=torch.stack([v[0] for v in samples]).cuda();y=torch.tensor([v[1] for v in samples],device='cuda')
        m.train();o.zero_grad(set_to_none=True);logits=m(x);loss=criterion(logits,y)
        assert torch.isfinite(logits).all() and torch.isfinite(loss);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        o.step();return logits.detach().cpu(),float(loss.detach())
    _,first_loss=step(model,opt);sched.step();buffer=io.BytesIO()
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=capture_rng(ds,tg,vg)),buffer)
    expected,_=step(model,opt);state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    resumed,ropt,rsched=build_components(cfg,names);buffer.seek(0);saved=torch.load(buffer,map_location='cpu',weights_only=False)
    resumed.load_state_dict(saved['model'],strict=True);ropt.load_state_dict(saved['optimizer']);rsched.load_state_dict(saved['scheduler']);restore_rng(saved['rng'],ds,tg,vg)
    observed,_=step(resumed,ropt)
    logits_error=float((expected-observed).abs().max());parameter_error=max(float((state[k]-v.detach().cpu()).abs().max()) for k,v in resumed.state_dict().items() if v.is_floating_point())
    assert logits_error<1e-5 and parameter_error<1e-6
    assert sha(cfg.checkpoint)==load(RUN/'protocol.json')['parent_sha256']
    result=dict(status='passed',gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),training_contract_sha256=sha(RUN/'training_contract.json'),protected_files_verified=len(protected),first_loss=first_loss,finite_gradients=True,resumed_next_step_logit_max_error=logits_error,resumed_next_step_parameter_max_error=parameter_error,temporary_steps_only=True,parent_unchanged=True,precision=dict(cudnn_tf32=False,matmul_tf32=False,deterministic=True))
    dump(RUN/'gpu_preflight.json',result);print('GPU_PREFLIGHT_PASSED',result,flush=True)

if __name__=='__main__':main()
