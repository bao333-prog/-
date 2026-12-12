"""私有固定索引训练循环，复用冻结配置、数据集、模型和优化器分组，不改公共接口。"""
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import argparse,math,os,random,sys,time
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from oven_food.config import load_experiment_config
from oven_food.dataset import FoodImageDataset,IMAGENET_MEAN,IMAGENET_STD
from oven_food.model import build_model
from oven_food.manifest import read_manifest
from oven_food.continual import optimizer_parameter_groups
from pair_contract import sha,TARGETS
from supplement import eligible as checkpoint_eligible
import json

def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def assert_resume_identity(a,b):
    if a!=b:raise ValueError("resume identity mismatch")
def assert_actual_indices(a,b):
    if not np.array_equal(a,b):raise ValueError("actual sampling order mismatch")
from validation_monitor import validate_with_class_metrics


def set_runtime(seed=42):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def build_components(cfg,names):
    model=build_model(cfg.model_name,num_classes=len(names),pretrained=False,freeze_backbone=False).cuda()
    groups=optimizer_parameter_groups(model,learning_rate=cfg.learning_rate,backbone_lr_scale=cfg.backbone_lr_scale)
    optimizer=torch.optim.AdamW(groups,lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda epoch: .05+.95*(1+math.cos(math.pi*min(epoch,cfg.epochs)/cfg.epochs))/2)
    return model,optimizer,scheduler


def capture_rng(dataset,train_gen,val_gen):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),augmentation=dataset.augmenter._rng.getstate(),
        train_loader=train_gen.get_state(),validation_loader=val_gen.get_state())


def restore_rng(state,dataset,train_gen,val_gen):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda']);dataset.augmenter._rng.setstate(state['augmentation'])
    train_gen.set_state(state['train_loader']);val_gen.set_state(state['validation_loader'])


def save_checkpoint(path,value):
    temporary=path.with_suffix('.pt.tmp');torch.save(value,temporary);os.replace(temporary,path)


class TrackedDataset(Dataset):
    def __init__(self,base,counts):self.base=base;self.counts=counts;self.indices=[]
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        result=self.base[int(index)]
        self.counts[self.base.records[int(index)].image_path]+=1;self.indices.append(int(index))
        return result


def verify_runtime_contract():
    if (RUN/'TRAINING_HOLD.json').exists():
        raise RuntimeError('训练暂停：用户要求先浏览每类70张筛选结果，旧280张全量方案不再执行')
    contract=load(RUN/'training_contract.json')
    for path,digest in contract['files_sha256'].items():assert sha(path)==digest,path
    for path,digest in load(RUN/'protected_files.json').items():assert sha(path)==digest,path
    preflight=load(RUN/'gpu_preflight.json');assert preflight['status']=='passed'
    assert preflight['training_contract_sha256']==sha(RUN/'training_contract.json')
    return contract


def run(end_epoch=20):
    arm="half_asparagus_S30_shuju70"
    assert 1<=end_epoch<=20 and torch.cuda.is_available()
    contract=verify_runtime_contract();set_runtime()
    folder=RUN;cfg=load_experiment_config(folder/'config.json');protocol=load(folder/'protocol.json')
    names=load(RUN/'class_names.json');rows=load(RUN/'training.json')
    assert cfg.image_size==224 and cfg.augmentation=='oven_geometry' and cfg.target_fraction is None
    assert Path(cfg.manifest)==RUN/'train_validation.csv' and protocol['sampling_key']=='supplement'
    assert sha(cfg.checkpoint)==protocol['parent_sha256']
    identity=dict(arm=arm,parent_sha256=protocol['parent_sha256'],ratio=protocol['ratio'],
        input_contract_sha256=sha(RUN/'protected_files.json'),training_contract_sha256=sha(RUN/'training_contract.json'))
    records=read_manifest(cfg.manifest);train_records=[r for r in records if r.split=='train'];val_records=[r for r in records if r.split=='val']
    assert [r.image_path for r in train_records]==[r['actual_input'] for r in rows]
    assert len(train_records)==7868 and len(val_records)==193
    dataset=FoodImageDataset(train_records,data_root=ROOT,class_names=names,augmentation_profile=cfg.augmentation,
        image_size=224,seed=42,resize_mode='letterbox')
    validation=FoodImageDataset(val_records,data_root=ROOT,class_names=names,augmentation_profile='baseline',
        image_size=224,seed=42,resize_mode='letterbox')
    train_gen=torch.Generator().manual_seed(42);val_gen=torch.Generator().manual_seed(42)
    val_loader=DataLoader(validation,batch_size=32,shuffle=False,num_workers=0,pin_memory=True,generator=val_gen)
    with np.load(RUN/'sampling_plan.npz',allow_pickle=False) as data:plan=data[protocol['sampling_key']]
    mask_paths=[r['actual_input'] for r in rows if r['kind']=='food_masked']
    new_paths=[r['actual_input'] for r in rows if r['kind']=='new_original']
    required_paths=mask_paths+new_paths
    assert len(new_paths)==280
    assert len(mask_paths)==892
    out=Path(cfg.output_dir);last=out/'last.pt';best=out/'best.pt'
    model,optimizer,scheduler=build_components(cfg,names)
    start_epoch=0;history=[];validation_history=[];counts=Counter();seconds=0.;best_accuracy=-1.;best_loss=math.inf
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        assert_resume_identity(state['identity'],identity)
        model.load_state_dict(state['model_state'],strict=True);optimizer.load_state_dict(state['optimizer_state']);scheduler.load_state_dict(state['scheduler_state'])
        start_epoch=state['epoch'];history=state['history'];validation_history=state['validation_history'];counts=Counter(state['sample_counts'])
        seconds=state['seconds'];best_accuracy=state['best_accuracy'];best_loss=state['best_loss']
        if state['best_sha256'] is not None:assert sha(best)==state['best_sha256']
        restore_rng(state['rng'],dataset,train_gen,val_gen);del state
    else:
        assert not out.exists(),'refuse to overwrite an unexplained training directory'
        parent=torch.load(cfg.checkpoint,map_location='cpu',weights_only=True)
        assert parent['class_names']==names and parent['image_size']==224
        model.load_state_dict(parent['model_state'],strict=True);del parent
        out.mkdir(parents=True)
    if start_epoch>end_epoch:raise ValueError('cannot shorten an already trained arm')
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    validation_criterion=torch.nn.CrossEntropyLoss();tracked=TrackedDataset(dataset,counts)
    started=time.perf_counter()
    dump(folder/'execution.json',dict(status='running',end_epoch=end_epoch,starting_epoch=start_epoch,**identity))
    try:
        for epoch in range(start_epoch+1,end_epoch+1):
            model.train();tracked.indices=[];loss_sum=0.;total=0
            rates=[group['lr'] for group in optimizer.param_groups]
            loader=DataLoader(tracked,batch_size=32,sampler=plan[epoch-1].tolist(),num_workers=0,
                pin_memory=True,generator=train_gen)
            for images,labels in loader:
                images=images.cuda(non_blocking=True);labels=labels.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True);logits=model(images);loss=criterion(logits,labels)
                if not torch.isfinite(loss) or not torch.isfinite(logits).all():raise FloatingPointError('non-finite training output')
                loss.backward();optimizer.step();loss_sum+=loss.item()*labels.size(0);total+=labels.size(0)
            assert_actual_indices(tracked.indices,plan[epoch-1]);assert total==5600
            for label in protocol['new_counts']:
                assert sum(rows[i]['label']==label and rows[i]['kind']=='new_original' for i in tracked.indices)==200
            loss,accuracy,stats=validate_with_class_metrics(model,val_loader,validation_criterion,'cuda:0',names)
            eligible=checkpoint_eligible(required_paths,counts)
            mask_counts={label:sum(rows[i]['label']==label and rows[i]['kind']=='food_masked' for i in tracked.indices) for label in TARGETS}
            assert all(n==protocol['ratio']*4 for n in mask_counts.values())
            metrics=dict(epoch=epoch,train_loss=loss_sum/total,validation_loss=loss,validation_accuracy=accuracy,
                backbone_learning_rate=rates[0],head_learning_rate=rates[-1],actual_reads=total,
                masked_reads_per_target_class=mask_counts,new_mask_views_seen=sum(counts[p]>0 for p in mask_paths),new_photo_views_seen=sum(counts[p]>0 for p in new_paths),checkpoint_eligible=eligible)
            history.append(metrics);validation_history.append(dict(epoch=epoch,loss=loss,accuracy=accuracy,checkpoint_eligible=eligible,**stats))
            if eligible and (accuracy>best_accuracy or (accuracy==best_accuracy and loss<best_loss)):
                best_accuracy=accuracy;best_loss=loss
                save_checkpoint(best,dict(model_state=model.state_dict(),class_names=names,model_name=cfg.model_name,image_size=224,
                    epoch=epoch,validation_accuracy=accuracy,validation_loss=loss,class_loss_weights=None,incremental=None,distillation=None,
                    preprocessing=dict(resize_mode='letterbox',mean=IMAGENET_MEAN.tolist(),std=IMAGENET_STD.tolist()),config=asdict(cfg),
                    parent_checkpoint_sha256=identity['parent_sha256'],variant='raw',selection_stats=validation_history[-1],identity=identity,
                    segmentation_training=dict(ratio=protocol['ratio'],masked_views=892,mask_views_seen_before_selection=892,
                        selection='all892_masks_and280_newphotos_seen_then_original_validation_accuracy_then_loss',test_or_field_used_for_selection=False),new_data_supplement=dict(images=280,counts=protocol['new_counts'],seen_before_selection=280,train_only=True,new_reads_per_affected_class=200,old_reads_per_affected_class=200)))
            scheduler.step();elapsed=seconds+time.perf_counter()-started
            save_checkpoint(last,dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),scheduler_state=scheduler.state_dict(),
                identity=identity,epoch=epoch,history=history,validation_history=validation_history,sample_counts=dict(counts),
                best_accuracy=best_accuracy,best_loss=best_loss,best_sha256=sha(best) if best.exists() else None,
                rng=capture_rng(dataset,train_gen,val_gen),seconds=elapsed))
            dump(out/'history.json',history);dump(folder/'validation_class_history.json',validation_history)
            dump(folder/'sample_counts.json',dict(counts));dump(folder/'progress.json',dict(arm=arm,seconds=elapsed,**metrics))
            print(f"{arm} epoch{epoch} train_loss={metrics['train_loss']:.6f} validation={stats['correct']}/193 loss={loss:.6f} masks={metrics['new_mask_views_seen']}/892 new={metrics['new_photo_views_seen']}/280",flush=True)
        expected=Counter(rows[int(i)]['actual_input'] for i in plan[:end_epoch].ravel())
        assert counts==expected and sha(cfg.checkpoint)==identity['parent_sha256']
        dump(folder/'execution.json',dict(status='completed',epochs=end_epoch,seconds=seconds+time.perf_counter()-started,
            checkpoint=str(best) if best.exists() else None,checkpoint_sha256=sha(best) if best.exists() else None,
            sample_reads=sum(counts.values()),test_used_for_selection=False,optimizer_new_at_epoch0=True,
            other_arm_learned_state_used=False,**identity))
    except Exception as error:
        dump(folder/'execution.json',dict(status='failed',error=repr(error),completed_epochs=len(history),**identity));raise


if __name__=='__main__':
    run(20)
