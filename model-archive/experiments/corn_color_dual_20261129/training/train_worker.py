"""单个父版本的独立GPU微调；训练过程只读取训练和原始验证清单。"""
from pathlib import Path
from collections import Counter
import argparse,json,sys,time,random
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from oven_food.config import load_experiment_config
from oven_food.dataset import FoodImageDataset
import oven_food.train as training
from family_sampler import FamilyCoverageSampler
from validation_monitor import validate_with_class_metrics
from continuation import should_stop
from prepare_experiment import load,dump,sha
from color_data_contract import color_checkpoint_eligible


def run(arm):
    folder=RUN/arm;cfg=load_experiment_config(folder/'config.json')
    preflight=load(RUN/'preflight.json')
    assert preflight['approved'] and preflight['checks_passed']
    assert torch.cuda.is_available() and cfg.device=='cuda:0'
    assert cfg.image_size==224 and cfg.resize_mode=='letterbox'
    assert sha(cfg.checkpoint)==preflight['parent_sha256'][arm]
    for p,digest in preflight['code_and_configs_sha256'].items():assert sha(p)==digest,p
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=load(folder/'training.json');weights=load(folder/'weights.json');names=load(RUN/'class_names.json')
    counts=Counter();history=[];sampler_instance=None;started=time.perf_counter()
    color_paths=[r['actual_input'] for r in rows if r['kind']=='corn_color']
    original_getitem=FoodImageDataset.__getitem__

    def tracked(dataset,index):
        result=original_getitem(dataset,index)
        if dataset.augmentation_profile==cfg.augmentation:counts[dataset.records[index].image_path]+=1
        return result

    def sampler(records,target_fraction,torch_module,sampler_type):
        nonlocal sampler_instance
        assert target_fraction==.75
        assert [r.image_path for r in records]==[r['actual_input'] for r in rows]
        sampler_instance=FamilyCoverageSampler(rows,weights,seed=cfg.seed,coverage_interval=4)
        return sampler_instance

    def validate(model,loader,criterion,device,torch_module):
        loss,accuracy,stats=validate_with_class_metrics(model,loader,criterion,device,names)
        epoch=len(history)+1
        history.append(dict(epoch=epoch,loss=loss,accuracy=accuracy,
            new_color_views_seen=sum(counts[p]>0 for p in color_paths),
            checkpoint_eligible=color_checkpoint_eligible(color_paths,counts),**stats))
        dump(folder/'validation_class_history.json',history)
        return loss,accuracy

    def select_after_color_coverage(accuracy,loss,best_accuracy,best_loss):
        return (color_checkpoint_eligible(color_paths,counts) and np.isfinite(accuracy) and np.isfinite(loss)
            and (accuracy>best_accuracy or (accuracy==best_accuracy and loss<best_loss)))

    def epoch_complete(state):
        epoch=state['epoch'];h=state['history'];dump(folder/'training/history.json',h)
        best=folder/'training/best.pt'
        cp=torch.load(best,map_location='cpu',weights_only=True) if best.exists() else None
        if cp is not None and cp['epoch']==epoch:
            cp.update(parent_checkpoint_sha256=preflight['parent_sha256'][arm],
                selection_stats=history[-1],variant='raw',color_training=dict(source_count=24,color_views=48,chroma_factors=[.6,.25],
                selection='all48_color_views_seen_then_original_validation_accuracy_then_loss',stress_and_field_used_for_selection=False,
                color_views_seen_before_selection=sum(counts[p]>0 for p in color_paths)))
            torch.save(cp,best)
        torch.save(dict(model_state=state['model'].state_dict(),optimizer_state=state['optimizer'].state_dict(),
            scheduler_state=state['scheduler'].state_dict() if state['scheduler'] else None,epoch=epoch,history=h,
            model_name=cfg.model_name,image_size=224,class_names=names,parent_checkpoint_sha256=preflight['parent_sha256'][arm],
            sampler_epoch=sampler_instance.epoch,sampler_rng=sampler_instance.generator.get_state(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            augmentation_rng=state['train_dataset'].augmenter._rng.getstate(),loader_rng=state['loader_generator'].get_state(),
            sample_counts=dict(counts)),folder/'training/last.pt')
        stop=should_stop(h)
        colored=[counts[r['actual_input']] for r in rows if r['kind']=='corn_color']
        status=dict(epoch=epoch,train_loss=h[-1]['train_loss'],validation_loss=h[-1]['validation_loss'],
            validation_accuracy=h[-1]['validation_accuracy'],elapsed_seconds=time.perf_counter()-started,
            new_color_views_seen=sum(n>0 for n in colored),new_color_views=48,
            checkpoint_eligible=color_checkpoint_eligible(color_paths,counts),stop=stop,test_used=False)
        dump(folder/'progress.json',status);dump(folder/'sample_counts.json',dict(counts))
        print(json.dumps(dict(arm=arm,**status),ensure_ascii=False),flush=True)
        return stop

    FoodImageDataset.__getitem__=tracked
    training._weighted_sampler=sampler;training._validate_epoch=validate
    training._is_better_checkpoint=select_after_color_coverage
    training._epoch_complete=epoch_complete;training._maximum_epochs=60
    dump(folder/'execution.json',dict(status='running',parent_sha256=sha(cfg.checkpoint),training_started=True,gpu=torch.cuda.get_device_name(0),test_used_for_selection=False))
    try:
        best=training.train_experiment(cfg);epochs=len(history)
        expected=Counter();sim=FamilyCoverageSampler(rows,weights,seed=42,coverage_interval=4)
        for _ in range(epochs):expected.update(rows[i]['actual_input'] for i in sim)
        assert counts==expected
        assert all(counts[r['actual_input']]>0 for r in rows if r['kind']=='corn_color')
        assert sha(cfg.checkpoint)==preflight['parent_sha256'][arm]
        dump(folder/'execution.json',dict(status='completed',epochs=epochs,seconds=time.perf_counter()-started,
            checkpoint=str(best),checkpoint_sha256=sha(best),parent_sha256=sha(cfg.checkpoint),training_started=True,
            sample_reads=sum(counts.values()),new_color_views_actually_read=48,test_used_for_selection=False,
            optimizer_new=True,other_arm_learned_state_used=False,gpu=torch.cuda.get_device_name(0)))
    except Exception as exc:
        dump(folder/'execution.json',dict(status='failed',error=repr(exc),seconds=time.perf_counter()-started))
        dump(folder/'partial_sample_counts.json',dict(counts));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True,choices=['half_asparagus','A224'])
    run(parser.parse_args().arm)
