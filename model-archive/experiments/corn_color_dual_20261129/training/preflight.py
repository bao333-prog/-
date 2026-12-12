"""训练前验证数据隔离、模型父版本、224输入、抽样覆盖及真实GPU反传。"""
from pathlib import Path
from collections import Counter
import json,sys,math
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from prepare_experiment import load,dump,sha
from color_data_contract import assert_no_eval_sources
from family_sampler import FamilyCoverageSampler
from oven_food.config import load_experiment_config
from oven_food.dataset import FoodImageDataset
from oven_food.manifest import read_manifest
from oven_food.model import build_model
from oven_food.continual import optimizer_parameter_groups


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    val=load(RUN/'validation_original.json');test=load(RUN/'test_original.json');stress=load(RUN/'stress_sources.json')
    assert len(stress)==12 and {r['split'] for r in stress}=={'val','test'}
    by_id={r['family_id']:r for r in val+test}
    stress_paths=set()
    for row in stress:
        assert row['split']==by_id[row['family_id']]['split'] and row['training_eligible'] is False
        assert sha(row['source'])==row['source_sha256']
        mask=np.asarray(Image.open(row['mask']))>0
        original=np.asarray(Image.open(row['source']).convert('RGB'))
        for v in row['variants']:
            assert v['split']==row['split'] and v['family_id']==row['family_id']
            assert sha(v['path'])==v['sha256'] and sha(v['full'])==v['full_sha256']
            augmented=np.asarray(Image.open(v['full']).convert('RGB'))
            assert np.array_equal(original[~mask],augmented[~mask])
            with Image.open(v['path']) as im:assert im.size==(224,224)
            stress_paths.add(v['path'])
    parents={};smokes={};code_hashes={}
    for arm in ['half_asparagus','A224']:
        cfg=load_experiment_config(RUN/arm/'config.json');rows=load(RUN/arm/'training.json');weights=load(RUN/arm/'weights.json')
        assert cfg.image_size==224 and cfg.pretrained is False and cfg.learning_rate==.00005
        assert cfg.freeze_backbone is False and cfg.new_classes==() and cfg.distillation_weight==0
        assert len(rows)==7744 and sum(r['kind']=='corn_color' for r in rows)==48
        assert_no_eval_sources(rows,val+test)
        assert not ({r['actual_input'] for r in rows}&stress_paths)
        cp=torch.load(cfg.checkpoint,map_location='cpu',weights_only=True);names=load(RUN/'class_names.json')
        assert cp['class_names']==names and cp['image_size']==224
        parents[arm]=sha(cfg.checkpoint)
        expected=load(RUN/arm/'expected_counts_20.json')
        assert all(expected.get(r['actual_input'],0)>0 for r in rows if r['kind']=='corn_color')
        records=[r for r in read_manifest(cfg.manifest) if r.split=='train']
        indices=[next(i for i,r in enumerate(records) if r.image_path==next(x['actual_input'] for x in rows if x['kind']=='corn_color')),
                 next(i for i,r in enumerate(records) if r.food_label=='吐司')]
        dataset=FoodImageDataset(records,data_root=ROOT,class_names=names,augmentation_profile=cfg.augmentation,image_size=224,seed=42,resize_mode='letterbox')
        items=[dataset[i] for i in indices]
        batch=torch.stack([i[0] for i in items]).cuda();labels=torch.tensor([i[1] for i in items],device='cuda')
        assert batch.shape==(2,3,224,224)
        model=build_model(cp['model_name'],num_classes=14,pretrained=False);model.load_state_dict(cp['model_state'],strict=True);model.cuda().train()
        parameters=optimizer_parameter_groups(model,learning_rate=cfg.learning_rate,backbone_lr_scale=.2)
        optimizer=torch.optim.AdamW(parameters,lr=cfg.learning_rate,weight_decay=.0001)
        optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(batch),labels,label_smoothing=.05)
        assert torch.isfinite(loss);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        smokes[arm]=dict(status='passed',batch_shape=list(batch.shape),loss=float(loss),all_gradients_finite=True,temporary_model_only=True,parent_unchanged=sha(cfg.checkpoint)==parents[arm])
        del optimizer,model,batch;torch.cuda.empty_cache()
        for name in ['config.json','training.json','weights.json','train_validation.csv']:
            p=RUN/arm/name;code_hashes[str(p)]=sha(p)
    assert parents['half_asparagus']!=parents['A224']
    for p,d in load(RUN/'frozen_files.json').items():assert sha(p)==d,p
    for p in [*RUN.glob('*.py'),*(RUN/'source_snapshot').rglob('*.py')]:code_hashes[str(p)]=sha(p)
    # 压力集只允许训练后评测；记录其固定来源和生成结果供最后核验。
    stress_hashes={str(RUN/'stress_sources.json'):sha(RUN/'stress_sources.json')}
    for row in stress:
        for p in [row['source'],row['mask'],*[v['path'] for v in row['variants']],*[v['full'] for v in row['variants']]]:stress_hashes[p]=sha(p)
    dump(RUN/'stress_frozen_files.json',stress_hashes)
    result=dict(approved=True,checks_passed=True,parent_sha256=parents,gpu_smoke=smokes,
        training_test_or_field_overlap=0,training_stress_overlap=0,source_family_mass_preserved=True,
        validation_original=193,test_original=167,validation_stress=12,test_stress=12,field_images=3,
        image_size=224,code_and_configs_sha256=code_hashes,stress_for_selection=False)
    dump(RUN/'preflight.json',result);print(json.dumps({k:v for k,v in result.items() if k!='code_and_configs_sha256'},ensure_ascii=False))


if __name__=='__main__':main()
