"""只用原验证集定位重载损失差异；不读测试/现场结果，不改变选定权重。"""
from pathlib import Path
import json
import torch
import evaluate_locked as evaluator

RUN=Path(__file__).resolve().parent
load=evaluator.load


def main():
    torch.set_num_threads(4)
    rows=load(RUN/'validation_original.json');names=load(RUN/'class_names.json')
    selected=load(RUN/'locked_checkpoints.json')['A224']
    cp=torch.load(selected['path'],map_location='cpu',weights_only=True)
    model=evaluator.create(cp,'cuda:0')
    modes={}
    modes['default_settings']=dict(cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                  deterministic=torch.backends.cudnn.deterministic)
    first=evaluator.evaluate(model,rows,names)
    modes['default_gpu']=dict(loss=first['loss'],correct=first['correct'])
    torch.backends.cudnn.allow_tf32=False
    second=evaluator.evaluate(model,rows,names)
    modes['only_disable_cudnn_tf32']=dict(loss=second['loss'],correct=second['correct'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    third=evaluator.evaluate(model,rows,names)
    modes['match_worker_flags']=dict(loss=third['loss'],correct=third['correct'])
    model.to('cpu')
    cpu=evaluator.evaluate(model,rows,names,device='cpu')
    modes['cpu_fp32']=dict(loss=cpu['loss'],correct=cpu['correct'])
    modes['training_record']=dict(loss=selected['validation_loss'],correct=selected['validation_correct'])
    evaluator.dump(RUN/'validation_precision_diagnostic.json',modes)
    print(json.dumps(modes,ensure_ascii=False))


if __name__=='__main__':main()
