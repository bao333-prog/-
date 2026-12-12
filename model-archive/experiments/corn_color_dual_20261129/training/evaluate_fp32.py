"""保留首次TF32评分，再用与训练相同的FP32设置评测四份已锁定权重。"""
from pathlib import Path
import shutil
import sys
import torch

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN))
import evaluate_locked as evaluator
load,dump,sha=evaluator.load,evaluator.dump,evaluator.sha


def main():
    diagnostic=load(RUN/'validation_precision_diagnostic.json')
    assert diagnostic['only_disable_cudnn_tf32']['loss']==diagnostic['training_record']['loss']
    assert diagnostic['default_settings']['cudnn_tf32'] is True
    audit=RUN/'first_scoring_tf32'
    if not audit.exists():
        audit.mkdir()
        # 只移动本轮生成的评分输出；移动前核对每个绝对路径仍在本轮目录下。
        for name in ['evaluation','EVALUATION_STARTED.json','cpu_reload_checks.json','final_evaluation.log']:
            source=(RUN/name).resolve();target=(audit/name).resolve()
            assert source.is_relative_to(RUN) and target.is_relative_to(RUN)
            assert source.exists() and not target.exists()
            shutil.move(str(source),str(target))
        for name in ['evaluation_contract.json','locked_checkpoints.json','validation_precision_diagnostic.json']:
            shutil.copyfile(RUN/name,audit/name)
        dump(audit/'audit.json',dict(reason='cuDNN TF32 default differed from training; validation loss guard stopped scoring',
             used_for_selection=False,complete_final_evaluation=False,
             files_sha256={str(p.relative_to(audit)):sha(p) for p in audit.rglob('*') if p.is_file()}))
    else:
        assert (audit/'audit.json').is_file()
    assert not (RUN/'final_evaluation.json').exists(),'最终统一评分已完成，拒绝重复评分'
    flags=dict(cudnn_tf32=False,matmul_tf32=False,cudnn_deterministic=True,cudnn_benchmark=False)
    identity=dict(settings=flags,evaluator_sha256=sha(RUN/'evaluate_locked.py'),
                  launcher_sha256=sha(__file__),evaluation_contract_sha256=sha(RUN/'evaluation_contract.json'),
                  locked_checkpoints_sha256=sha(RUN/'locked_checkpoints.json'),
                  diagnosis_sha256=sha(RUN/'validation_precision_diagnostic.json'))
    contract=RUN/'fp32_evaluation_runtime_contract.json'
    if contract.exists():assert load(contract)==identity
    else:dump(contract,identity)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    # evaluator源码与原评分输入契约均不修改；恢复仅复用这套FP32目录的已保存结果。
    evaluator.main()
    final=load(RUN/'final_evaluation.json')
    for key,value in final['results'].items():
        value['runtime_settings']=flags
        dump(RUN/'evaluation'/(key+'.json'),value)
    final['runtime_settings']=flags
    final['runtime_contract_sha256']=sha(contract)
    final['first_tf32_attempt_preserved']=str(audit)
    final['recovery_changed_weights_or_selection']=False
    dump(RUN/'final_evaluation.json',final)
    dump(RUN/'fp32_evaluation_completed.json',dict(status='completed',runtime_contract_sha256=sha(contract),
         final_evaluation_sha256=sha(RUN/'final_evaluation.json'),all_four_models_same_precision=True))
    print('UNIFIED_FP32_EVALUATION_COMPLETED',flush=True)


if __name__=='__main__':main()
