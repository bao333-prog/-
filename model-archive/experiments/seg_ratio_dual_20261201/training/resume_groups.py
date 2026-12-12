"""仅在旧控制器已退出后使用的恢复入口；不改变冻结worker与模型身份。"""
import argparse,os,subprocess,sys,time
from pathlib import Path
from training_control import ARMS,RUN,load,dump,shared_stop,assert_resume_identity
from pair_contract import sha


def recover_target(counts):
    if set(counts)!=set(ARMS) or any(type(n) is not int or not 0<=n<=60 for n in counts.values()):
        raise ValueError('invalid six-arm checkpoint epochs')
    high=max(counts.values());low=min(counts.values())
    if high>20 and low<high-1:raise ValueError('extension gap exceeds the shared-epoch protocol; audit required')
    return max(20,high)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--controller-exited',action='store_true');args=parser.parse_args()
    if not args.controller_exited:raise RuntimeError('first verify the original controller has exited; do not run two controllers')
    import torch
    from train_worker import verify_runtime_contract
    verify_runtime_contract();counts={};states={}
    for arm in ARMS:
        path=RUN/arm/'training/last.pt'
        if not path.exists():
            if path.parent.exists():raise RuntimeError('unexplained partial arm; audit before restart: '+arm)
            counts[arm]=0;continue
        state=torch.load(path,map_location='cpu',weights_only=False);protocol=load(RUN/arm/'protocol.json')
        expected=dict(arm=arm,parent_sha256=protocol['parent_sha256'],ratio=protocol['ratio'],
            input_contract_sha256=sha(RUN/'input_contract.json'),training_contract_sha256=sha(RUN/'training_contract.json'))
        assert_resume_identity(state['identity'],expected)
        if state['best_sha256'] is not None and sha(path.parent/'best.pt')!=state['best_sha256']:
            raise RuntimeError('best/last transaction incomplete; preserve both and audit; no hash bypass')
        assert state['epoch']==len(state['history'])==len(state['validation_history'])
        counts[arm]=state['epoch'];states[arm]=state
    target=recover_target(counts)
    identity=dict(training_contract_sha256=sha(RUN/'training_contract.json'),recovery_code_sha256=sha(__file__))
    contract=RUN/'recovery_contract.json'
    if contract.exists():assert load(contract)==identity
    else:dump(contract,identity)
    # last.pt是已完成轮次的权威状态；只修复可能未完成写入的JSON镜像，不改权重。
    for arm,state in states.items():
        dump(RUN/arm/'training/history.json',state['history']);dump(RUN/arm/'validation_class_history.json',state['validation_history'])
        dump(RUN/arm/'sample_counts.json',state['sample_counts'])
    while True:
        for arm in ARMS:
            if counts[arm]>=target:continue
            dump(RUN/'running_state.json',dict(status='running',arm=arm,target_epoch=target,recovery_used=True))
            env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8');env.pop('PYTHONPATH',None)
            with (RUN/arm/'training.log').open('a',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,'-X','utf8',str(RUN/'train_worker.py'),'--arm',arm,'--end-epoch',str(target)],
                    cwd=RUN.parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError('recovered worker failed: '+arm)
            counts[arm]=target
        histories={a:load(RUN/a/'training/history.json') for a in ARMS};decision=shared_stop(histories);dump(RUN/'shared_stop.json',decision)
        if decision['stop']:break
        target+=1
    for arm in ARMS:
        state=torch.load(RUN/arm/'training/last.pt',map_location='cpu',weights_only=False);best=RUN/arm/'training/best.pt'
        assert sha(best)==state['best_sha256']
        dump(RUN/arm/'execution.json',dict(status='completed',epochs=state['epoch'],seconds=state['seconds'],
            checkpoint=str(best),checkpoint_sha256=sha(best),sample_reads=sum(state['sample_counts'].values()),
            optimizer_new_at_epoch0=True,other_arm_learned_state_used=False,test_used_for_selection=False,**state['identity']))
    dump(RUN/'running_state.json',dict(status='completed',epochs_per_arm=target,shared_stop=decision,recovery_used=True,test_used_for_selection=False))


if __name__=='__main__':main()
