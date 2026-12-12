"""按同一轮数训练六组，任一失败即停止整套实验；不访问测试评分。"""
from pathlib import Path
import os,subprocess,sys,time
from training_control import ARMS,RUN,load,dump,shared_stop


def main():
    started=time.perf_counter();target=20
    while True:
        for arm in ARMS:
            history=RUN/arm/'training/history.json'
            completed=len(load(history)) if history.exists() else 0
            if completed>=target:continue
            dump(RUN/'running_state.json',dict(status='running',arm=arm,target_epoch=target,completed_arm_epochs=completed))
            env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8');env.pop('PYTHONPATH',None)
            with (RUN/arm/'training.log').open('a',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,'-X','utf8',str(RUN/'train_worker.py'),'--arm',arm,'--end-epoch',str(target)],
                    cwd=RUN.parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                dump(RUN/'running_state.json',dict(status='failed',arm=arm,returncode=result.returncode))
                raise RuntimeError('worker failed; see '+str(RUN/arm/'training.log'))
            print(arm,'completed',target,'epochs',flush=True)
        histories={arm:load(RUN/arm/'training/history.json') for arm in ARMS}
        decision=shared_stop(histories);dump(RUN/'shared_stop.json',decision)
        if decision['stop']:break
        target+=1
    for arm in ARMS:
        path=RUN/arm/'execution.json';execution=load(path);execution['status']='completed';dump(path,execution)
    dump(RUN/'running_state.json',dict(status='completed',epochs_per_arm=target,seconds_this_controller=time.perf_counter()-started,
        shared_stop=decision,test_used_for_selection=False))
    print('SIX_GROUPS_TRAINING_COMPLETED',target,flush=True)


if __name__=='__main__':main()
