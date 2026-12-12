"""六组共享停止规则和断点身份检查；只依据原始验证数据。"""
from pathlib import Path
import json,os
import numpy as np

RUN=Path(__file__).resolve().parent
ARMS=tuple(f'{parent}_S{ratio}' for parent in ('half_asparagus','A224') for ratio in (30,50,70))


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def shared_stop(histories):
    if set(histories)!=set(ARMS):raise ValueError('all six histories required')
    lengths={len(v) for v in histories.values()}
    if len(lengths)!=1:raise ValueError('unequal epoch budgets')
    n=lengths.pop()
    if n<20:return dict(stop=False,epoch=n,reason='minimum20')
    if n>=60:return dict(stop=True,epoch=n,reason='maximum60_not_proof_of_turning_point')
    scores={a:[float(r['validation_accuracy']) for r in h] for a,h in histories.items()}
    if n==20:
        rising=[a for a,s in scores.items() if s[-1]>s[-3] and s[-1]>=s[-2]]
        return dict(stop=not rising,epoch=n,reason='extend_all_if_any_rising' if rising else 'validation_plateau',rising_arms=rising)
    waited={}
    for arm,s in scores.items():
        highs=[i for i,value in enumerate(s) if i==0 or value>max(s[:i])]
        waited[arm]=n-1-max(19,highs[-1])
    stop=all(v>=3 for v in waited.values())
    return dict(stop=stop,epoch=n,reason='all_no_new_validation_high3' if stop else 'observe_all',epochs_since_new_high=waited)


def assert_resume_identity(actual,expected):
    if any(actual.get(key)!=value for key,value in expected.items()):raise ValueError('checkpoint arm/parent/input/code identity mismatch')


def assert_actual_indices(actual,expected):
    if not np.array_equal(np.asarray(actual,dtype=np.int64),np.asarray(expected,dtype=np.int64)):
        raise ValueError('actual training reads differ from frozen schedule')
