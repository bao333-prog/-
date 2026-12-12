"""本次补充训练的固定采样；旧三类分割配额与其他类别顺序保持原样。"""
from collections import defaultdict
import numpy as np
from pair_contract import assert_isolated,sha

def eligible(required_paths, counts):
    return all(counts.get(p,0)>0 for p in required_paths)

def build_plan(base,old,new,seed=42):
    """每个新增类别400次里替换200次；按层位等额且组内循环确保全覆盖。"""
    result=np.array(base,copy=True)
    groups=defaultdict(lambda:defaultdict(list))
    for index,row in enumerate(new,start=len(old)):
        groups[row['label']][row['sampling_group']].append(index)
    rng=np.random.default_rng(seed)
    for label in sorted(groups):
        pools={g:np.array(v) for g,v in sorted(groups[label].items())}
        keys=list(pools);order={g:rng.permutation(v) for g,v in pools.items()};cursor={g:0 for g in keys}
        for epoch,indices in enumerate(base):
            positions=np.array([p for p,i in enumerate(indices) if old[int(i)]['label']==label])
            if len(positions)!=400:raise ValueError('expected 400 old reads per affected class')
            selected=rng.choice(positions,size=200,replace=False)
            chosen=[]
            for step in range(200):
                g=keys[(epoch+step)%len(keys)]
                if cursor[g]==len(order[g]):order[g]=rng.permutation(pools[g]);cursor[g]=0
                chosen.append(order[g][cursor[g]]);cursor[g]+=1
            rng.shuffle(chosen)
            result[epoch,selected]=chosen
    return result
