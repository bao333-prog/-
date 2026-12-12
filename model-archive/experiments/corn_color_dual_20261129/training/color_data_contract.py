"""本轮私有的数据契约：来源决定集合，新增视图不能增加某来源家族总权重。"""
from collections import Counter,defaultdict
import math


def color_checkpoint_eligible(color_paths,counts):
    """增强候选必须已经实际读取全部新色彩视图，不能只凭清单存在就算用过。"""
    return bool(color_paths) and all(counts.get(p,0)>0 for p in color_paths)


def assert_no_eval_sources(training_rows,evaluation_rows):
    families={r['family_id'] for r in evaluation_rows}
    sessions={r.get('source_session') for r in evaluation_rows if r.get('source_session')}
    paths={r.get('source') for r in evaluation_rows if r.get('source')}
    for row in training_rows:
        if row.get('split')!='train' or row['family_id'] in families:
            raise ValueError('held-out or non-train family in training')
        if row.get('source_session') and row['source_session'] in sessions:
            raise ValueError('known evaluation session in training')
        if row.get('source') in paths:
            raise ValueError('evaluation source path in training')


def add_color_views(rows,weights,variants,*,share=.3):
    if len(rows)!=len(weights) or not rows or not 0<share<1:
        raise ValueError('invalid rows, weights or color share')
    if any(r['split']!='train' for r in rows) or any(not math.isfinite(w) or w<=0 for w in weights):
        raise ValueError('base data must be positive-weight training views')
    mass=defaultdict(float);labels=defaultdict(set);paths={r['actual_input'] for r in rows}
    for row,w in zip(rows,weights):mass[row['family_id']]+=w;labels[row['family_id']].add(row['label'])
    count=Counter()
    for row in variants:
        if row.get('split')!='train' or row.get('label')!='玉米' or labels[row['family_id']]!={'玉米'}:
            raise ValueError('corn color view must inherit a known corn training family')
        if row['actual_input'] in paths:raise ValueError('duplicate input path')
        paths.add(row['actual_input']);count[row['family_id']]+=1
    new_weights=[w*(1-share if row['family_id'] in count else 1.) for row,w in zip(rows,weights)]
    new_weights += [mass[row['family_id']]*share/count[row['family_id']] for row in variants]
    combined=[dict(r) for r in rows]+[dict(r) for r in variants]
    observed=defaultdict(float)
    for row,w in zip(combined,new_weights):observed[row['family_id']]+=w
    if set(observed)!=set(mass) or any(not math.isclose(observed[k],v,rel_tol=1e-12,abs_tol=1e-15) for k,v in mass.items()):
        raise AssertionError('family sampling mass changed')
    return combined,new_weights
