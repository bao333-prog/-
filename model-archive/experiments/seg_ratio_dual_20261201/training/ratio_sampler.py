"""预先生成三种比例的实际读取索引；六组共用，运行时不得额外插入覆盖读数。"""
from collections import defaultdict
import hashlib
import random
import numpy as np
from pair_contract import TARGETS

RATIOS=(30,50,70)


def checkpoint_eligible(mask_paths,counts):
    return bool(mask_paths) and all(counts.get(path,0)>0 for path in mask_paths)


def build_sampling_plan(rows,weights,pairs,seed=42,max_epochs=60):
    if len(rows)!=len(weights) or max_epochs<1:raise ValueError('invalid plan input')
    labels=sorted({r['label'] for r in rows});groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['label']].append(i)
    paired={p['family_id'] for p in pairs}
    originals={r['family_id']:i for i,r in enumerate(rows) if r['label'] in TARGETS and r['kind']=='original'}
    masks={r['family_id']:i for i,r in enumerate(rows) if r['kind']=='food_masked'}
    if set(masks)!=paired:raise ValueError('mask indices differ from accepted pairs')
    cycles={}
    for label in TARGETS:
        ids=sorted(f for f in paired if rows[originals[f]]['label']==label)
        if not ids:raise ValueError('missing paired class')
        random.Random(seed+1009*(labels.index(label)+1)).shuffle(ids);cycles[label]=ids
    result={r:[] for r in RATIOS}
    for epoch in range(max_epochs):
        slots=[]
        for label in labels:
            rng=random.Random(seed+1000003*epoch+7919*(labels.index(label)+1))
            if label not in TARGETS:
                population=groups[label]
                chosen=rng.choices(population,weights=[weights[i] for i in population],k=400)
                slots.extend((i,None,None) for i in chosen)
                continue
            cycle=cycles[label]
            # S30共有的120个分割槽按家族轮换；最迟第4轮覆盖474个最大来源池。
            first=[cycle[(120*epoch+j)%len(cycle)] for j in range(120)]
            rest=rng.choices(cycle,weights=[weights[originals[f]] for f in cycle],k=180)
            only=[i for i in groups[label] if rows[i]['kind']=='original' and rows[i]['family_id'] not in paired]
            if not only:raise ValueError('missing original-only class pool')
            for pos,family in enumerate(first+rest):slots.append((originals[family],masks[family],pos))
            slots.extend((i,None,None) for i in rng.choices(only,weights=[weights[i] for i in only],k=100))
        random.Random(seed+32452843*(epoch+1)).shuffle(slots)
        for ratio in RATIOS:
            result[ratio].append([mask if mask is not None and pos<ratio*4 else original for original,mask,pos in slots])
    return {r:np.asarray(v,dtype=np.int32) for r,v in result.items()}


def validate_sampling_plan(plan,rows,pairs):
    def require(ok,message):
        if not ok:raise ValueError(message)
    require(set(plan)==set(RATIOS),'three ratios required')
    labels=sorted({r['label'] for r in rows});families=sorted({r['family_id'] for r in rows})
    family_map={f:i for i,f in enumerate(families)}
    family_codes=np.asarray([family_map[r['family_id']] for r in rows],dtype=np.int32)
    label_codes=np.asarray([labels.index(r['label']) for r in rows],dtype=np.int32)
    is_mask=np.asarray([r['kind']=='food_masked' for r in rows])
    paired={p['family_id'] for p in pairs};is_pair=np.asarray([r['family_id'] in paired for r in rows])
    all_masks={i for i,r in enumerate(rows) if r['kind']=='food_masked'}
    seen={r:set() for r in RATIOS};covered={};epochs=plan[30].shape[0];signatures=[]
    for ratio in RATIOS:require(plan[ratio].shape==(epochs,400*len(labels)),'extra/missing reads')
    for epoch in range(epochs):
        reference=plan[30][epoch]
        signatures.append(hashlib.sha256(family_codes[reference].tobytes()).hexdigest())
        for ratio in RATIOS:
            indices=plan[ratio][epoch]
            require(bool(((indices>=0)&(indices<len(rows))).all()),'invalid row index')
            require(np.array_equal(family_codes[indices],family_codes[reference]),'source order differs')
            for label in labels:
                current=indices[label_codes[indices]==labels.index(label)]
                require(len(current)==400,'class quota differs')
                expected=ratio*4 if label in TARGETS else 0
                require(int(is_mask[current].sum())==expected,'wrong actual ratio')
                if label in TARGETS:require(int(is_pair[current].sum())==300,'paired source quota differs')
                else:
                    positions=label_codes[indices]==labels.index(label)
                    require(np.array_equal(indices[positions],reference[positions]),'other-class views differ')
            seen[ratio].update(int(i) for i in indices if is_mask[int(i)])
            if ratio not in covered and all_masks.issubset(seen[ratio]):covered[ratio]=epoch+1
    require(set(covered)==set(RATIOS),'some new masks never read')
    return dict(ratios_exact=True,source_order_identical=True,other_classes_identical=True,
        epochs=epochs,reads_per_epoch=400*len(labels),class_quota=400,paired_source_quota=300,
        all_mask_views=len(all_masks),all_masks_seen_by_epoch=covered,source_order_sha256_by_epoch=signatures)
