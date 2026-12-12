"""全部六组完成并锁定后统一评分；原验证、原测试、现场图分开，不重新选模。"""
from pathlib import Path
import argparse,hashlib,math,sys
import numpy as np
from PIL import Image
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
sys.path[:0]=[str(RUN/'source_snapshot'),str(RUN)]
from train_worker import load,dump
from pair_contract import sha,TARGETS
from train_worker import set_runtime
from oven_food.model import build_model
from oven_food.augment import prepare_image

CACHE={}


def tensor(path):
    if path not in CACHE:
        with Image.open(path) as im:prepared=prepare_image(im,image_size=224,resize_mode='letterbox')
        pixels=(np.asarray(prepared,dtype=np.float32)/255.-np.asarray([.485,.456,.406],np.float32))/np.asarray([.229,.224,.225],np.float32)
        CACHE[path]=torch.from_numpy(pixels.transpose(2,0,1).copy())
    return CACHE[path]


def create(payload,device):
    model=build_model(payload['model_name'],num_classes=14,pretrained=False)
    model.load_state_dict(payload['model_state'],strict=True)
    return model.to(device).eval()


def evaluate(model,rows,names):
    matrix=np.zeros((14,14),np.int64);predictions=[];loss_sum=0.
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            batch=rows[start:start+32]
            x=torch.stack([tensor(r['actual_input']) for r in batch]).cuda()
            y=torch.tensor([names.index(r['label']) for r in batch],device='cuda')
            logits=model(x);assert torch.isfinite(logits).all()
            loss_sum+=float(torch.nn.functional.cross_entropy(logits,y,reduction='sum'))
            probabilities=logits.softmax(1).cpu();indices=logits.argmax(1).cpu().tolist()
            for row,index,p in zip(batch,indices,probabilities):
                actual=names.index(row['label']);matrix[actual,index]+=1
                score,ids=p.topk(3)
                predictions.append(dict(source=row.get('source',row['actual_input']),actual_input=row['actual_input'],
                    family_id=row.get('family_id'),true_label=row['label'],predicted_label=names[index],confidence=float(p[index]),
                    true_label_probability=float(p[actual]),top3=[dict(label=names[int(i)],probability=float(s)) for i,s in zip(ids,score)]))
    per={}
    for i,name in enumerate(names):
        total=int(matrix[i].sum());correct=int(matrix[i,i])
        per[name]=dict(correct=correct,total=total,accuracy=correct/total if total else None,
            misclassified_as={names[j]:int(matrix[i,j]) for j in range(14) if j!=i and matrix[i,j]})
    rated=[(name,per[name]) for name in names if per[name]['total']]
    targets=[per[name] for name in TARGETS if per[name]['total']]
    return dict(correct=int(matrix.trace()),total=len(rows),accuracy=int(matrix.trace())/len(rows),loss=loss_sum/len(rows),
        class_names=names,per_class=per,confusion_matrix=matrix.tolist(),predictions=predictions,
        macro_accuracy=sum(v['accuracy'] for _,v in rated)/len(rated),
        target_three_macro_accuracy=sum(v['accuracy'] for v in targets)/len(targets) if targets else None,
        worst_three=[dict(label=name,**v) for name,v in sorted(rated,key=lambda x:(x[1]['accuracy'],names.index(x[0])))[:3]])

