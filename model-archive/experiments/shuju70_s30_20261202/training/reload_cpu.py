"""独立进程使用实际交付的预测代码严格加载并输出3张现场图概率。"""
from pathlib import Path
import sys,json
import torch
RUN=Path(__file__).resolve().parent
def main():
    directory=Path(sys.argv[1]);sys.path.insert(0,str(directory))
    import predict
    torch.set_num_threads(4)
    model,payload=predict.load_predictor(directory/'model.pt',device='cpu')
    assert payload['image_size']==224 and payload['variant']=='raw'
    items=json.loads((RUN/'field_images_available.json').read_text(encoding='utf-8'));results=[]
    with torch.inference_mode():
        for row in items:
            x=predict.prepare_tensor(row['source'],payload)[None];z=model(x);assert torch.isfinite(z).all()
            probabilities=z.softmax(1)[0].tolist();index=max(range(14),key=probabilities.__getitem__)
            results.append(dict(label=payload['class_names'][index],probabilities=probabilities))
    (RUN/'fresh_process_cpu.json').write_text(json.dumps(dict(status='passed',class_names=payload['class_names'],image_size=224,predictions=results),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
