"""固定验证/测试来源的玉米颜色压力集；禁止迁入训练，也不用于选模。"""
from pathlib import Path
import sys,json,shutil
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runs/corn_color_preview_20261128'))
from build_preview import rgb_to_lab,recolor,fit224,sha,SAM,SAM2ImagePredictor,build_sam2,ndi

POINTS=[(153,108),(140,90),(165,80),(160,95),(108,80),(123,80),(175,102),(160,95),(160,92),(150,60),(147,80),(163,92)]
BOXES=[(110,65,195,150),(70,55,210,125),(90,40,235,128),(90,8,235,169),(45,0,175,160),(88,40,160,120),
       (140,75,210,135),(115,60,202,128),(130,50,195,120),(85,10,210,120),(105,30,195,120),(125,55,200,130)]
NEG={2:[(140,135)],3:[(165,140)],8:[(160,140)],9:[(165,145),(159,126)],10:[(145,143)],11:[(150,140)]}


def dump(p,j):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    torch.set_num_threads(4)
    rows=json.loads((RUN/'heldout_selected.json').read_text(encoding='utf-8'));output=[]
    predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_s.yaml',str(SAM/'sam2.1_hiera_small.pt'),device='cuda',apply_postprocessing=False))
    for i,r in enumerate(rows):
        p=Path(r['source']);before=sha(p)
        with Image.open(p) as im:rgb=np.array(ImageOps.exif_transpose(im).convert('RGB'),copy=True)
        h,w=rgb.shape[:2];scale=w/300.;point=np.array(POINTS[i],np.float32)*scale;box=np.array(BOXES[i],np.float32)*scale
        box[[0,2]]=np.clip(box[[0,2]],0,w);box[[1,3]]=np.clip(box[[1,3]],0,h)
        neg=[[3,3],[w-4,3],[3,h-4],[w-4,h-4]]+[(np.array(p)*scale).tolist() for p in NEG.get(i+1,[])]
        coords=np.vstack((point,neg)).astype(np.float32)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            predictor.set_image(rgb);masks,scores,_=predictor.predict(point_coords=coords,point_labels=np.array([1]+[0]*len(neg)),box=box,multimask_output=True)
        choices=[]
        for m,s in zip(masks,scores):
            cc,_=ndi.label(m);idx=cc[min(h-1,round(point[1])),min(w-1,round(point[0]))]
            if not idx:continue
            m=ndi.binary_fill_holes(cc==idx)
            if any(m[min(h-1,round(y)),min(w-1,round(x))] for x,y in neg):continue
            choices.append((float(s),m))
        if not choices:raise ValueError('no valid mask for '+r['stress_id'])
        _,mask=max(choices,key=lambda v:v[0]);ident=r['stress_id'];folder=RUN/'stress'/r['split'];folder.mkdir(parents=True,exist_ok=True)
        maskpath=folder/(ident+'_mask.png');Image.fromarray(mask.astype(np.uint8)*255).save(maskpath)
        ys,xs=np.where(mask);crop=[max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(w,int(xs.max())+21),min(h,int(ys.max())+21)]
        item={**r,'stress_only':True,'training_eligible':False,'mask':str(maskpath),'mask_sha256':sha(maskpath),'prompt_box':box.tolist(),'positive':point.tolist(),'negative':neg,'crop':crop,'source_sha256':before,'variants':[]}
        for name,factor in [('浅黄',.60),('偏白',.25)]:
            rgbout,stats=recolor(rgb,mask,factor);full=folder/(ident+'_'+name+'_full.png');Image.fromarray(rgbout).save(full)
            inp=folder/(ident+'_'+name+'_224.png');fit224(Image.fromarray(rgbout)).save(inp)
            item['variants'].append(dict(name=name,path=str(inp),sha256=sha(inp),full=str(full),full_sha256=sha(full),split=r['split'],family_id=r['family_id'],**stats))
        assert sha(p)==before
        output.append(item);dump(RUN/'stress_sources.json',output);print('STRESS',ident,flush=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for page in range(2):
        canvas=Image.new('RGB',(1200,1380),'white');draw=ImageDraw.Draw(canvas)
        for line,r in enumerate(output[page*6:(page+1)*6]):
            original=Image.open(r['source']).convert('RGB');mask=np.asarray(Image.open(r['mask']))>0;over=np.asarray(original).copy();over[mask&~ndi.binary_erosion(mask,iterations=3)]=[0,255,120]
            views=[('原色',original),('轮廓',Image.fromarray(over))]+[(v['name'],Image.open(v['full']).convert('RGB')) for v in r['variants']]
            for col,(name,im) in enumerate(views):
                tile=ImageOps.pad(im.crop(r['crop']),(300,192),method=Image.Resampling.BILINEAR,color='white');canvas.paste(tile,(300*col,230*line));draw.text((300*col+5,230*line+198),r['stress_id']+' '+name,font=font,fill='black')
        canvas.save(RUN/f'stress_review_{page+1}.jpg',quality=94)
    dump(RUN/'stress_build.json',dict(status='generated_pending_assistant_review',validation_sources=6,test_sources=6,validation_variants=12,test_variants=12,training_eligible_count=0))


if __name__=='__main__':main()
