"""共用分割素材、六组配置及固定读取计划；没有训练入口，不会自动开训。"""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib,html,json,os,random,re,shutil,sys
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from pair_contract import TARGETS,verify_candidate,assert_isolated,apply_food_mask,sha,manifest_session
from ratio_sampler import build_sampling_plan,validate_sampling_plan

ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
OUT=ROOT/'outputs/三类分割占比预览_双224_20261201'
BASE=ROOT/'runs/asparagus_half_20261126_172248'
GEO=ROOT/'runs/geometry_upgrade_20261128_092947'
PARENTS={
 'half_asparagus':(BASE/'training/best.pt','e2e6c3199fba10dc3ab52df6159f7043b9f05b529aa1009dc5ba1856d7102460'),
 'A224':(GEO/'A224/training/best_raw.pt','f3084bc947d30ed8c68e7cfaa443c7ec0a77c94db265322d2ff35f0115fd8ed3')}


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def pixel_sha(image):return hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()
def copy_exact(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    if sha(source)!=sha(target):raise ValueError('copy differs: '+str(target))


def preview_tags(row):
    """层位/锡纸标签仅用于选代表图，文件名推断不充当新增标注。"""
    name=Path(row['source']).stem.lower();tokens=set(re.split(r'[_\-\s]+',name))
    layer=next((v for k,v in [('high','上'),('mid','中'),('middle','中'),('low','下')] if k in tokens),'未从文件名确定')
    foil='有锡纸' if tokens&{'yes','have'} else ('无锡纸' if tokens&{'no','none','without'} else '未从文件名确定')
    return layer,foil


def select_previews(pairs):
    chosen=[]
    for label in TARGETS:
        remaining=sorted([p for p in pairs if p['label']==label],key=lambda p:p['family_id'])
        random.Random(42).shuffle(remaining);seen=set()
        for _ in range(8):
            def features(p):return {('group',p.get('sampling_group')),('era',p.get('era')),
                ('layer',preview_tags(p)[0]),('foil',preview_tags(p)[1]),('combination',preview_tags(p))}
            best=max(remaining,key=lambda p:len(features(p)-seen));seen.update(features(best))
            chosen.append(best);remaining.remove(best)
    return chosen


def build_preview_pages(pairs,selected):
    fontpath='C:/Windows/Fonts/msyh.ttc'
    font=ImageFont.truetype(fontpath,20);small=ImageFont.truetype(fontpath,16)
    sheets=[]
    for label in TARGETS:
        group=[r for r in selected if r['label']==label]
        for page in range(2):
            canvas=Image.new('RGB',(850,1160),'#eef2f5');draw=ImageDraw.Draw(canvas)
            draw.text((20,12),f'{label}：原图 / 掩码去背景（{page+1}/2）',font=font,fill='black')
            for line,row in enumerate(group[page*4:page*4+4]):
                y=55+line*275;tag=' / '.join(preview_tags(row))
                draw.text((20,y),f'{row["family_id"][:12]}  {tag}',font=small,fill='black')
                for col,key in enumerate(['original_copy','masked_full']):
                    with Image.open(row[key]) as im:thumb=ImageOps.pad(im.convert('RGB'),(395,223),color='white')
                    canvas.paste(thumb,(20+col*420,y+27))
            path=OUT/f'{label}_预览_{page+1}.jpg';canvas.save(path,quality=94);sheets.append(str(path))

    def href(path):return html.escape(os.path.relpath(path,OUT).replace('\\','/'),quote=True)
    def page(rows,title):
        cards=[]
        for row in rows:
            titletext=f'{row["label"]} · {row["family_id"][:12]} · 文件名推断：'+ '/'.join(preview_tags(row))
            cells=[]
            for key,caption in [('original_copy','原始画布'),('masked_full','去背景画布'),('original224','原图224输入'),('masked224','分割224输入')]:
                link=href(row[key]);cells.append(f'<figure><a href="{link}" target="_blank"><img loading="lazy" src="{link}"></a><figcaption>{caption}</figcaption></figure>')
            cards.append(f'<article data-label="{html.escape(row["label"])}"><h3>{html.escape(titletext)}</h3><div class="grid">'+''.join(cells)+'</div></article>')
        return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title><style>body{font:16px system-ui;margin:25px;background:#f1f4f6;color:#17202a}article{background:white;padding:16px;margin:18px 0;border-radius:10px}h3{font-size:17px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;background:white}figcaption{padding:7px}a,button{padding:5px}header{position:sticky;top:0;background:#f1f4f6;padding:8px}</style><header><h1>'+title+'</h1><p>两套父模型共用本批素材。只改背景，食材原色、尺度与位置保留。尚未正式训练；请先浏览。点击图片看原尺寸。</p><a href="index.html">24组代表样本</a><a href="全部892组.html">全部892组</a><p><button onclick="f(\'全部\')">全部</button>'+''.join(f'<button onclick="f(\'{x}\')">{x}</button>' for x in TARGETS)+'</p></header>'+''.join(cards)+'<script>function f(x){document.querySelectorAll("article").forEach(e=>e.hidden=x!=="全部"&&e.dataset.label!==x)}</script></html>'
    (OUT/'index.html').write_text(page(selected,'三类食材24组分割对照预览'),encoding='utf-8')
    (OUT/'全部892组.html').write_text(page(pairs,'全部892组可配对来源'),encoding='utf-8')
    dump(OUT/'24组预览清单.json',selected)
    return sheets


def main():
    if (RUN/'preparation.json').exists():raise RuntimeError('本轮已准备过；禁止覆盖已有清单')
    OUT.mkdir(parents=True,exist_ok=True)
    snapshot=RUN/'source_snapshot'
    if not snapshot.exists():shutil.copytree(BASE/'source_snapshot',snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    sys.path.insert(0,str(snapshot))
    from oven_food.augment import prepare_image
    from oven_food.manifest import ManifestRecord,write_manifest,validate_manifest
    from oven_food.model import build_model
    import torch
    torch.set_num_threads(4)
    base_rows=load(BASE/'training_integrated.json');base_weights=load(BASE/'sampling_weights.json')
    a_rows=load(GEO/'A224/training.json')
    signature=lambda rows:Counter((r['label'],r['family_id'],r['kind']) for r in rows)
    assert len(base_rows)==7696 and signature(base_rows)==signature(a_rows)
    names=load(BASE/'official_class_names.json');val=load(BASE/'validation_base.json');test=load(BASE/'test_base.json')
    fields=load(ROOT/'runs/corn_color_dual_20261129/field_images.json')
    resolutions=load(RUN/'field_resolution.json') if (RUN/'field_resolution.json').exists() else {}
    available_fields=[];missing_fields=[]
    for field in fields:
        path=Path(field['source'])
        if not path.exists() and field['source'] in resolutions:path=Path(resolutions[field['source']])
        if path.exists():
            assert sha(path)==field['sha256'],'field substitute is not byte-identical'
            stable=RUN/'field_images'/Path(field['source']).name;copy_exact(path,stable)
            available_fields.append(dict(field,historical_source=field['source'],source=str(stable),recovered_from=str(path)))
        else:missing_fields.append(dict(field,status='historical_temporary_file_missing',required_for_training=False))
    dump(RUN/'field_images_available.json',available_fields)
    dump(RUN/'missing_optional_field_images.json',missing_fields)
    eval_rows=val+test+[dict(label=f['label'],source=f['source'],raw_sha256=f['sha256'],split='field') for f in fields]
    assert_isolated(base_rows,eval_rows)
    originals={r['family_id']:r for r in base_rows if r['kind']=='original'}
    annotations=load(ROOT/'runs/integrated_food_20261126_115154/effective_annotation_sources.json')
    accepted=[a for a in annotations if a['label'] in TARGETS and a['mask_usage']=='full_food_only']
    assert Counter(a['label'] for a in accepted)==dict(薯条=474,鸡翅=235,香肠=183)
    parent_meta={}
    for parent,(path,expected) in PARENTS.items():
        assert sha(path)==expected
        cp=torch.load(path,map_location='cpu',weights_only=True)
        assert cp['image_size']==224 and cp['class_names']==names and cp['preprocessing']['resize_mode']=='letterbox'
        model=build_model(cp['model_name'],num_classes=14,pretrained=False);model.load_state_dict(cp['model_state'],strict=True)
        assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
        parent_meta[parent]=dict(path=str(path),sha256=expected,checkpoint_epoch=cp['epoch'],image_size=224,class_names=names,strict_cpu_load=True)
        del cp,model

    def process(annotation):
        original=originals[annotation['source_sha256']]
        # 上方已对完整base_rows检查所有held-out来源，这里不重复构造相同路径索引。
        verify_candidate(annotation,original,[])
        folder=OUT/'素材'/original['label']/original['family_id'][:16]
        source=Path(original['source']);copied=folder/('原图'+source.suffix.lower());maskcopy=folder/'掩码.png'
        copy_exact(source,copied);copy_exact(Path(annotation['mask_path']),maskcopy)
        full=folder/'分割白底.png';orig224=folder/'原图224.png';masked224=folder/'分割224.png'
        with Image.open(copied) as im,Image.open(maskcopy) as mask:
            rgb=ImageOps.exif_transpose(im).convert('RGB');result=apply_food_mask(rgb,mask)
            result.save(full);input_original=prepare_image(rgb,image_size=224,resize_mode='letterbox')
            input_masked=prepare_image(result,image_size=224,resize_mode='letterbox')
            input_original.save(orig224);input_masked.save(masked224)
            with Image.open(original['actual_input']) as old:
                assert np.array_equal(np.asarray(old.convert('RGB')),np.asarray(input_original)),'paired original preprocessing changed'
        return dict(family_id=original['family_id'],label=original['label'],split='train',source=str(source),
            source_session=original.get('source_session'),sampling_group=original.get('sampling_group'),era=original.get('era'),
            source_sha256=sha(source),original_copy=str(copied),original_copy_sha256=sha(copied),
            original224=str(orig224),original224_sha256=sha(orig224),mask_copy=str(maskcopy),mask_copy_sha256=sha(maskcopy),
            source_mask=annotation['mask_path'],source_mask_sha256=annotation['current_mask_sha256'],
            masked_full=str(full),masked_full_sha256=sha(full),masked224=str(masked224),masked224_sha256=sha(masked224),
            masked224_pixel_sha256=pixel_sha(input_masked),mask_usage='full_food_only',mask_status='verified',
            same_canvas_food_rgb_and_position_preserved=True,original224_matches_parent_input=True)

    # 每个工作线程只处理独立来源；原图先逐字节复制，再生成派生图。
    if (RUN/'pair_manifest.json').exists():
        # 仅恢复已完成的派生素材，来源、核验证据与每一输出指纹必须仍匹配。
        pairs=load(RUN/'pair_manifest.json')
        assert {p['family_id'] for p in pairs}=={a['source_sha256'] for a in accepted}
        for annotation in accepted:verify_candidate(annotation,originals[annotation['source_sha256']],[])
        for pair in pairs:
            for key in ['original_copy','original224','mask_copy','masked_full','masked224']:
                assert sha(pair[key])==pair[key+'_sha256'],pair[key]
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:pairs=list(pool.map(process,accepted))
    pairs.sort(key=lambda p:(p['label'],p['family_id']))
    dump(RUN/'pair_manifest.json',pairs);dump(OUT/'分割素材清单.json',pairs)
    selected=select_previews(pairs);sheets=build_preview_pages(pairs,selected)
    family_mass=defaultdict(float)
    for row,weight in zip(base_rows,base_weights):family_mass[row['family_id']]+=weight
    rows=[];weights=[]
    for row,weight in zip(base_rows,base_weights):
        if row['label'] in TARGETS and row['kind']!='original':continue
        rows.append(dict(row));weights.append(family_mass[row['family_id']] if row['label'] in TARGETS else weight)
    for pair in pairs:
        original=originals[pair['family_id']]
        rows.append(dict(original,kind='food_masked',actual_input=pair['masked224'],input_sha256=pair['masked224_sha256'],
            prepared_sha256=pair['masked224_sha256'],prepared_pixel_sha256=pair['masked224_pixel_sha256'],
            parent_source_sha256=pair['family_id'],mask_path=pair['mask_copy'],mask_sha256=pair['mask_copy_sha256']))
        weights.append(0.)
    assert len(rows)==7588 and len({r['family_id'] for r in rows})==5590
    assert_isolated(rows,eval_rows)
    for name,value in [('training.json',rows),('sampling_weights.json',weights),('validation_original.json',val),
                       ('test_original.json',test),('field_images.json',fields),('class_names.json',names),('parent_metadata.json',parent_meta)]:dump(RUN/name,value)
    records=[ManifestRecord(image_path=r['actual_input'],food_label=r['label'],environment=r['environment'],
        session_id=manifest_session(r),camera_position='fixed_oven_camera',lighting_condition='fixed',
        steam_level='none',occlusion_level='none',split=r['split']) for r in rows+val]
    validate_manifest(records,check_files=True);write_manifest(RUN/'train_validation.csv',records)
    plan=build_sampling_plan(rows,weights,pairs,seed=42,max_epochs=60)
    audit=validate_sampling_plan(plan,rows,pairs)
    assert max(audit['all_masks_seen_by_epoch'].values())<=4
    np.savez_compressed(RUN/'sampling_plan.npz',**{f'S{r}':indices for r,indices in plan.items()})
    dump(RUN/'sampling_plan.json',dict(**audit,indices_file=str(RUN/'sampling_plan.npz'),indices_sha256=sha(RUN/'sampling_plan.npz')))
    configs={}
    for parent,(path,digest) in PARENTS.items():
        for ratio in (30,50,70):
            arm=parent+f'_S{ratio}';folder=RUN/arm
            cfg=load(BASE/'train_config.json')
            cfg.update(experiment_name=arm,manifest=str(RUN/'train_validation.csv'),output_dir=str(folder/'training'),
                checkpoint=str(path),augmentation='oven_geometry',image_size=224,learning_rate=.00005,
                batch_size=32,num_workers=0,seed=42,epochs=20,target_fraction=None)
            dump(folder/'config.json',cfg)
            protocol=dict(parent=parent,parent_sha256=digest,ratio=ratio,reads_per_class_epoch=400,
                target_masked_reads_epoch=ratio*4,target_original_reads_epoch=400-ratio*4,paired_family_reads_epoch=300,
                common_sampling_plan=str(RUN/'sampling_plan.npz'),sampling_key=f'S{ratio}',
                actual_ratio_requires_custom_sampler=True,optimizer_new=True,shared_stop_across_six=True,
                image_size=224,augmentation='oven_geometry',training_started=False,
                allowed_to_train=False,pending='user_preview_review_and_training_worker_preflight')
            dump(folder/'protocol.json',protocol);configs[arm]=dict(config=str(folder/'config.json'),protocol=str(folder/'protocol.json'))
    # 保护源数据、旧模型、所有实际输入与评测清单，训练前仍要重新核对。
    protected=set()
    for r in rows+val+test:
        for key in ['source','actual_input']:
            if r.get(key):protected.add(r[key])
    for a in accepted:
        protected.update([a['source_path'],a['mask_path']]);protected.update(e['path'] for e in a['mask_evidence'])
    protected.update(str(v[0]) for v in PARENTS.values());protected.update(f['source'] for f in available_fields)
    protected.update([str(BASE/'training_integrated.json'),str(BASE/'sampling_weights.json'),str(GEO/'A224/training.json'),
        str(BASE/'validation_base.json'),str(BASE/'test_base.json')])
    with ThreadPoolExecutor(max_workers=6) as pool:digests=dict(zip(sorted(protected),pool.map(sha,sorted(protected))))
    dump(RUN/'source_fingerprints.json',digests)
    code={str(p):sha(p) for p in [*RUN.glob('*.py'),*snapshot.rglob('*.py')]}
    for arm in configs:
        for file in ['config.json','protocol.json']:code[str(RUN/arm/file)]=sha(RUN/arm/file)
    dump(RUN/'prepared_code_fingerprints.json',code)
    result=dict(status='prepared_pending_user_preview',parents=parent_meta,arms=configs,
        accepted_mask_sources=dict(Counter(p['label'] for p in pairs)),total_masked_sources=892,
        train_views=len(rows),source_families=5590,validation_original=193,test_original=167,
        preview_source_pairs=24,preview_sheets=sheets,source_fingerprints=len(digests),
        plan_verified=True,all_masked_seen_by_epoch=audit['all_masks_seen_by_epoch'],input_size=224,
        user_preview_approved=False,training_started=False,new_models_created=False,
        available_field_images=len(available_fields),missing_optional_field_images=len(missing_fields),
        next_step='user browses preview, then implement/freeze six-arm training worker and run GPU preflight')
    dump(RUN/'preparation.json',result);dump(OUT/'准备与核对.json',result)
    (OUT/'使用说明.txt').write_text('两套父模型共六组：半截芦笋224与原始A224，各自S30/S50/S70。\n打开index.html浏览24组代表样本；全部892组.html可查看全部配对素材。\n分割白底保持原画布、食材位置、尺度及原色，224图是模型将读入的视图。没有重新训练SAM。\n本轮只完成素材与配置准备，尚未训练、没有新模型或新准确率。按约定，先供用户浏览确认形式。\n完整执行目录：'+str(RUN)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['parents','arms','preview_sheets']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
