"""把锁定后的评测写成可浏览报告和独立预测包；不改权重、不重新选模。"""
from pathlib import Path
import csv,html,json,os,shutil,zipfile
from train_worker import RUN,ROOT,load,dump
from pair_contract import sha
OUT=ROOT/'outputs/半截芦笋224_S30_定向补强280_20261202'

def score(x):return f"{x['correct']}/{x['total']}（{100*x['accuracy']:.2f}%）" if x['total'] else '缺数据'
def confused(x):return '、'.join(f'{k} {v}张' for k,v in x['misclassified_as'].items()) or '无误判'

def main():
    final=load(RUN/'final_evaluation.json');assert final['status']=='completed'
    OUT.mkdir(exist_ok=True);results=final['results'];names=load(RUN/'class_names.json');selected=final['selected']
    protocol=load(RUN/'protocol.json');ex=load(RUN/'execution.json');history=load(RUN/'training/history.json')
    assert len(history)==20 and ex['epochs']==20 and protocol['new_images']==280
    dump(OUT/'完整评测结果.json',final)
    p=results['parent']['cohorts'];n=results['supplemented']['cohorts']
    delta=(n['test_original']['accuracy']-p['test_original']['accuracy'])*100
    lines=['# 半截芦笋224_S30：280张定向补强训练','',
        f"已使用RTX 5060 GPU完成20轮，最佳模型为第{selected['epoch']}轮。原测试：父版{score(p['test_original'])}，新版{score(n['test_original'])}，变化{delta:+.2f}个百分点。",
        '', '新训练图来自用户已浏览的定向补强筛选：芦笋、南瓜、三文鱼、培根各70张；每类高24、中23、低23。只加入这280张，未选303张不加入。原始图片和旧权重不覆盖。',
        '', '## 数据与训练', '',
        '继承半截芦笋224_S30最佳权重（624d7d…），新建优化器和调度器，全模型微调。共7868条候选训练视图：旧7588条+新280条，不等于7868个独立实物。新数据为单会话连续照片，筛选减少冗余，但同状态相关性仍存在。',
        '', '每轮14类各400次读取，共5600次。四个补强类别每类200次新图+200次旧回放，新增图按高中低组轮流、组内循环；其他10类读取序列沿用旧S30。薯条、鸡翅、香肠仍各120次分割图+280次整图，分割占30%。',
        '', '输入224、EXIF矫正、RGB、纯白letterbox、ImageNet归一化。仅oven_geometry：水平翻转50%、整图缩放0.95～1.0、旋转±6°；保留整图、不新增光照或色彩扰动。GPU，CPU4线程，batch32/workers0，seed42；AdamW，分类头5e-5、骨干1e-5，weight decay1e-4、label smoothing0.05、余弦20轮。无EMA、无单独BN重估。',
        '', '20轮后停止，未自动延长。全部892张分割视图和280张新图均实际读过后，才允许按原193张验证图选模：整体准确率优先，同分较低loss。测试和现场图未用于选模。',
        '', '## 整体对照','', '| 集合 | 父版 | 新版 |','|---|---|---|']
    for cohort,title in [('validation_original','原验证'),('test_original','原测试'),('field_three','既有现场3图'),('new_training_fit','新280张训练拟合（非独立评测）')]:
        lines.append(f'| {title} | {score(p[cohort])} | {score(n[cohort])} |')
    for cohort,title in [('test_original','原测试逐类'),('validation_original','原验证逐类')]:
        lines+=['','## '+title,'','| 食材 | 父版 | 新版 | 新版误判去向 |','|---|---|---|---|']
        for label in names:
            a=p[cohort]['per_class'][label];b=n[cohort]['per_class'][label]
            lines.append(f"| {label} | {score(a)} | {score(b)} | {confused(b) if b['total'] else '缺数据'} |")
    lines+=['','## 新版测试最差三类','', '无样本类别不排序；若只有一两类出错，第三名可能与其他类并列100%。']
    for value in n['test_original']['worst_three']:lines.append(f"- {value['label']}：{score(value)}；{confused(value)}。")
    lines+=['','## 四类新图的训练拟合（不等于泛化成绩）','', '| 食材 | 父版 | 新版 | 新版误判去向 |','|---|---|---|---|']
    for label in ['芦笋','南瓜','三文鱼','培根']:
        a=p['new_training_fit']['per_class'][label];b=n['new_training_fit']['per_class'][label]
        lines.append(f"| {label} | {score(a)} | {score(b)} | {confused(b)} |")
    lines+=['','## 既有现场三图','', '| 图像 | 父版 | 新版 |','|---|---|---|']
    for i,(a,b) in enumerate(zip(p['field_three']['predictions'],n['field_three']['predictions'])):
        lines.append(f"| {['吐司','玉米小图','玉米大截图'][i]} | {a['predicted_label']} {a['confidence']*100:.2f}% | {b['predicted_label']} {b['confidence']*100:.2f}% |")
    rows=load(RUN/'training.json');counts=load(RUN/'sample_counts.json');seen={k for k,v in counts.items() if v};families={r['family_id'] for r in rows if r['actual_input'] in seen}
    newcounts={r['actual_input']:counts.get(r['actual_input'],0) for r in rows if r['kind']=='new_original'}
    lines+=['','## 实际读取与限制','', f"实际共读取{sum(counts.values())}次，覆盖{len(seen)}个输入路径、{len(families)}个来源家族；新280张全部读过，每张实际读取{min(newcounts.values())}～{max(newcounts.values())}次。训练循环耗时{ex['seconds']/60:.2f}分钟（不含数据准备、GPU检查及交付评估）。", 
        '', '原验证覆盖12类，缺牛排/整鸡；原测试覆盖13类，缺整鸡。缺数据不记作100%。旧评测已多次使用，属于开发评测，不是新增盲测。280张新图全用于训练，因此它们的得分只表示拟合，无法证明新相机参数或新实物上的独立泛化；仍需将来另批次同补强状态的独立图片验证。',
        '', 'CPU独立重载及同预处理核验通过后交付，包内是224原始PyTorch分类权重。本轮未进行开发板转换、量化或板端验收，不据PC准确率推断板端效果。全部测试误判可在“全部测试误判.html”浏览。']
    (OUT/'训练与逐类评测报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    csvrows=[]
    for key,result in results.items():
        for cohort in ['validation_original','test_original','new_training_fit']:
            for label in names:
                x=result['cohorts'][cohort]['per_class'][label]
                csvrows.append(dict(模型='父版' if key=='parent' else '补强新版',集合=cohort,食材=label,正确数=x['correct'],总数=x['total'],准确率=x['accuracy'] if x['total'] else '',误判去向=confused(x) if x['total'] else '缺数据'))
    with (OUT/'每类验证测试与训练拟合.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    cards=[]
    for key,result in results.items():
        for i,pred in enumerate(result['cohorts']['test_original']['predictions']):
            if pred['true_label']==pred['predicted_label']:continue
            source=Path(pred['source']);dest=OUT/'测试误判图片'/key/(f'{i:04d}_'+source.name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
            ref=dest.relative_to(OUT).as_posix();caption=f"{'父版' if key=='parent' else '补强新版'}：{pred['true_label']} → {pred['predicted_label']}（{pred['confidence']*100:.2f}%）"
            cards.append('<article><p>'+html.escape(caption)+f'</p><a href="{html.escape(ref,quote=True)}"><img src="{html.escape(ref,quote=True)}"></a></article>')
    (OUT/'全部测试误判.html').write_text('<!doctype html><meta charset="utf-8"><title>全部测试误判</title><style>body{font:17px system-ui;margin:24px}article{width:45%;display:inline-block;margin:1%;vertical-align:top}img{width:100%}</style><h1>父版与补强新版：全部原测试误判</h1>'+''.join(cards),encoding='utf-8')
    folder=OUT/'半截芦笋224_S30_定向补强280';folder.mkdir(exist_ok=True)
    shutil.copy2(selected['path'],folder/'model.pt')
    shutil.copytree(RUN/'source_snapshot',folder/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(ROOT/'outputs/模型框架与增强优化_20261128_092947/predict.py',folder/'predict_impl.py')
    (folder/'predict.py').write_text('"""固定FP32及确定性设置，调用同包预测入口。"""\nimport torch\ntorch.backends.cudnn.allow_tf32=False\ntorch.backends.cuda.matmul.allow_tf32=False\ntorch.backends.cudnn.deterministic=True\ntorch.backends.cudnn.benchmark=False\nfrom predict_impl import *\nif __name__=="__main__":\n    main()\n',encoding='utf-8')
    (folder/'requirements.txt').write_text('torch\ntorchvision\nnumpy\nPillow\n',encoding='utf-8')
    dump(folder/'class_names.json',names);dump(folder/'评测结果.json',results['supplemented'])
    for f in ['config.json','protocol.json','execution.json','gpu_preflight.json','locked_checkpoint.json','validation_class_history.json','training.log']:
        shutil.copy2(RUN/f,folder/f)
    shutil.copy2(RUN/'training/history.json',folder/'逐轮训练记录.json')
    (folder/'使用说明.md').write_text('# 半截芦笋224_S30 定向补强280\n\n已训练20轮，使用最佳验证轮次权重。输入普通相机整图，无需预先分割；输入224和类别顺序从权重读取。安装requirements后，在本文件夹运行：\n\n```powershell\npython predict.py "D:/食物.jpg" --checkpoint model.pt --device cpu\n```\n\nGPU可用时将cpu改为cuda:0。保持EXIF矫正、RGB、纯白letterbox及ImageNet归一化；不要改用BGR、黑边或中心裁剪。此包为PyTorch分类模型，尚未通过板端转换和量化验收。\n\n带中文注释的本轮训练代码、清单和配置在上一级“来源与训练记录”；复现训练需原项目全量旧训练图片，本包未重复包含这些图片。\n',encoding='utf-8')
    audit=OUT/'来源与训练记录';audit.mkdir(exist_ok=True)
    for f in ['PLAN.md','progress.md','prepare_training.py','train_worker.py','supplement.py','pair_contract.py','validation_monitor.py','gpu_preflight.py','evaluate_core.py','evaluate_locked.py','build_delivery.py','config.json','protocol.json','authorization.json','training_contract.json','protected_files.json','training.json','new_training.json','validation_original.json','test_original.json','field_images_available.json','sampling_plan.npz','sample_counts.json','evaluation_contract.json']:
        shutil.copy2(RUN/f,audit/f)
    assert sha(folder/'model.pt')==selected['sha256']
    dump(folder/'文件指纹.json',{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='文件指纹.json' and '__pycache__' not in p.parts})
    archive=OUT/'半截芦笋224_S30_定向补强280.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(folder).as_posix())
    dump(OUT/'交付索引.json',dict(status='built_pending_verification',model=str(folder/'model.pt'),sha256=selected['sha256'],zip=str(archive),zip_sha256=sha(archive),report=str(OUT/'训练与逐类评测报告.md'),run=str(RUN)))
    print('DELIVERY_BUILT',OUT,flush=True)

if __name__=='__main__':main()
