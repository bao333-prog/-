"""从已保存评分生成逐类报告、全部误判预览和六个独立预测包；不重新评分。"""
from pathlib import Path
import csv,html,json,os,shutil,zipfile
from training_control import ARMS,load,dump
from pair_contract import sha,TARGETS
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[1]
OUT=ROOT/'outputs/双224_三类分割占比训练_20261201'


def score(value):return f"{value['correct']}/{value['total']}（{value['accuracy']*100:.2f}%）" if value['total'] else '缺数据'
def macro(value):return f"{value['target_three_macro_accuracy']*100:.2f}%" if value['target_three_macro_accuracy'] is not None else '—'
def confused(value):return ('、'.join(f'{k}{v}张' for k,v in value['misclassified_as'].items()) or '无误判') if value['total'] else '缺数据'
def title(arm):return arm.replace('parent_half_asparagus','半截芦笋224父版').replace('parent_A224','原始A224父版').replace('half_asparagus','半截芦笋224')


def main():
    final=load(RUN/'final_evaluation.json');assert final['status']=='completed'
    results=final['results'];names=load(RUN/'class_names.json');selected=final['locked_checkpoints']
    OUT.mkdir(exist_ok=True);dump(OUT/'完整评测结果.json',final)
    csv_rows=[]
    for key,result in results.items():
        for cohort in ['validation_original','test_original']:
            for label in names:
                value=result['cohorts'][cohort]['per_class'][label]
                csv_rows.append(dict(模型=title(key),集合=cohort,食材=label,正确数=value['correct'],总数=value['total'],
                    准确率=value['accuracy'] if value['total'] else '',误判去向=confused(value)))
    with (OUT/'每类验证与测试.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    lines=['# 双224：三类分割比例六组对照结果','',
      f"六组各训练{final['epochs_per_arm']}轮，输入固定224。从两套指定父权重分别开始，各训练S30/S50/S70；优化器从零创建，无跨组权重继承。",
      '', '## 本轮判断', '',
      '六组整体测试准确率均未超过各自父版，且20轮末均不满足既定的持续上升条件。本轮不追加训练，不建议用这些候选替换原父模型；六组实验权重和最后状态均保留供复查。',
      '', '半截芦笋S30的整体测试与父版同为163/167：香肠由10/12变为11/12，但薯条由19/21降至18/21。半截芦笋S50/S70整体为161/167、162/167；A224三组均为162/167，低于父版164/167。鸡翅在全部模型中均为6/6，未观察到增益空间。',
      '', '现场三图中半截芦笋三候选均为1/3，A224三候选均为0/3，父版均为1/3。本方案没有解决既有现场玉米误判，A224候选还丢失了现场吐司的正确判断。',
      '', '这不等于“分割本身无效”：本轮同时包含白底视图、抽样调整、目标类旧ROI移除及A224增强配置变化，没有同预算0%对照，不能独立确定每个因素的贡献。当前结论仅适用于本批数据和这套已执行方案，历史评测也不是新增盲测。',
      '', '已执行的来源身份、比例计数、独立加载、预处理及评分核验通过；没有通过修改测试标签、重新选模或追加训练来追求更高分。',
      '', '三类共892个可配对来源：薯条474、鸡翅235、香肠183。按掩码把背景置白，保留原画布和食材原色、位置、尺度；没有重新训练SAM。三类旧ROI及22张旧薯条合成不加入本轮，其他11类素材保持。共7588训练视图、5590来源家族，不等于新增7588个独立实物。',
      '', '每类每轮400次，共5600次：三类每轮300次可配对来源、100次仅整图来源；分割图各120/200/280次，整图各280/200/120次。六组来源序列一致，其他11类实际读取视图一致。三类原图only来源没有因缺掩码而删除。',
      '', '上述可配对来源的75%权重不等于父版75%实拍域权重。与父版相比还同时发生继续训练、统一抽样调整和去除目标类旧派生视图；父版是参考，不是同预算0%对照。主要对照是六候选内部的父权重与分割比例，不把父版变化全归因于分割。',
      '', '原始A224分支原先使用oven_preserve，本轮六组统一oven_geometry；这也是A224父版与新候选之间的共同变化，不单独归因于分割比例。',
      '', 'GPU、CPU4线程、batch32/workers0、seed42；AdamW、分类头学习率0.00005、骨干0.00001、weight decay0.0001、label smoothing0.05、20轮余弦后保持5%下限。统一oven_geometry，仅几何增强；没有新增颜色/明暗扰动、EMA或单独BN重估。训练/评分均关闭TF32，使用相同224 RGB白色letterbox与ImageNet归一化。',
      '', '仅原始193张验证图选模：全部892份新分割图均实际读过后，按验证整体准确率、同分较低损失选最佳。六组同步按验证曲线决定是否延长，最多60轮；测试和现场图未用于选模或调参。',
      '', '## 整体及目标三类对照','',
      '| 模型 | 原始验证193 | 原始测试167 | 三类宏平均·验证 | 三类宏平均·测试 | 现场图 |',
      '|---|---|---|---|---|---|']
    for parent in ['half_asparagus','A224']:
        for key in ['parent_'+parent]+[parent+f'_S{r}' for r in (30,50,70)]:
            cohorts=results[key]['cohorts'];v=cohorts['validation_original'];t=cohorts['test_original'];f=cohorts['field_three']
            lines.append(f'| {title(key)} | {score(v)} | {score(t)} | {macro(v)} | {macro(t)} | {f["correct"]}/3 |')
    lines+=['','三类宏平均对薯条、鸡翅、香肠的逐类准确率取等权平均。原始验证覆盖12类（缺牛排、整鸡），原始测试覆盖13类（缺整鸡）；历史评测已反复用于开发，不是新增盲测，也不能证明食物实物个体完全独立。']
    for parent in ['half_asparagus','A224']:
        keys=['parent_'+parent]+[parent+f'_S{r}' for r in (30,50,70)]
        for cohort,word in [('test_original','原始测试'),('validation_original','原始验证')]:
            lines+=['',f'## {title(parent)}每类{word}成绩','',
                '| 食材 | 父版 | S30 | S50 | S70 |','|---|---|---|---|---|']
            for label in names:lines.append('| '+label+' | '+' | '.join(score(results[k]['cohorts'][cohort]['per_class'][label]) for k in keys)+' |')
    lines+=['','## 各候选测试最差三类及误判去向','', '无样本类别不参加排序。同分按固定类别顺序列出；若仅一两类有误判，第三名可能与其他类并列100%。']
    for arm in ARMS:
        lines+=['',f'### {title(arm)}','']
        for value in results[arm]['cohorts']['test_original']['worst_three']:
            lines.append(f"- {value['label']}：{score(value)}；{confused(value)}。")
    lines+=['','## 现场三图单独检验','',
        '三图是既有开发诊断；两张玉米截图不能默认视为不同独立实物。下表置信度是14类间相对概率，不是单张图准确率。',
        '', '| 模型 | 吐司 | 玉米小图 | 玉米大截图 |','|---|---|---|---|']
    for key,result in results.items():
        cells=[f"{'对' if p['predicted_label']==p['true_label'] else '错'}：{p['predicted_label']} {p['confidence']*100:.2f}%" for p in result['cohorts']['field_three']['predictions']]
        lines.append('| '+title(key)+' | '+' | '.join(cells)+' |')
    lines+=['','## 训练记录与边界','', '| 组别 | 总轮数 | 最佳轮 | 实际读取数 | 实际来源家族数 | 实际不同输入路径数 | 训练循环耗时·秒 |','|---|---|---|---|---|---|---|']
    training_rows=load(RUN/'training.json');available_paths={r['actual_input'] for r in training_rows}
    for arm in ARMS:
        ex=load(RUN/arm/'execution.json')
        counts=load(RUN/arm/'sample_counts.json');seen={p for p,n in counts.items() if n>0}
        seen_families={r['family_id'] for r in training_rows if r['actual_input'] in seen}
        lines.append(f"| {title(arm)} | {ex['epochs']} | {selected[arm]['epoch']} | {ex['sample_reads']} | {len(seen_families)}/5590 | {len(seen)}/{len(available_paths)} | {ex['seconds']:.2f} |")
    lines+=['','共同停止依据：`'+json.dumps(load(RUN/'shared_stop.json'),ensure_ascii=False)+'`。',
      '', '每轮原始记录、实际读取计数、来源与模型指纹在各包及本机runs目录中保留。早期未覆盖892份分割图的轮次不能入选。各组最后状态单独保存，续训只恢复本组优化器/调度器/全部随机状态。',
      '', '7588是候选训练条目数（不同输入路径7587），不保证本轮每个原始视图都被随机抽中；上表如实列实际来源和视图覆盖。六组来源访问序列相同，配对图在原图/分割图间切换；892份新分割图全部实际读取。未抽中的原图不删除，也不把计划次数当作实际读取次数。',
      '', '主评分只用完整原始整图；没有把分割视图得分当作实际识别率。白底数据与真实烤箱存在差异，70%不预设优于30%。预测仍输入整图，不需要SAM或人工框。',
      '', '本次没有覆盖父模型、修改原图、上传GitHub或做板端转换/量化验收。全部误判可在“全部测试误判.html”浏览；CSV包含全部逐类验证和测试数值。']
    (OUT/'训练与逐类评测报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    # 展示全部已有测试误判，不再调用模型，不挑选少数错误来展示。
    cards=[]
    for key,result in results.items():
        for i,p in enumerate(result['cohorts']['test_original']['predictions']):
            if p['true_label']==p['predicted_label']:continue
            source=Path(p['source']);target=OUT/'测试误判图片'/key/(f'{i:04d}_'+source.name)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            relative=html.escape(os.path.relpath(target,OUT).replace('\\','/'),quote=True)
            caption=f"{title(key)} · 真实{p['true_label']} → {p['predicted_label']}（{p['confidence']*100:.2f}%）"
            cards.append('<article><p>'+html.escape(caption)+f'</p><a href="{relative}"><img loading="lazy" src="{relative}"></a></article>')
    (OUT/'全部测试误判.html').write_text('<!doctype html><meta charset="utf-8"><title>全部测试误判</title><style>body{font:17px system-ui;margin:25px}article{display:inline-block;vertical-align:top;width:45%;margin:1%}img{width:100%}</style><h1>两父模型与六候选的全部原始测试误判</h1>'+''.join(cards),encoding='utf-8')

    shared=OUT/'共同来源与核验';shared.mkdir(exist_ok=True)
    for name in ['approval.json','input_contract.json','training_contract.json','gpu_preflight.json','verification.json',
        'parent_metadata.json','locked_checkpoints.json','cpu_reload_checks.json','sampling_plan.json','sampling_plan.npz','source_fingerprints.json','prepared_code_fingerprints.json',
        'pair_manifest.json','training.json','validation_original.json','test_original.json','field_images_available.json',
        'evaluation_contract.json','shared_stop.json','running_state.json']:
        shutil.copyfile(RUN/name,shared/name)
    for name in ['weight_tensor_fingerprints.json','independent_review.json']:
        if (RUN/name).exists():shutil.copyfile(RUN/name,shared/name)
    scripts=shared/'本轮脚本';scripts.mkdir(exist_ok=True)
    for name in ['training_control.py','train_worker.py','run_groups.py','resume_groups.py','gpu_preflight.py','evaluate_locked.py','build_delivery.py','verify_delivery.py','ratio_sampler.py','pair_contract.py']:
        shutil.copyfile(RUN/name,scripts/name)
    models=[]
    for arm in ARMS:
        folder=OUT/title(arm);folder.mkdir(exist_ok=True)
        shutil.copyfile(selected[arm]['path'],folder/'model.pt')
        if not (folder/'code').exists():shutil.copytree(RUN/'source_snapshot',folder/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copyfile(ROOT/'outputs/模型框架与增强优化_20261128_092947/predict.py',folder/'predict_impl.py')
        (folder/'predict.py').write_text('"""保持与训练/评分一致的FP32设置，然后调用随包预测入口。"""\nimport torch\ntorch.backends.cudnn.allow_tf32=False\ntorch.backends.cuda.matmul.allow_tf32=False\ntorch.backends.cudnn.deterministic=True\ntorch.backends.cudnn.benchmark=False\nfrom predict_impl import *\nif __name__=="__main__":\n    main()\n',encoding='utf-8')
        (folder/'requirements.txt').write_text('torch\ntorchvision\nnumpy\nPillow\n',encoding='utf-8')
        dump(folder/'class_names.json',names)
        for name in ['config.json','protocol.json','execution.json','validation_class_history.json','sample_counts.json','training.log']:
            shutil.copyfile(RUN/arm/name,folder/name)
        shutil.copyfile(RUN/arm/'training/history.json',folder/'逐轮训练记录.json')
        dump(folder/'评测结果.json',results[arm])
        (folder/'使用说明.md').write_text('# '+title(arm)+'\n\n输入为普通整图，224尺寸和类别顺序由权重读取；不需要分割模型。安装requirements后，在本目录运行：\n\n```powershell\npython predict.py "D:/食物.png" --checkpoint model.pt --device cpu\n```\n\n训练在GPU上完成，推理默认CPU。GPU预测也固定FP32设置。模型未完成板端转换/量化验收。训练复现需要原项目来源文件，见上一级共同来源与核验记录。\n',encoding='utf-8')
        assert sha(folder/'model.pt')==selected[arm]['sha256']
        dump(folder/'文件指纹.json',{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*')
            if p.is_file() and p.name!='文件指纹.json' and '__pycache__' not in p.parts})
        archive=OUT/(title(arm)+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(folder).as_posix())
        with zipfile.ZipFile(archive) as z:assert z.testzip() is None
        models.append(dict(arm=arm,path=str(folder/'model.pt'),sha256=selected[arm]['sha256'],zip=str(archive),zip_sha256=sha(archive)))
    dump(OUT/'交付索引.json',dict(status='built_pending_verification',models=models,run=str(RUN),report=str(OUT/'训练与逐类评测报告.md')))
    print('DELIVERY_BUILT',OUT,flush=True)


if __name__=='__main__':main()
