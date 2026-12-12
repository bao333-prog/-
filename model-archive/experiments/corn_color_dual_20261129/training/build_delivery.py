"""只使用已保存最终评分生成报告和两份可单独预测的候选包，不重新评分。"""
from pathlib import Path
import json,csv,hashlib,shutil,zipfile
ROOT=Path(__file__).resolve().parents[2];RUN=Path(__file__).resolve().parent
OUT=ROOT/'outputs/玉米色调增强双模型_20261129'


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,j):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def score(v):return f"{v['correct']}/{v['total']}（{v['accuracy']*100:.2f}%）"
def class_score(v):return f"{v['correct']}/{v['total']}（{v['accuracy']*100:.2f}%）" if v['total'] else '缺数据'
def confusions(v):return ('、'.join(f'{k}{n}张' for k,n in v['misclassified_as'].items()) or '无误判') if v['total'] else '缺数据'


def main():
    report=load(RUN/'final_evaluation.json');assert report['status']=='completed'
    results=report['results'];selected=report['locked_checkpoints'];names=load(RUN/'class_names.json')
    OUT.mkdir(exist_ok=True)
    dump(OUT/'完整评测结果.json',report)
    titles={'half_asparagus':'半截芦笋补充224_色彩增强候选','A224':'A224_色彩增强候选'}
    csv_rows=[]
    for name in names:
        row={'食材':name}
        for arm in titles:
            for phase in ['parent','new']:
                for cohort in ['validation_original','test_original']:
                    v=results[phase+'_'+arm]['cohorts'][cohort]['per_class'][name]
                    row[f'{arm}_{phase}_{cohort}']=class_score(v)
                    if phase=='new' and cohort=='test_original':row[f'{arm}_测试误判去向']=confusions(v)
        csv_rows.append(row)
    with (OUT/'每类原始验证与测试准确率.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csv_rows[0]));w.writeheader();w.writerows(csv_rows)
    lines=['# 玉米色彩增强：两版224独立微调结果','',
      '用户确认：验证/测试的增强图保持在各自评测集合，绝不加入训练。现场3图另作开发诊断。',
      '','本轮从两份指定训练权重分别开始，优化器重新初始化；原图、旧模型和旧配置保留。双方各使用原7696视图＋48张玉米色彩图，共7744视图、5590来源家族。只有24个训练来源被增强，未对全部712张玉米原图批量增强。',
      '','玉米色度在CIELAB中缩至60%/25%，L明度保持，掩码外背景不变；输入固定224。半截芦笋版本保留oven_geometry，A224保留oven_preserve；其他类未新增颜色/光照扰动。每个受影响来源家族的30%抽样权重分给两张色图，来源、类别和域的总抽样权重不变。',
      '','GPU、CPU4线程、batch32/workers0、seed42；AdamW、头学习率0.00005、骨干比例0.2、weight decay0.0001、余弦下限5%、label smoothing0.05。完整更新模型，不新增EMA或单独BN重估。',
      '','覆盖轮优先访问新增色图，全部48张实际读过后才能进入选模范围；在合格轮次中仅按原始193张验证准确率、同分损失选模。最低20轮，按既定验证上升规则最多60轮；没有依据测试、压力集或现场图调参/追加训练。',
      '','## 原始评测前后对比','',
      '| 模型 | 原始验证193 | 原始测试167 |','|---|---|---|']
    for arm,title in titles.items():
        for phase,word in [('parent','父版本'),('new','增强候选')]:
            c=results[phase+'_'+arm]['cohorts'];lines.append(f"| {title}／{word} | {score(c['validation_original'])} | {score(c['test_original'])} |")
    lines+=['','原始验证覆盖12类（缺牛排、整鸡），原始测试覆盖13类（缺整鸡）。这些历史图片反复用于开发，不能称新增盲测，也不能证明食品个体完全独立。继续微调与颜色增强同时发生，本轮没有同预算无色彩微调对照，不能把所有变化单独归因给颜色增强。',
      '','## 每类食材原始测试成绩','',
      '| 食材 | 半截芦笋父版 | 半截芦笋增强 | A224父版 | A224增强 |','|---|---|---|---|---|']
    for n in names:
        cells=[class_score(results[key]['cohorts']['test_original']['per_class'][n]) for key in ['parent_half_asparagus','new_half_asparagus','parent_A224','new_A224']]
        lines.append('| '+n+' | '+' | '.join(cells)+' |')
    lines+=['','完整逐类验证/测试成绩见CSV。']
    for arm,title in titles.items():
        v=results['new_'+arm]['cohorts']['test_original']
        lines+=['',f'### {title}原始测试最差三类','']
        for worst in v['worst_three']:lines.append(f"- {worst['label']}：{class_score(worst)}；{confusions(worst)}。")
    lines+=['','## 颜色压力集（单独报告）','',
      '固定种子42在原验证/测试中各选6张玉米来源，每张生成浅黄、偏白各1张：各12个派生视图。它们是6组相关变体，不是12个独立食物，也不与193/167合并计算总分。增强参数与训练预览相同，生成和人工核验不使用分类器预测来挑图。',
      '','| 模型 | 颜色验证12 | 颜色测试12 | 测试浅黄6 | 测试偏白6 | 测试两档均对的来源6 |','|---|---|---|---|---|']
    for arm,title in titles.items():
        for phase,word in [('parent','父版本'),('new','增强候选')]:
            c=results[phase+'_'+arm]['cohorts'];a=c['test_color']['variant_counts']
            lines.append(f"| {title}／{word} | {score(c['validation_color'])} | {score(c['test_color'])} | {a['浅黄']['correct']}/6 | {a['偏白']['correct']}/6 | {c['test_color']['all_variants_correct_sources']}/6 |")
    lines+=['','## 现场3张图片另行检验','',
       '这三张此前已公开用于开发诊断，不参与训练/选模；两张玉米截图也不能默认当作不同独立实物。下表为类别与已知14类间的置信度，不是单张图的准确率。',
       '','| 现场图 | 半截芦笋父版 | 半截芦笋增强 | A224父版 | A224增强 |','|---|---|---|---|---|']
    for i,label in enumerate(['吐司','玉米小图','玉米大截图']):
        cells=[]
        for key in ['parent_half_asparagus','new_half_asparagus','parent_A224','new_A224']:
            p=results[key]['cohorts']['field_three']['predictions'][i]
            cells.append(f"{'正确' if p['true_label']==p['predicted_label'] else '错误'}：{p['predicted_label']} {p['confidence']*100:.2f}%")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','## 训练及交付核验','']
    for arm,title in titles.items():
        ex=load(RUN/arm/'execution.json');s=selected[arm]
        lines.append(f"- {title}：训练{ex['epochs']}轮，最佳第{s['epoch']}轮；训练耗时{ex['seconds']:.2f}秒；48张新色图均实际读取，选定权重本身已见过全部48张。SHA256 `{s['sha256']}`。")
    lines+=['','初始覆盖顺序短试跑在5轮后受控停止，未读取测试/压力/现场评分，未用于最终微调起点；保留在initial_attempt供审计。正式两版均重新加载原指定父权重开始。',
       '', '首次评分因评测进程默认开启cuDNN TF32，而训练关闭TF32，在A224验证损失一致性检查时停止。仅关闭该开关就将损失从0.1613384206恢复为训练记录0.1614956025，正确数始终192/193。首次不完整评分单独保存在first_scoring_tf32。最终主报告来自四份已锁定权重统一关闭TF32后的评分；未更改权重、选模、输入或容差，也未据此重新训练。',
       '','本次交付为电脑端PyTorch候选，未覆盖原模型、未上传GitHub，也未做RV1106板端转换或量化验收。加载与实际食品成绩分开核验。']
    (OUT/'训练与检验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shared=OUT/'数据与隔离记录';shared.mkdir(exist_ok=True)
    for name in ['preflight.json','preparation.json','locked_checkpoints.json','cpu_reload_checks.json','stress_visual_review.json','stress_sources.json','stress_frozen_files.json','field_images.json','frozen_files.json','class_names.json','validation_original.json','test_original.json','EVALUATION_STARTED.json','evaluation_contract.json']:
        shutil.copyfile(RUN/name,shared/name)
    for name in ['validation_precision_diagnostic.json','fp32_evaluation_runtime_contract.json','fp32_evaluation_completed.json','fp32_evaluation.log']:
        shutil.copyfile(RUN/name,shared/name)
    if not (shared/'首次TF32评分审计').exists():
        shutil.copytree(RUN/'first_scoring_tf32',shared/'首次TF32评分审计')
    # 将来源清单和私有训练逻辑一并存档；模型包中的推理不依赖这些历史绝对路径。
    scripts=shared/'处理与训练脚本';scripts.mkdir(exist_ok=True)
    for name in ['color_data_contract.py','test_data_contract.py','prepare_experiment.py','family_sampler.py','validation_monitor.py','continuation.py','build_stress.py','preflight.py','train_worker.py','evaluate_locked.py','evaluate_fp32.py','diagnose_validation_precision.py','build_delivery.py','verify_delivery.py']:
        shutil.copyfile(RUN/name,scripts/name)
    for arm in titles:
        evidence=shared/arm;evidence.mkdir(exist_ok=True)
        for name in ['config.json','training.json','weights.json','train_validation.csv','expected_counts_20.json','prepare_audit.json','sample_counts.json','validation_class_history.json','execution.json']:
            shutil.copyfile(RUN/arm/name,evidence/name)
    preview=ROOT/'outputs/玉米色调增强预览_20261128'
    color_record=shared/'训练色图来源';color_record.mkdir(exist_ok=True)
    for name in ['预览清单.json','玉米训练来源清单.json','独立数值与来源核验.json','视觉核验记录.json']:
        shutil.copyfile(preview/name,color_record/name)
    (shared/'记录说明.md').write_text('训练色图来源目录保存的是此前生成预览时的原始记录，其中尚未授权训练的状态属于当时历史状态。本次用户已明确授权使用这48张色图；实际训练清单逐条记录2026-11-29授权。\n\n清单保留本电脑来源绝对路径，便于追溯；完整训练复现需要原项目目录和原数据。处理与训练脚本是本轮执行时的存档，并非在此子目录直接运行的独立训练工具。独立模型包可直接用predict.py预测，无需训练原图或分割模型。\n',encoding='utf-8')
    for p in RUN.glob('stress_review_*.jpg'):shutil.copyfile(p,OUT/p.name)
    for arm,title in titles.items():
        folder=OUT/title;folder.mkdir(exist_ok=True);selected_path=Path(selected[arm]['path'])
        shutil.copyfile(selected_path,folder/'model.pt')
        if not (folder/'code').exists():shutil.copytree(RUN/'source_snapshot',folder/'code',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copyfile(ROOT/'outputs/模型框架与增强优化_20261128_092947/predict.py',folder/'predict.py')
        (folder/'requirements.txt').write_text('torch\ntorchvision\nnumpy\nPillow\n',encoding='utf-8')
        for name in ['config.json','execution.json','prepare_audit.json','validation_class_history.json','progress.json','sample_counts.json','training.log']:
            p=RUN/arm/name
            if p.is_file():shutil.copyfile(p,folder/name)
        shutil.copyfile(RUN/arm/'training/history.json',folder/'逐轮训练记录.json')
        dump(folder/'评测结果.json',results['new_'+arm]);dump(folder/'父版本评测结果.json',results['parent_'+arm])
        (folder/'使用说明.md').write_text(f'# {title}\n\n本候选输入固定224，类别和归一化从权重读取。安装requirements.txt后，在本目录运行：\n\n```powershell\npython predict.py "D:/食物图片.png" --checkpoint model.pt --device cpu\n```\n\n只需输入完整图片，运行时不用SAM，不对待识别图片随机变色。训练和来源复现依赖原项目数据及冻结清单，完整结果见上一级训练与检验报告。未通过板端转换/内存验收。\n',encoding='utf-8')
        assert sha(folder/'model.pt')==selected[arm]['sha256']
        dump(folder/'文件指纹.json',{p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='文件指纹.json' and '__pycache__' not in p.parts})
        archive=OUT/(title+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(folder).as_posix())
        with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    dump(OUT/'交付索引.json',dict(status='built_pending_final_verification',run=str(RUN),models=[dict(arm=a,name=t,path=str(OUT/t/'model.pt'),sha256=selected[a]['sha256'],zip=str(OUT/(t+'.zip'))) for a,t in titles.items()],report=str(OUT/'训练与检验报告.md')))
    print('DELIVERY_BUILT',OUT)


if __name__=='__main__':main()
