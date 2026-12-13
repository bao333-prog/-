# 箱见 · 烤箱食材识别与品类扩展

箱见是一个烤箱食材识别小组项目。项目组采用 Python 和 MobileNetV3-Small，将食材识别从 6 类逐步扩展到 14 类，通过旧类别样本回放缓解扩类后的遗忘，并采集真实烤箱图像用于模型训练与评测。

## 使用入口

| 入口 | 用途 |
| --- | --- |
| [在线演示](https://bao333-prog.github.io/-/) | 浏览器本地推理，支持上传图片、摄像头拍照和连续识别。快速模式可自动保存识别记录。 |
| [本地网页与训练工具](oven-app/README.md) | Flask 本地工作台、单图识别、批量评测和训练复现。安装与启动见[启动与复现](oven-app/docs/启动与复现.md)。 |
| [Windows 识别桌面版](oven-desktop-studio/README.md) | Windows x64 本地识别、照片采集、标签确认与模型导入。构建与自检命令见模块说明。 |
| [开发板识别工作台](board-desktop/使用说明.txt) | 连接板端进行识别演示，也可在 Windows 上拍摄、人工标注和导出训练样本。[下载 2.1.1 发布包](https://github.com/bao333-prog/-/releases/tag/board-desktop-v2.1.1)。 |
| [训练实验](experiments/target12/README.md) | 查阅固定 12 类目标场景的训练方案、数据划分和对照结果。 |
| [历史模型归档](model-archive/README.md) | 按版本查找模型权重、训练配置、预测命令和分食材评测。 |
| [图像数据目录](数据集/) · [实拍采集记录](oven-app/docs/datasets/) · [标注框质检](qa/TASK_LOG.md) | 查阅数据来源、采集批次和质检结果。 |

## 网页与模型版本

- **线上模型**为十四类半截芦笋 S30 实验版，版本 `half_asparagus_S30_624d7d3b`，输入 224×224。GitHub Pages 从主分支的 [`docs/`](docs/) 发布，网页实际加载的版本和 ONNX 指纹见 [`docs/model.json`](docs/model.json)。[发布与回滚记录](oven-app/docs/半截芦笋S30发布记录.md)
- **玉米色彩增强对照**保留了两版 224 候选，可分别查阅[半截芦笋补充版](model-archive/versions/25_asparagus_corn_color/ARCHIVE-NOTES.md)和 [A224 版](model-archive/versions/26_A224_corn_color/ARCHIVE-NOTES.md)。两版的原开发测试均为 164/167，色彩压力集和现场参考图另列。
- **最新归档训练版本**为[半截芦笋 S30 定向补强 280 张](model-archive/versions/33_half_asparagus_S30_plus280/ARCHIVE-NOTES.md)。它从 S30 继续微调，原验证 188/193，原开发测试 163/167。版本页说明了与后续数据划分的重叠情况。它作为实验权重归档。

## 类别扩展与历史实验

| 阶段 | 新增食材 |
| --- | --- |
| A · 6 类 | 南瓜、吐司、牛排、玉米、西兰花、鸡翅 |
| B · 10 类 | 芦笋、培根、三文鱼、整鸡 |
| C · 14 类 | 土豆、香肠、薯条、可颂 |

| 模型 | 结果 | 评测口径 |
| --- | --- | --- |
| A | 158/159（99.37%） | 历史独立网页测试 |
| A 优化候选 v2 | 157/157（100.00%） | 验证集 |
| B | 270/277（97.47%） | 历史测试集，新增四类 99.15%，旧六类 96.23% |
| B 数据增强候选 | 269/275（97.82%） | 固定验证集 |
| C | 388/409（94.87%） | 历史复用测试 |
| C v2 | 395/407（97.05%） | 归档候选验证结果 |

A 到 B 的旧六类报告值下降 3.14 个百分点，超出原定的 2 个百分点控制目标。历史网图、验证集、复用测试和实拍诊断采用不同口径，应结合对应版本的数据划分与类别覆盖解读。新模型的网页转换、独立实拍评测、板端验收分别记录。

## 检查与复现

在仓库根目录使用 Node.js 运行现有网页测试，覆盖模型配置和加载、输入预处理及摄像头流程。

```powershell
node --test oven-app/tests/model-contract.test.cjs oven-app/tests/browser-model.test.cjs oven-app/tests/camera-session.test.cjs oven-app/tests/camera-ui.test.cjs oven-app/tests/resize-preprocessing.test.cjs
```

模型归档可在仓库根目录用 `python model-archive/verify_archive.py` 校验文件指纹。归档指纹、网页构建和现场识别有各自的检查结果。当前实拍问题与待合并的验证集记录见 [S30 现场误判](https://github.com/bao333-prog/-/issues/22)、[摄像头参数对照](https://github.com/bao333-prog/-/issues/24) 和[多条件实拍验证台账 PR](https://github.com/bao333-prog/-/pull/23)。

网页发布状态可在 [GitHub Actions](https://github.com/bao333-prog/-/actions) 查看。模型替换时，按[网页发布说明](oven-app/docs/GitHub-Pages发布.md)核对 ONNX、版本配置、类别顺序及文件指纹。

## 项目协作

本仓库汇集项目组成员的代码、数据、训练实验与评测结果。各模块的记录见 [提交历史](https://github.com/bao333-prog/-/commits/main/) 和 [Pull Requests](https://github.com/bao333-prog/-/pulls)。
