# A224 · 分割占比 30%

[下载原始权重](model.pt) · [训练与逐类评测报告](../../experiments/seg_ratio_dual_20261201/训练与逐类评测报告.md) · [训练脚本](../../experiments/seg_ratio_dual_20261201/training) · [返回模型目录](../../README.md)

这版从 [框架与增强优化A224候选](../22_geometry_A224/ARCHIVE-NOTES.md) 微调 20 轮，按原验证集选用第 13 轮。原验证 189/193，原开发测试 162/167，现场参考 0/3。这些结果来自训练时的旧划分，整鸡缺少实拍评测。现场三张图只用于诊断。该版本尚未通过开发板验收。

## 单图预测

在本目录的独立 Python 环境中执行以下命令，替换图片路径即可。

~~~powershell
python -m pip install -r requirements.txt
python predict.py "D:/food.jpg" --checkpoint model.pt --device cpu
~~~

输入普通整图。预测脚本按 EXIF 校正方向，转为 RGB，等比例缩放并用白色补边至 224×224，按权重对应的顺序输出 14 类。推理无需分割。

权重 SHA256 为 `edac833be93bf9c39e281e02ef3ec2c26401892f23f7e8b412e97754ee0ce4d6`。归档保留原始权重和预测代码。部分文本路径已替换，文件指纹按本目录内容重新生成。训练脚本用于复查，复训需另备原数据、清单和运行目录。随包使用说明中提及的上级材料见本页的报告与训练脚本。
