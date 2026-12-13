# 箱见网页版交接

先读 README.md。用户要求按 OvenDesk-Board-Camera 的原生 UI 做几乎相同的网页版。

- 页面是 dist/ 中的原生 HTML/CSS/JS；本地 C# 服务绑定 127.0.0.1，提供随机路径及同源 API。
- 模型只能在 Luckfox 板上执行；不能引入电脑推理、固定结果、伪造概率或离线假识别作为产品功能。
- 当前与上一版的完整模型指纹位于 server/BoardClient.cs 和 README.md。结构都是 224 MobileNetV3 Small 14 类。
- 模型部署与回退仍用原交接包；本任务不修改板内模型。
- 网页源码修改后需运行 Build.ps1，更新 EXE 内嵌资源。不要把只修改磁盘 dist/ 当作启动器已经更新。
- 分数用板返回的 14 类 logits 计算 softmax；显示前三名，导出全部 14 类。用户手选食材与模型预测分开保存。
- HTTP 状态/API 的隔离集成测试为 tests/integration.py。假 ADB 只编译到临时目录，不能覆盖正式 ADB。
- tests/support.py 返回的 TEST_BOARD 仅用于测试，不能作为实际连接成功或识别准确的证明。
- 预处理是 Canvas 白色 letterbox RGB24 150528 字节。调整它会改变模型输入，需要重新验证。
- 界面可独立预览，但普通互联网静态托管无法直接运行本机 ADB。不要把静态预览发布等同于板端功能已可用。
- 任何新增部署功能须先备份并验证回退。当前启动器仅用于取图和调用已有板内程序。
