# 本次验证

日期：2026-12-05。没有实板或实际摄像头拍照推理验收。旧板和原交接包未作修改。

通过的检查：

- C# x64 Release 编译。
- 两版本的完整 checkpoint 自动匹配和原始 14 类 logits → softmax 结果；与原参考值对比。
- 未连接、多设备、未知模型、无效类别数量、NaN、错误 RGB 长度的拒绝处理。
- 唯一临时 RGB 文件传输和远端清理。
- 横图、竖图、方图的 224×224 RGB24 编码与白底补边。
- 模拟摄像头：接入、优先外置 icspring、拍照回调、断开清除旧帧、重接、手动停止后不自动重新打开。
- 原生 UI：食材未选择时禁止确认、重量整数校验、自定义食材展开、修改后撤销旧摘要、移除图片后禁用对应操作。
- 内置组件解压、OpenCV 5.0.0 / NumPy 2.5.4 / Pillow 13.0.0 导入；资源压缩包不含电脑端食材模型或 ONNX Runtime。
- 测试环境的长路径组件安装问题已修复，失败初始化可以覆盖重试。
- 视觉检查：离线界面预览。示例数据仅存在于 UI_PREVIEW 条件编译区，正式 Release 不编入该入口和示例结果。

## 重跑

测试需要开发机 Python（test_board_client.py 需要 Pillow）和 Windows .NET Framework，正常使用 EXE 不需要另行安装 Python。

在开发包根目录运行：

```powershell
python .\board-ui-build\tests\test_board_client.py
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\board-ui-build\tests\Test-UI.ps1
```

测试夹具只含 RGB 测试输入和历史分数，不含模型权重。假 ADB 位于隔离临时目录，不访问实际 USB。

摄像头模拟测试：

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:exe /platform:x64 /r:System.Windows.Forms.dll /r:System.Drawing.dll /out:board-ui-build\tests\HotplugHarness.exe board-ui-build\tests\HotplugHarness.cs board-ui-build\CameraPanel.cs board-ui-build\CameraDevices.cs
.\board-ui-build\tests\HotplugHarness.exe
```

## 仍须实机验收

在真实电脑上连接摄像头及已部署模型的 Luckfox，确认顶部型号状态后完成拍照 → 板返回 14 类分数 → 拔板后明确失败 → 重接后重试。
用相同图像检查新旧采样差异，确认相机权限、实际分辨率和长时间预览稳定性。此软件升级不应被视为识别准确率提升。
