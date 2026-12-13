# 箱见 · 板端食材识别工作台（2026-12-05 预览版）

> **UI 尚未完成最终优化。** 这里保存的是 OvenDesk-Board-Camera.exe 的历史源码。当前桌面版见 [board-desktop](../board-desktop/)。本版仅完成离线测试，真实摄像头到开发板的拍照识别仍待验收。

![预览版界面](preview.png)

## 从 GitHub 构建

安装 Git LFS 后，在仓库根目录运行以下 PowerShell 命令。构建完成后，在本目录打开生成的 EXE。

```powershell
git lfs pull --include="board-desktop-preview-20261205/board-ui-build/CameraRuntime.zip"
cd board-desktop-preview-20261205
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\board-ui-build\Build.ps1 -OutputPath .\OvenDesk-Board-Camera.exe
```

构建使用 CameraRuntime.zip。旁边的 camera_worker.py 和 decode_image.py 是从压缩包提取的源码，修改后需同步更新压缩包再编译。模型权重保存在开发板上。

本版日期：2026-12-05。界面参考原生程序 OvenDesk-AI-Camera-Hotplug，提供独立窗口。原程序与此前交接包均保留。

## 使用

1. 打开同目录的 OvenDesk-Board-Camera.exe。Windows 10/11 x64，需要 .NET Framework 4.8；摄像头、图片解码和 ADB 组件已内置，无需安装 Python。
2. 摄像头 USB 接电脑；Luckfox Pico Ultra 的 USB&POWER 用数据线接同一台电脑。正常启动时不要按 BOOT。
3. 顶部会显示开发板连接状态、模型版本和序列号；也可点「检查连接」。
4. 点「打开摄像头」，默认优先选择 icspring。点摄像头区域的「拍照并识别」；或选择/拖入 JPG、PNG、WebP，再点「识别当前图片」。
5. 右侧显示实际模型输入缩略图、前三名置信度、当前模型和本次总耗时。结果可手动修正食材、填写重量和初始状态。
6. 点「确认食材信息」生成摘要。此步骤不控制烤箱，不自动设置温度、时间。
7. 「保存识别结果」导出全部 14 类的分数、模型完整指纹及板序列号；该按钮位于右侧下方，小屏可向下滚动。

摄像头断开时清除旧帧；重新插入后恢复预览。手动停止预览后，重新插入不会擅自重新打开。识别时保留摄像头预览，只允许一次推理。

## 推理在哪里执行

食材模型只在板上运行。本 EXE 内不含 food.onnx、model.pt、weights.f32、PyTorch、ONNX Runtime 或电脑端食材推理脚本。
内置 Python/OpenCV/NumPy/Pillow 仅用于相机取帧和 WebP 图片解码；.NET 负责缩放、RGB 编码、ADB 调用及 softmax 展示。

流程：取图 → 白底等比例缩放补边为 224×224 → RGB24（150528 字节）→ ADB 上传唯一临时文件 → 板内 runner 输出原始 14 类分数 → 电脑展示。

调用位置固定为：

- /userdata/oven-food/food-classify-lowmem
- /userdata/oven-food/weights.f32

自动匹配两版已知模型：

| 模型 | 原始 checkpoint SHA256 |
| --- | --- |
| S30 基础版（此前当前版） | 624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133 |
| S30 定向补强 280（此前上一版） | 0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4 |

每次识别前校验板型号和 runner 的模型标识；识别后复查标识，未知模型拒绝识别。此校验沿用原 runner 返回的 checkpoint 标识，不表示每次重新计算整个 weights.f32 文件哈希。
模型更换、备份和回退继续使用原交接包工具。本程序不会部署模型或修改固件，只写入并删除本次 /tmp 图片。
百分比为 14 类之间的相对置信度，未做概率校准；它不能证明真实准确率。没有新增识别类别或训练模型。

## 与浏览器旧版的差异

本版为原生 Windows 窗口，不再打开浏览器。相机取帧复用参考程序的 DirectShow / Media Foundation 路径，取帧按 1280×720 请求，实际分辨率由设备决定；预览由 JPEG 编码后解码。
模型输入仍为 224 白底 letterbox，但 .NET 高质量双三次采样与旧浏览器 Canvas 采样实现不同，相机压缩也可能影响细小纹理；不要承诺与旧版每一张图片的分数逐位一致。
食材类别顺序和板内模型权重均未改变。

## 编译与开发

源码位于 board-ui-build，核心文件：

- BoardDesk.cs：UI、图片选择、状态管理、224 输入生成和用户确认。
- BoardClient.cs：ADB、模型标识检查、板内推理和 14 类分数解析。
- AppRuntime.cs：内置组件解压缓存和图像预处理。
- CameraPanel.cs、CameraDevices.cs：摄像头枚举、预览、拍照、热插拔。
- Build.ps1：使用 Windows .NET Framework 的 C# 编译器构建。

完整解压开发包，保留 EXE 在源码目录的上一层，然后执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\board-ui-build\Build.ps1 -OutputPath .\OvenDesk-Board-Camera-Dev.exe
```

为避免开发包重复存储大文件，首次构建会从同目录已交付 EXE 的嵌入资源恢复 CameraRuntime.zip，不下载任何依赖。相机组件缓存：%LOCALAPPDATA%\OvenDeskBoard\CameraOnly-20261205-v1。
其中第三方组件保留原有许可，项目 UI 和板通信源码可继续修改。prepare_runtime.py 用于原项目环境从参考相机运行时构建精简依赖，接手者通常直接运行 Build.ps1 即可。

## 验证与边界

见 test-report.json 和 TESTING.md。离线验证包含两模型自动适配、分数一致性、错误处理、224 RGB 补边、摄像头模拟热插拔、手动确认状态及组件导入。
没有在本次任务中连接实板完成真实拍照推理，没有修改板内程序或固件。最终仍应在实际摄像头与开发板上完成一次拍照验收。

本程序是当前两模型的新版桌面控制端；若将来模型结构、尺寸或类别改变，必须同步更新协议、预处理和模型标识，不能只替换 .pt。
