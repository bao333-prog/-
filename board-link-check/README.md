# Luckfox Pico Ultra 连接与模型检测

Windows 桌面工具。用数据线连接 USB & POWER，等待开发板启动后运行检测程序。窗口依次显示 Windows USB、ADB、开发板响应、板内模型状态，并针对异常给出处理建议。

检测只读取板端信息。程序会核对板型、`/userdata/oven-food/weights.f32` 和 `food-classify-lowmem` 的 SHA-256、权重大小及程序执行权限，区分 S30 基础版与定向补强 280 版。仅有备份、文件缺失、版本混用或未知指纹均不能判定为就绪。检测不会切换版本、刷写固件或执行推理。通过校验后仍需用实际图片验证识别效果。

## Windows 构建和测试

使用 Windows x64、.NET Framework 4.8、Git LFS。在仓库根目录运行以下 PowerShell 命令。构建复用网页版的 ADB 压缩包并校验摘要，无需旧版 EXE。

```powershell
git lfs pull --include="oven-web/AdbRuntime.zip"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\board-link-check\Test.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\board-link-check\Build.ps1
.\Luckfox-Connection-Check-Dev.exe
```

测试使用模拟设备，覆盖连接诊断与模型检查。实际验收时，先断开板子检查连接提示，再接入已知版本的板子核对版本及文件状态。

## 自动检测

```powershell
$p = Start-Process .\Luckfox-Connection-Check-Dev.exe -ArgumentList '--check-model','board-report.json' -Wait -PassThru
$p.ExitCode
```

退出码 0 表示所有已确认的目标板模型均就绪，2 表示没有确认目标板，3 表示已连接但至少一块板的模型未通过检查，1 表示程序异常。原有 `--check` 仍只按连接状态返回退出码。报告包含设备序列号，请保留在本地。
