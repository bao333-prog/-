param([string]$OutputPath=(Join-Path (Split-Path -Parent $PSScriptRoot) 'Luckfox-Connection-Check-Dev.exe'))
$ErrorActionPreference='Stop'
$payload=Join-Path (Split-Path -Parent $PSScriptRoot) 'oven-web\AdbRuntime.zip'
$expected='a4d10a56b0709337bfd7728b6333af50812900d23adb7e44242bcb2638b342ad'
if (!(Test-Path -LiteralPath $payload -PathType Leaf) -or (Get-FileHash -LiteralPath $payload -Algorithm SHA256).Hash -ne $expected) {
    throw 'Missing or unexpected ADB runtime. Run git lfs pull --include="oven-web/AdbRuntime.zip" at the repository root.'
}
$csc=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $csc /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll /r:System.Web.Extensions.dll /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll (('/resource:'+$payload+',Check.Adb.zip')) (('/out:'+$OutputPath)) (Join-Path $PSScriptRoot 'CheckWindow.cs') (Join-Path $PSScriptRoot 'Diagnostics.cs') (Join-Path $PSScriptRoot 'AppRuntime.cs') (Join-Path $PSScriptRoot 'WindowsUsb.cs') (Join-Path $PSScriptRoot 'AssemblyInfo.cs') (Join-Path $PSScriptRoot 'ModelInspection.cs')
if($LASTEXITCODE -ne 0){throw 'Connection checker build failed'}
Write-Host ('BUILT '+$OutputPath)
