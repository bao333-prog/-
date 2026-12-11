param([string]$OriginalExe = (Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'OvenDesk-Board-Camera.exe'))
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $OriginalExe).Path
$build = Join-Path (Split-Path $PSScriptRoot -Parent) 'build'
[IO.Directory]::CreateDirectory($build) | Out-Null
$cameraZip = Join-Path $build 'Board.CameraRuntime.zip'
$assembly = [Reflection.Assembly]::Load([IO.File]::ReadAllBytes($source))
$resource = $assembly.GetManifestResourceStream('Board.CameraRuntime.zip')
if ($null -eq $resource) { throw '原版 EXE 缺少 Board.CameraRuntime.zip 资源。' }
try {
    $output = [IO.File]::Create($cameraZip)
    try { $resource.CopyTo($output) } finally { $output.Dispose() }
} finally { $resource.Dispose() }
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$sources = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.cs' | ForEach-Object FullName)
$exe = Join-Path $build 'OvenDesk-Board-Studio-2.1.1.exe'
& $compiler /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$exe" "/resource:$cameraZip,Board.CameraRuntime.zip" `
    /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /reference:System.Web.Extensions.dll `
    /reference:System.IO.Compression.dll /reference:System.IO.Compression.FileSystem.dll @sources
if ($LASTEXITCODE -ne 0) { throw '板端工作台编译失败。' }
$exe
