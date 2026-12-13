param([string]$OutputPath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'OvenDesk-Board-Camera-Dev.exe'))
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$runtime=Join-Path $PSScriptRoot 'CameraRuntime.zip'
if (!(Test-Path -LiteralPath $runtime)) {
    $release=Join-Path (Split-Path -Parent $PSScriptRoot) 'OvenDesk-Board-Camera.exe'
    if (!(Test-Path -LiteralPath $release)) { throw 'Keep the delivered EXE beside the source directory to restore the camera runtime.' }
    $assembly=[Reflection.Assembly]::Load([IO.File]::ReadAllBytes([IO.Path]::GetFullPath($release)))
    $stream=$assembly.GetManifestResourceStream('Board.CameraRuntime.zip')
    $file=[IO.File]::Create($runtime)
    try { $stream.CopyTo($file) } finally { $file.Dispose(); $stream.Dispose() }
}
$csc=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$arguments=@('/nologo','/target:winexe','/platform:x64','/optimize+','/codepage:65001','/r:System.Windows.Forms.dll','/r:System.Drawing.dll','/r:System.Web.Extensions.dll','/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll',('/resource:'+$runtime+',Board.CameraRuntime.zip'),('/out:'+$OutputPath))
$arguments+=@('BoardDesk.cs','BoardClient.cs','AppRuntime.cs','CameraPanel.cs','CameraDevices.cs') | ForEach-Object {Join-Path $PSScriptRoot $_}
& $csc @arguments
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
Write-Host ('BUILT '+$OutputPath)
