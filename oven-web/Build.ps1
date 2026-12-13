param([string]$OutputPath=(Join-Path (Split-Path -Parent $PSScriptRoot) 'OvenDesk-Web.exe'))
$ErrorActionPreference='Stop'
$payload=Join-Path $PSScriptRoot 'AdbRuntime.zip'
if(!(Test-Path -LiteralPath $payload)) {
    $release=Join-Path (Split-Path -Parent $PSScriptRoot) 'OvenDesk-Web.exe'
    if(!(Test-Path -LiteralPath $release)){throw 'Keep the delivered web launcher beside the oven-web directory.'}
    $assembly=[Reflection.Assembly]::Load([IO.File]::ReadAllBytes($release))
    $stream=$assembly.GetManifestResourceStream('Web.Adb.zip');$file=[IO.File]::Create($payload)
    try{$stream.CopyTo($file)}finally{$file.Dispose();$stream.Dispose()}
}
$csc=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$argsList=@('/nologo','/target:winexe','/platform:x64','/optimize+','/codepage:65001','/r:System.Windows.Forms.dll','/r:System.Web.Extensions.dll','/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll',('/out:'+$OutputPath),('/resource:'+$payload+',Web.Adb.zip'))
foreach($asset in @('index.html','styles.css','app.js','icon.svg')){$argsList+=('/resource:'+(Join-Path $PSScriptRoot ('dist\'+$asset))+',Web.'+$asset)}
foreach($source in @('WebHost.cs','AppRuntime.cs','BoardClient.cs')){$argsList+=(Join-Path $PSScriptRoot ('server\'+$source))}
& $csc @argsList
if($LASTEXITCODE -ne 0){throw 'Web launcher build failed'}
Write-Host ('BUILT '+$OutputPath)
