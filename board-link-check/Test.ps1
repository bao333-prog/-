param()
$ErrorActionPreference='Stop'
$csc=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$source=@('CheckWindow.cs','Diagnostics.cs','WindowsUsb.cs','AppRuntime.cs','ModelInspection.cs','AssemblyInfo.cs','tests\ModelTests.cs','tests\DiagnosisTests.cs') | ForEach-Object {Join-Path $PSScriptRoot $_}
foreach($main in @('ModelTests','DiagnosisTests')){
    $output=Join-Path $env:TEMP ('Luckfox-'+$main+'-'+[Guid]::NewGuid().ToString('N')+'.exe')
    & $csc /nologo /target:exe /platform:x64 /codepage:65001 ('/main:'+$main) ('/out:'+$output) /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Management.dll /r:System.Web.Extensions.dll /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll @source
    if($LASTEXITCODE -ne 0){throw 'Test compilation failed'}
    & $output
    if($LASTEXITCODE -ne 0){throw ('Test failed: '+$main)}
}
