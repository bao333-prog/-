from pathlib import Path
import hashlib,json,shutil,subprocess,tempfile,zipfile
root=Path(__file__).resolve().parent.parent
source=root/'oven-web'; exe=root/'OvenDesk-Web.exe'
test=Path(tempfile.mkdtemp(prefix='oven-web-source-build-'))
(test/'oven-web').mkdir();shutil.copy2(exe,test/exe.name)
shutil.copy2(source/'Build.ps1',test/'oven-web/Build.ps1')
shutil.copytree(source/'dist',test/'oven-web/dist')
shutil.copytree(source/'server',test/'oven-web/server')
subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(test/'oven-web/Build.ps1'),'-OutputPath',str(test/'OvenDesk-Web-Dev.exe')],check=True,timeout=90)
assert (test/'OvenDesk-Web-Dev.exe').is_file()
report=json.loads((source/'test-report.json').read_text(encoding='utf-8'))
report.update(browser_verified=['file_chooser_upload','model_candidates_display','manual_ingredient_correction','weight_validation','custom_ingredient','summary_invalidation','JSON_export_14_classes','remove_image_resets_actions'],responsive_layouts={'390px':'single_column_no_horizontal_overflow','1280px':'two_columns_no_horizontal_overflow'},source_rebuild='passed_from_delivered_resource',full_page_screenshot='capture_timed_out',physical_board_tested=False,hardware_camera_tested=False)
(source/'test-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
launcher='@echo off\r\nstart "" "%~dp0OvenDesk-Web.exe"\r\n'
(root/'启动网页版.cmd').write_bytes(launcher.encode('ascii'))
files=[(exe,'OvenDesk-Web.exe')]
for directory in ['dist','server','tests']:
    files.extend((p,'oven-web/'+p.relative_to(source).as_posix()) for p in (source/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.exe','.pyc'})
for name in ['Build.ps1','README.md','AGENTS.md','test-report.json']:
    files.append((source/name,'oven-web/'+name))
def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
manifest={'algorithm':'SHA256','files':[{'path':name,'bytes':path.stat().st_size,'sha256':digest(path)} for path,name in files]}
archive=root/'OvenDesk-Web-20261206.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path,name in files:z.write(path,'OvenDesk-Web-20261206/'+name,compress_type=zipfile.ZIP_STORED if path.suffix=='.exe' else zipfile.ZIP_DEFLATED)
    z.writestr('OvenDesk-Web-20261206/启动网页版.cmd',launcher.encode('ascii'))
    z.writestr('OvenDesk-Web-20261206/README.md',(source/'README.md').read_text(encoding='utf-8'))
    z.writestr('OvenDesk-Web-20261206/AGENTS.md',(source/'AGENTS.md').read_text(encoding='utf-8'))
    z.writestr('OvenDesk-Web-20261206/SHA256SUMS.json',json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'exe':str(exe),'zip':str(archive),'zip_bytes':archive.stat().st_size,'exe_sha256':digest(exe),'source_build':'passed','zip_crc':'passed'}),flush=True)
