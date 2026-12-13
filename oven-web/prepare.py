from pathlib import Path
import shutil,zipfile
root=Path(__file__).resolve().parent.parent
shutil.copy2(root/'board-ui-build/BoardClient.cs',root/'oven-web/server/BoardClient.cs')
with zipfile.ZipFile(root/'oven-web/AdbRuntime.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in (root/'handoff/Oven_Handoff_20261203/tools/adb').iterdir():
        if p.is_file():z.write(p,'tools/adb/'+p.name)
for p in (root/'oven-web').rglob('*.ps1'):p.write_text(p.read_text(encoding='utf-8-sig'),encoding='utf-8-sig')
print('WEB_ADB_PAYLOAD_READY')
