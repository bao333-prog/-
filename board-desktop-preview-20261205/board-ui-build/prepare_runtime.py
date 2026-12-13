"""Extract the reference camera panel and bundle capture/decode tools, never a model."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent.parent
dest=root/'board-ui-build'
camera=(root/'oven-desk-build/Camera.cs').read_text(encoding='utf-8-sig')
panel=camera[:camera.index('internal sealed partial class OvenDesk')]+camera[camera.index('internal sealed class CameraPanel'):]
panel=panel.replace('Width = 210','Width = 235')
panel=panel.replace('if (index < 0)\n            index = available.FindIndex', 'if (index < 0)\n            index = available.FindIndex(device => device.Name.IndexOf("icspring", StringComparison.OrdinalIgnoreCase) >= 0);\n        if (index < 0)\n            index = available.FindIndex')
(dest/'CameraPanel.cs').write_text(panel,encoding='utf-8-sig')
(dest/'CameraDevices.cs').write_bytes((root/'oven-desk-build/CameraDevices.cs').read_bytes())
decode='''from PIL import Image, ImageOps
import sys
with Image.open(sys.argv[1]) as image:
    if image.width > 16000 or image.height > 16000 or image.width*image.height > 60000000:
        raise ValueError("Image dimensions too large")
    ImageOps.exif_transpose(image).convert("RGBA").save(sys.argv[2])
'''
with zipfile.ZipFile(root/'oven-desk-build/DesktopCamera.zip') as source, zipfile.ZipFile(dest/'CameraRuntime.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as output:
    for info in source.infolist():
        path=info.filename
        if path.startswith('packages/'):
            module=path.split('/')[1]
            keep=module in {'cv2','numpy','numpy.libs','PIL'} or module.startswith(('numpy-','pillow-'))
        else:
            keep=path.startswith('DLLs/') or path in {'python.exe','python314.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt','stdlib.zip','python314._pth','camera_worker.py'}
        if keep and not info.is_dir(): output.writestr(info,source.read(path),compress_type=zipfile.ZIP_DEFLATED)
    output.writestr('decode_image.py',decode)
    for path in (root/'handoff/Oven_Handoff_20261203/tools/adb').iterdir():
        if path.is_file(): output.write(path,'tools/adb/'+path.name)
with zipfile.ZipFile(dest/'CameraRuntime.zip') as z:
    assert not any(any(bad in n.lower() for bad in ['food.onnx','model.pt','weights.f32','onnxruntime','infer_desktop','torch']) for n in z.namelist())
    assert z.testzip() is None
print('CAMERA_ONLY_RUNTIME_READY', (dest/'CameraRuntime.zip').stat().st_size, flush=True)
