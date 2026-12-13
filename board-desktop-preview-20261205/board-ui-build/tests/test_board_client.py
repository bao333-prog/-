"""Offline integration checks. Compile isolated fake ADB; never access real USB."""
import json, math, os, shutil, struct, subprocess, tempfile, zipfile
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[2]
release=root/'OvenDesk-Board-Camera.exe'
original=Path(__file__).resolve().parent/'fixtures'
work=Path(tempfile.mkdtemp(prefix='oven-board-ui-test-'))
bundle=work/'portable path'/'app'
(bundle/'tools/adb').mkdir(parents=True)
board=work/'board'; board.mkdir()
shutil.copy2(release,bundle/release.name)
fake=(original/'tests/FakeAdb.cs').read_text(encoding='utf-8-sig')
fake=fake.replace('Console.WriteLine("List of devices attached\\nTEST_BOARD\\tdevice");', '''string mode=Environment.GetEnvironmentVariable("OVEN_TEST_STATE");
            if(mode=="offline") Console.WriteLine("List of devices attached");
            else if(mode=="multiple") Console.WriteLine("List of devices attached\\nTEST_BOARD\\tdevice\\nSECOND\\tdevice");
            else Console.WriteLine("List of devices attached\\nTEST_BOARD\\tdevice");''')
(work/'FakeAdb.cs').write_text(fake,encoding='utf-8-sig')
csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
subprocess.run([str(csc),'/nologo','/out:'+str(bundle/'tools/adb/adb.exe'),str(work/'FakeAdb.cs')],check=True)
env=os.environ.copy(); env.update(OVEN_TEST_BOARD=str(board),OVEN_TEST_BASH='unused-in-client-mode')
exe=bundle/release.name
result_file=work/'result.json'
def run(raw,success=True):
    p=subprocess.run([str(exe),'--check',str(raw),str(result_file)],env=env,timeout=40,creationflags=subprocess.CREATE_NO_WINDOW)
    assert (p.returncode==0)==success,result_file.read_text(encoding='utf-8')
    assert not list((board/'_tmp').glob('*')),'Remote image was not cleaned up'
    return json.loads(result_file.read_text(encoding='utf-8')) if success else result_file.read_text(encoding='utf-8')
versions=json.loads((original/'versions.json').read_text(encoding='utf-8'))['versions']
passed=[]
for key,version in versions.items():
    ref=json.loads((original/'models'/key/'records/reference.json').read_text(encoding='utf-8'))['examples'][0]
    raw=original/'models'/key/'board'/ref['file']
    env['OVEN_TEST_CLIENT_MODEL']=version['checkpoint_sha256']; env['OVEN_TEST_CLIENT_TOP1']=ref['top1']
    env['OVEN_TEST_CLIENT_SCORES']=' '.join(struct.pack('>f',v).hex() for v in ref['logits'])
    result=run(raw)
    assert result['checkpoint']==version['checkpoint_sha256']
    candidates=result['candidates']; assert len(candidates)==14 and candidates[0]['label']==ref['top1']
    assert abs(sum(c['probability'] for c in candidates)-1)<1e-12
    vals=[math.exp(v-max(ref['logits'])) for v in ref['logits']]
    expected=dict(zip(version['class_names'],[v/sum(vals) for v in vals]))
    assert max(abs(c['probability']-expected[c['label']]) for c in candidates)<1e-6
    passed.append('scores_and_automatic_version_'+key)
env['OVEN_TEST_CLIENT_MODEL']='0'*64; run(raw,False); passed.append('unknown_checkpoint_rejected')
env['OVEN_TEST_CLIENT_MODEL']=version['checkpoint_sha256']
for state in ['offline','multiple']:
    env['OVEN_TEST_STATE']=state; run(raw,False); passed.append(state+'_devices_rejected')
env.pop('OVEN_TEST_STATE')
good=env['OVEN_TEST_CLIENT_SCORES']
for invalid in ['00000000',' '.join(['7fc00000']*14)]:
    env['OVEN_TEST_CLIENT_SCORES']=invalid; run(raw,False)
env['OVEN_TEST_CLIENT_SCORES']=good; passed.append('malformed_and_nan_scores_rejected')
short=work/'short.raw'; short.write_bytes(b'bad'); run(short,False); passed.append('invalid_rgb_length_rejected')
for size in [(448,224),(224,448),(224,224)]:
    image=work/('color-%sx%s.png'%size); Image.new('RGB',size,(255,0,0)).save(image)
    raw_file=work/'prepared.raw'
    subprocess.run([str(exe),'--preprocess',str(image),str(raw_file)],check=True,timeout=20)
    data=raw_file.read_bytes(); assert len(data)==224*224*3
    at=lambda x,y:data[(y*224+x)*3:(y*224+x)*3+3]
    assert at(112,112)==b'\xff\x00\x00'
    if size[0]>size[1]: assert at(112,0)==at(112,223)==b'\xff\xff\xff'
    if size[1]>size[0]: assert at(0,112)==at(223,112)==b'\xff\xff\xff'
passed.append('letterbox_rgb_224_landscape_portrait_square')
print(json.dumps({'passed':passed,'physical_board_tested':False,'test_root':str(work)},ensure_ascii=True),flush=True)
(root/'board-ui-build/test-report.json').write_text(json.dumps({'passed':passed,'physical_board_tested':False},indent=2),encoding='utf-8')
