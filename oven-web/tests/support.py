from pathlib import Path
import json,os,shutil,struct,subprocess,tempfile,time,urllib.request,urllib.error
ROOT=Path(__file__).resolve().parents[2]
FIXTURES=Path(__file__).resolve().parent/'fixtures'
def start(version='s30_base',wrong_model=False):
    work=Path(tempfile.mkdtemp(prefix='oven-web-test-'))
    app=work/'portable app';(app/'tools/adb').mkdir(parents=True)
    shutil.copy2(ROOT/'OvenDesk-Web.exe',app/'OvenDesk-Web.exe')
    csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(csc),'/nologo','/out:'+str(app/'tools/adb/adb.exe'),str(FIXTURES/'tests/FakeAdb.cs')],check=True)
    board=work/'board';board.mkdir()
    config=json.loads((FIXTURES/'versions.json').read_text(encoding='utf-8'))['versions'][version]
    ref=json.loads((FIXTURES/'models'/version/'records/reference.json').read_text(encoding='utf-8'))['examples'][0]
    env=os.environ.copy();env.update(OVEN_TEST_BOARD=str(board),OVEN_TEST_BASH='unused-in-client-mode',OVEN_TEST_CLIENT_MODEL='0'*64 if wrong_model else config['checkpoint_sha256'],OVEN_TEST_CLIENT_TOP1=ref['top1'],OVEN_TEST_CLIENT_SCORES=' '.join(struct.pack('>f',v).hex() for v in ref['logits']))
    endpoint=work/'endpoint.txt'
    process=subprocess.Popen([str(app/'OvenDesk-Web.exe'),'--serve-check',str(endpoint)],env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    deadline=time.monotonic()+15
    while not endpoint.exists():
        if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Host failed to start')
        time.sleep(.03)
    url=endpoint.read_text(encoding='utf-8-sig');origin=url.split('/',3)[:3];origin='/'.join(origin)
    return {'process':process,'url':url,'origin':origin,'work':work,'board':board,'reference':ref,'config':config}
def request(host,path='',body=None,headers=None,method=None):
    headers=headers or {}
    if body is not None:headers={'Origin':host['origin'],**headers}
    req=urllib.request.Request(host['url']+path,data=body,headers=headers,method=method)
    try:
        with urllib.request.urlopen(req,timeout=40) as response:return response.status,response.read(),dict(response.headers)
    except urllib.error.HTTPError as error:return error.code,error.read(),dict(error.headers)
def close(host):
    try:request(host,'api/quit',b'');host['process'].wait(timeout=10)
    except Exception:host['process'].kill();host['process'].wait()
