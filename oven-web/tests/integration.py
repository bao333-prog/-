import json,math
from pathlib import Path
from support import start,request,close,FIXTURES,ROOT
passed=[]
for key in ['s30_base','s30_280']:
    host=start(key)
    try:
        for asset,mime in [('', 'text/html'),('styles.css','text/css'),('app.js','text/javascript'),('icon.svg','image/svg+xml')]:
            status,data,headers=request(host,asset);assert status==200 and len(data)>50 and headers['Content-Type'].startswith(mime)
            assert headers['X-Frame-Options']=='DENY'
        state=json.loads(request(host,'api/status',b'')[1]);assert state['connected'] and state['checkpoint']==host['config']['checkpoint_sha256']
        raw=(FIXTURES/'models'/key/'board'/host['reference']['file']).read_bytes()
        status,data,_=request(host,'api/classify',raw);result=json.loads(data);assert status==200,result
        candidates=result['candidates'];assert len(candidates)==14 and candidates[0]['label']==host['reference']['top1']
        values=[math.exp(v-max(host['reference']['logits'])) for v in host['reference']['logits']]
        expected=dict(zip(host['config']['class_names'],[v/sum(values) for v in values]))
        assert max(abs(c['probability']-expected[c['label']]) for c in candidates)<1e-6
        assert not list((host['board']/'_tmp').glob('*'))
        assert request(host,'api/classify',b'invalid')[0]==400
        assert request(host,'api/classify',raw,{'Origin':'https://unrelated.invalid'})[0]==403
        assert request(host,'api/ping',b'',{'Host':'unrelated.invalid'})[0]==404
        assert request(host,'../server/BoardClient.cs')[0]==404
        assert request(host,'api/status',None,method='GET')[0]==404
        assert request(host,'api/ping',b'')[0]==200
        passed.append(key+'_HTTP_model_scores_cleanup_and_request_boundaries')
    finally:close(host)
host=start(wrong_model=True)
try:
    status,data,_=request(host,'api/status',b'');assert status==200 and json.loads(data)['connected'] is False
    raw=(FIXTURES/'models/s30_base/board/sample_rgb.raw').read_bytes()
    assert request(host,'api/classify',raw)[0]==502
    passed.append('unknown_model_rejected')
finally:close(host)
report={'date':'2026-12-06','passed':passed,'physical_board_tested':False,'hardware_camera_tested':False}
(ROOT/'oven-web/test-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
