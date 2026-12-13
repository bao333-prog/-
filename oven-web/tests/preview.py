from support import start,request,close,ROOT
host=start()
try:
    assert request(host)[0]==200
    (ROOT/'oven-web/preview-url.txt').write_text(host['url'],encoding='utf-8')
    print('LOCAL_URL='+host['url'],flush=True)
    host['process'].wait()
finally:
    if host['process'].poll() is None:close(host)
