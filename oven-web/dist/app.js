'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const labels = ['南瓜','吐司','牛排','玉米','西兰花','鸡翅','芦笋','培根','三文鱼','整鸡','土豆','香肠','薯条','可颂'];
  const hasBridge = /^https?:$/.test(location.protocol) && /\/[a-f0-9]{32}\/$/.test(location.pathname) && location.hostname === '127.0.0.1';
  const state = { image:null, imageUrl:null, result:null, busy:false, probing:false, stream:null, cameraMode:false, ready:false, wantsPreview:false, preferred:'', cameraEpoch:0, opening:false, closed:false, edits:0, loading:0 };
  labels.forEach(name => $('ingredient').add(new Option(name,name)));
  $('ingredient').add(new Option('其他食材','__custom'));
  function message(text,type='') { $('message').textContent=text; $('message').className='message'+(type?' '+type:''); }
  function boardStatus(text,type) { $('board-status').textContent=text; $('board-dot').className='status-dot '+type; }
  async function api(route,body,timeout=95000) {
    if(!hasBridge) throw Error('请用配套的「启动网页版.cmd」打开页面，才能连接本机开发板。');
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeout);
    try {
      const response=await fetch(new URL(route,location.href),{method:'POST',body,signal:controller.signal,cache:'no-store',credentials:'same-origin'});
      const data=await response.json();
      if(!response.ok) throw Error(data.error||'请求失败，请重试。');
      return data;
    } catch(error) {
      if(error.name==='AbortError') throw Error('等待开发板响应超时，请检查连接后重试。');
      if(error instanceof TypeError) throw Error('本地连接服务已停止，请重新打开「启动网页版.cmd」。');
      throw error;
    } finally { clearTimeout(timer); }
  }
  async function checkBoard(explicit=false) {
    if(state.closed||state.probing||state.busy) return;
    if(!hasBridge) { boardStatus('网页界面已就绪 · 启动本地服务后可连接开发板','disconnected'); return; }
    state.probing=true; $('check-board').disabled=true;
    try {
      const data=await api('api/status',null,40000);
      if(!data.connected) throw Error(data.message||'未检测到开发板。');
      boardStatus('已连接  /  '+data.version+'  /  '+data.serial,'connected');
      if(explicit) message('开发板已就绪，可以拍照或选择图片进行识别。','success');
    } catch(error) {
      boardStatus('开发板未就绪  /  连接 USB&POWER 后可重新检查','disconnected');
      if(explicit) message(error.message,'error');
    } finally { state.probing=false; if(!state.closed) $('check-board').disabled=state.busy; }
  }
  function updateActions() {
    const locked=state.busy||state.closed;
    $('pick-image').disabled=$('open-camera').disabled=locked;
    $('identify').disabled=locked||!state.image;
    $('remove-image').disabled=locked||!state.image;
    $('check-board').disabled=locked||state.probing;
    $('capture').disabled=locked||!state.ready;
    $('camera-select').disabled=locked||!$('camera-select').options.length;
    $('toggle-camera').disabled=locked||state.opening;
    $('identify-text').textContent=state.busy?'正在等待开发板…':'识别当前图片';
    $('identify-spinner').hidden=!state.busy;
    $('save-result').disabled=locked||!state.result;
    validateForm();
  }
  function clearResult() {
    state.result=null; $('result-name').textContent='等待识别'; $('result-meta').textContent=state.image?'图片已就绪':'先获取一张食材图片';
    $('input-tag').hidden=true; $('model-input').hidden=true; $('tile-placeholder').hidden=false;
    const empty=document.createElement('div');empty.className='result-empty';for(let i=0;i<3;i++)empty.append(document.createElement('span'));$('candidates').replaceChildren(empty);
    $('ingredient').value='';$('custom-ingredient').value='';$('weight').value='';$('initial-state').value='冷藏';$('custom-field').hidden=true;
    resetSummary();updateActions();
  }
  function resetSummary() {
    $('preparation').className='preparation';
    $('preparation').innerHTML='<span class="prepare-icon"><svg><use href="#i-check"/></svg></span><p>确认食材信息后，<br>在这里查看准备摘要。</p>';
  }
  function setImage(image,url,name,keepCamera=false) {
    if(state.imageUrl?.startsWith('blob:')) URL.revokeObjectURL(state.imageUrl);
    state.image=image; state.imageUrl=url;
    $('source-image').src=url; $('source-image').hidden=keepCamera;
    $('empty-state').hidden=true;$('image-area').classList.add('has-image');
    $('source-info').textContent=name;$('image-size').textContent=image.width+' × '+image.height;
    $('source-tag').textContent=keepCamera?'已抓拍':'图片已就绪';
    clearResult();message(keepCamera?'已抓拍，正在发送到开发板…':'图片已就绪，点击「识别当前图片」。');
  }
  async function loadFile(file) {
    if(state.busy||state.closed) return;
    if(!file||!['image/jpeg','image/png','image/webp'].includes(file.type)) {message('请选择 JPG、PNG 或 WebP 格式的图片。','error');return;}
    if(file.size<=0||file.size>10*1024*1024) {message('图片不能为空，且大小需在 10 MB 以内。','error');return;}
    const token=++state.loading,url=URL.createObjectURL(file);
    try {
      const image=new Image();image.src=url;await image.decode();
      if(token!==state.loading||state.closed||state.busy) {URL.revokeObjectURL(url);return;}
      if(image.width>16000||image.height>16000||image.width*image.height>60000000) throw Error('图片分辨率过大，请先缩小图片。');
      switchToImage();setImage(image,url,file.name+'  ·  '+(file.size/1048576).toFixed(2)+' MB');
    } catch(error) { URL.revokeObjectURL(url);message(error.message==='The source image cannot be decoded.'?'无法读取这张图片，请选择其他图片。':error.message,'error'); }
  }
  function removeImage() {
    if(state.busy) return;
    ++state.loading;
    if(state.imageUrl?.startsWith('blob:')) URL.revokeObjectURL(state.imageUrl);
    state.image=state.imageUrl=null;$('source-image').removeAttribute('src');$('source-image').hidden=true;
    $('image-area').classList.remove('has-image');$('empty-state').hidden=state.cameraMode;
    $('source-info').textContent='选择图片，或切换到摄像头拍摄一张。';$('image-size').textContent='';$('source-tag').textContent='图片 / 摄像头';
    clearResult();message('图片已移除，可以重新选择或拍照。');
  }
  function pixelsForModel() {
    const tile=$('model-input'),ctx=tile.getContext('2d',{willReadFrequently:true}),image=state.image;
    const scale=224/Math.max(image.width,image.height),w=Math.max(1,Math.round(image.width*scale)),h=Math.max(1,Math.round(image.height*scale));
    ctx.fillStyle='#fff';ctx.fillRect(0,0,224,224);ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
    ctx.drawImage(image,Math.floor((224-w)/2),Math.floor((224-h)/2),w,h);
    tile.hidden=false;$('tile-placeholder').hidden=true;$('input-tag').hidden=false;
    const rgba=ctx.getImageData(0,0,224,224).data,rgb=new Uint8Array(150528);
    for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
    return rgb;
  }
  function validateResult(data) {
    if(!Array.isArray(data.candidates)||data.candidates.length!==14||new Set(data.candidates.map(c=>c.label)).size!==14) throw Error('开发板返回的食材类别不完整。');
    if(data.candidates.some(c=>!labels.includes(c.label)||!Number.isFinite(c.probability)||c.probability<0||c.probability>1)) throw Error('开发板返回了无效分数。');
    if(Math.abs(data.candidates.reduce((a,c)=>a+c.probability,0)-1)>1e-5) throw Error('开发板返回的分数未正确归一化。');
    if(!data.checkpoint||!data.version||!data.serial) throw Error('开发板没有返回模型标识。');
    return data;
  }
  function renderResult(data) {
    $('result-name').textContent=data.candidates[0].label;
    $('result-meta').textContent=data.version+'  ·  '+(data.milliseconds/1000).toFixed(2)+' 秒';
    $('result-meta').title='模型指纹：'+data.checkpoint;
    $('candidates').replaceChildren(...data.candidates.slice(0,3).map(candidate=>{
      const row=document.createElement('div');row.className='candidate';
      const line=document.createElement('div');line.className='candidate-line';
      const label=document.createElement('span');label.textContent=candidate.label;
      const percent=document.createElement('span');percent.textContent=(candidate.probability*100).toFixed(1)+'%';line.append(label,percent);
      const track=document.createElement('div');track.className='candidate-track';track.setAttribute('role','meter');track.setAttribute('aria-label',candidate.label);track.setAttribute('aria-valuemin','0');track.setAttribute('aria-valuemax','100');track.setAttribute('aria-valuenow',(candidate.probability*100).toFixed(1));
      const fill=document.createElement('div');fill.className='candidate-fill';fill.style.width=(candidate.probability*100)+'%';track.append(fill);row.append(line,track);return row;
    }));
  }
  async function identify() {
    if(state.busy||!state.image||state.closed) return;
    state.busy=true;state.result=null;const edit=state.edits;
    $('result-name').textContent='正在识别…';$('result-meta').textContent='由开发板模型计算';$('candidates').replaceChildren();updateActions();
    try {
      const pixels=pixelsForModel();message('图片已送出，正在等待开发板返回结果。');
      const data=validateResult(await api('api/classify',pixels));
      if(state.closed)return;
      state.result=data;renderResult(data);
      boardStatus('已连接  /  '+data.version+'  /  '+data.serial,'connected');
      if(edit===state.edits&&!$('ingredient').value) $('ingredient').value=data.candidates[0].label;
      message('识别完成。核对右侧食材后，即可确认信息。','success');
    } catch(error) {
      $('result-name').textContent='识别未完成';$('result-meta').textContent='检查连接后可重试，也可手动填写';
      boardStatus('开发板需检查  /  点击「检查连接」查看状态','disconnected');message(error.message,'error');
    } finally {state.busy=false;updateActions();}
  }
  function validateForm() {
    const text=$('weight').value.trim(),valid=!text||(/^\d+$/.test(text)&&Number(text)>=1&&Number(text)<=50000);
    $('weight').setAttribute('aria-invalid',String(!valid));$('weight-help').textContent=valid?'选填；允许 1–50000 克':'请输入 1–50000 之间的整数';$('weight-help').className='field-help'+(valid?'':' error');
    const name=$('ingredient').value==='__custom'?$('custom-ingredient').value.trim():$('ingredient').value;
    $('confirm').disabled=state.closed||state.busy||!state.image||!name||!valid;return {name,weight:text,valid};
  }
  function confirmIngredient(event) {
    event.preventDefault();const data=validateForm();if($('confirm').disabled)return;
    const content=document.createElement('p'),name=document.createElement('strong');name.textContent='已确认：'+data.name;content.append(name);
    content.append(document.createTextNode((data.weight?data.weight+' 克 · ':'')+$('initial-state').value));content.append(document.createElement('br'));
    content.append(document.createTextNode('请按烤箱说明书或食谱设置温度与时间。'));
    const icon=document.createElement('span');icon.className='prepare-icon';icon.innerHTML='<svg><use href="#i-check"/></svg>';
    $('preparation').replaceChildren(icon,content);$('preparation').className='preparation confirmed';
  }
  function saveResult() {
    if(!state.result)return;
    const form=validateForm(),data={...state.result,captured_at:new Date().toISOString(),ingredient:form.name,weight_grams:form.weight?Number(form.weight):null,initial_state:$('initial-state').value};
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='食材识别-'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  function stopTracks() {
    ++state.cameraEpoch;state.ready=false;
    if(state.stream)state.stream.getTracks().forEach(track=>track.stop());state.stream=null;
    $('camera-video').srcObject=null;$('camera-video').hidden=true;$('live-label').hidden=true;updateActions();
  }
  function cameraWait(text) { $('camera-wait').hidden=false;$('camera-wait').querySelector('p').textContent=text; }
  function switchToImage() {
    state.cameraMode=false;state.wantsPreview=false;stopTracks();$('camera-controls').hidden=true;$('camera-wait').hidden=true;
    $('image-area').classList.remove('camera-mode');$('source-image').hidden=!state.image;$('empty-state').hidden=!!state.image;
    $('open-camera').innerHTML='<svg><use href="#i-camera"/></svg>打开摄像头';$('source-heading').innerHTML='<span class="step">01</span> 获取食材图片';
  }
  async function deviceList() {
    if(!navigator.mediaDevices?.enumerateDevices)return [];
    const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
    const old=$('camera-select').value;
    $('camera-select').replaceChildren(...devices.map((d,i)=>new Option(d.label||'摄像头 '+(i+1),d.deviceId)));
    const active=state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
    $('camera-select').value=devices.some(d=>d.deviceId===active)?active:devices.some(d=>d.deviceId===old)?old:devices.some(d=>d.deviceId===state.preferred)?state.preferred:devices[0]?.deviceId||'';
    updateActions();return devices;
  }
  async function openCamera(deviceId='',prefer=true) {
    if(state.opening||state.closed)return;
    state.opening=true;state.wantsPreview=true;stopTracks();const epoch=state.cameraEpoch;
    cameraWait('正在打开摄像头，请允许浏览器访问。');$('toggle-camera').textContent='停止预览';updateActions();
    try {
      if(!navigator.mediaDevices?.getUserMedia)throw Error('当前浏览器无法访问摄像头，请使用 Chrome 或 Edge，并通过本地启动程序打开。');
      const open=id=>navigator.mediaDevices.getUserMedia({audio:false,video:id?{deviceId:{exact:id},width:{ideal:1280},height:{ideal:720}}:{width:{ideal:1280},height:{ideal:720}}});
      let stream=await open(deviceId);
      if(epoch!==state.cameraEpoch||!state.cameraMode||!state.wantsPreview){stream.getTracks().forEach(t=>t.stop());return;}
      state.stream=stream;const devices=await deviceList();
      const preferred=prefer&&devices.find(d=>/icspring/i.test(d.label));
      if(preferred&&preferred.deviceId!==stream.getVideoTracks()[0].getSettings().deviceId){stream.getTracks().forEach(t=>t.stop());state.stream=stream=await open(preferred.deviceId);}
      if(epoch!==state.cameraEpoch||!state.cameraMode||!state.wantsPreview){stream.getTracks().forEach(t=>t.stop());return;}
      state.preferred=stream.getVideoTracks()[0].getSettings().deviceId||deviceId;
      const video=$('camera-video');video.srcObject=stream;await video.play();
      if(epoch!==state.cameraEpoch)return;
      state.ready=true;video.hidden=false;$('camera-wait').hidden=true;$('live-label').hidden=false;
      $('camera-select').value=state.preferred;
      stream.getVideoTracks()[0].addEventListener('ended',()=>{
        if(state.stream!==stream)return;
        stopTracks();cameraWait('摄像头已断开，重新接入后会恢复预览。');message('摄像头已断开，旧的实时画面已清除。','error');
      },{once:true});
      message('实时预览中。对准食材后，点击「拍照并识别」。');
    } catch(error) {
      stopTracks();const descriptions={NotAllowedError:'摄像头权限未开启，请允许访问后重试。',NotFoundError:'未检测到摄像头，接入后将自动更新。',NotReadableError:'摄像头正在被占用，请关闭其他使用它的软件。',OverconstrainedError:'选中的摄像头已断开，请重新选择。'};
      const text=descriptions[error.name]||error.message;cameraWait(text);message(text,'error');$('toggle-camera').textContent='重新连接';
    } finally {state.opening=false;updateActions();}
  }
  async function showCamera() {
    if(state.busy)return;
    if(state.cameraMode){switchToImage();return;}
    state.cameraMode=true;state.wantsPreview=true;$('source-image').hidden=$('empty-state').hidden=true;$('image-area').classList.add('camera-mode');$('camera-controls').hidden=false;
    $('open-camera').innerHTML='<svg><use href="#i-image"/></svg>查看食材图片';$('source-heading').innerHTML='<span class="step">01</span> 拍摄食材图片';
    await openCamera(state.preferred);
  }
  async function capture() {
    if(state.busy||!state.ready)return;
    const video=$('camera-video');if(video.readyState<2||!video.videoWidth){message('尚未收到摄像头画面，请稍后再拍。','error');return;}
    const canvas=document.createElement('canvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);
    ++state.loading;const url=canvas.toDataURL('image/png');
    if(state.closed)return;setImage(canvas,url,'摄像头抓拍  ·  '+new Date().toLocaleTimeString('zh-CN'),true);await identify();
  }
  let deviceRefresh=false;
  async function changedDevices() {
    if(!state.cameraMode||state.opening||deviceRefresh||state.closed)return;deviceRefresh=true;
    try {
      const devices=await deviceList();
      if(state.preferred&&!devices.some(d=>d.deviceId===state.preferred)){
        if(state.stream)stopTracks();cameraWait('摄像头已断开，重新接入后会恢复预览。');
      }else if(!state.stream&&state.wantsPreview&&devices.length)await openCamera(state.preferred||$('camera-select').value,false);
    } catch{} finally{deviceRefresh=false;}
  }
  $('pick-image').onclick=()=>$('image-file').click();
  $('image-file').onchange=()=>{const file=$('image-file').files[0];if(file)loadFile(file);$('image-file').value='';};
  $('image-area').onclick=()=>{if(!state.image&&!state.cameraMode&&!state.busy)$('image-file').click();};
  $('image-area').onkeydown=event=>{if((event.key==='Enter'||event.key===' ')&&!state.cameraMode&&!state.busy){event.preventDefault();$('image-file').click();}};
  let dragDepth=0;
  window.addEventListener('dragover',event=>event.preventDefault());window.addEventListener('drop',event=>event.preventDefault());
  $('image-area').ondragenter=event=>{event.preventDefault();if(!state.busy&&event.dataTransfer.types.includes('Files')){dragDepth++;$('drop-overlay').hidden=false;}};
  $('image-area').ondragleave=()=>{if(--dragDepth<=0){dragDepth=0;$('drop-overlay').hidden=true;}};
  $('image-area').ondrop=event=>{event.preventDefault();dragDepth=0;$('drop-overlay').hidden=true;if(event.dataTransfer.files.length!==1)message('请一次拖入一张食材图片。','error');else loadFile(event.dataTransfer.files[0]);};
  $('remove-image').onclick=removeImage;$('identify').onclick=identify;$('check-board').onclick=()=>checkBoard(true);$('open-camera').onclick=showCamera;$('capture').onclick=capture;
  $('camera-select').onchange=()=>{state.preferred=$('camera-select').value;openCamera(state.preferred,false);};
  $('toggle-camera').onclick=()=>{if(state.stream){state.wantsPreview=false;stopTracks();cameraWait('预览已停止。点击「打开摄像头」可继续。');$('toggle-camera').textContent='打开摄像头';}else openCamera($('camera-select').value,false);};
  $('ingredient').onchange=()=>{state.edits++;$('custom-field').hidden=$('ingredient').value!=='__custom';resetSummary();validateForm();};
  ['weight','custom-ingredient','initial-state'].forEach(id=>{$(id).addEventListener(id==='initial-state'?'change':'input',()=>{resetSummary();validateForm();});});
  $('ingredient-form').onsubmit=confirmIngredient;$('save-result').onclick=saveResult;
  $('exit').onclick=()=>$('exit-dialog').showModal();$('cancel-exit').onclick=()=>$('exit-dialog').close();
  $('confirm-exit').onclick=async()=>{
    if(state.busy){$('exit-dialog').close();message('请等待当前识别完成后再退出。');return;}
    state.closed=true;state.wantsPreview=false;stopTracks();$('exit-dialog').close();
    if(hasBridge)await api('api/quit',null,5000).catch(()=>{});
    document.body.classList.add('service-closed');boardStatus('服务已退出，可以关闭此页面。','disconnected');message('如需继续使用，请重新打开「启动网页版.cmd」。');updateActions();
  };
  window.addEventListener('pagehide',()=>{state.wantsPreview=false;stopTracks();if(state.imageUrl?.startsWith('blob:'))URL.revokeObjectURL(state.imageUrl);});
  navigator.mediaDevices?.addEventListener('devicechange',changedDevices);
  setInterval(()=>{if(!state.closed){checkBoard();changedDevices();}},7000);
  setInterval(()=>{if(hasBridge&&!state.closed)api('api/ping',null,5000).catch(()=>{});},20000);
  clearResult();checkBoard();
})();
