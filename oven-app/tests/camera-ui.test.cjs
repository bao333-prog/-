// 单卡版网页（frontend/inference.js）的快速模式开关与连续识别交互测试。
// 旧版测试引用的 frontend/camera.js 已在单卡版中移除，这里改为直接加载 inference.js。
const {test}=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');

function setup({quick=false}={}){
  const elements=new Map();let clock=1_000_000,predicts=0,captures=0;const intervals=new Map();let iid=0;
  function classList(){const s=new Set();return {add:(...a)=>a.forEach(x=>s.add(x)),remove:(...a)=>a.forEach(x=>s.delete(x)),toggle:(x,f)=>{const on=f===undefined?!s.has(x):!!f;on?s.add(x):s.delete(x);return on;},contains:x=>s.has(x)};}
  function make(id){return {id,hidden:false,disabled:false,checked:false,value:'',textContent:'',innerHTML:'',src:'',open:false,style:{},dataset:{},classList:classList(),
    attrs:{},setAttribute(k,v){this.attrs[k]=String(v);},getAttribute(k){return this.attrs[k];},events:{},addEventListener(n,f){(this.events[n]||=[]).push(f);},
    replaceChildren(){},add(){},append(){},focus(){},click(){},showModal(){},close(){},contains:()=>false,play:async()=>{},readyState:2,videoWidth:1280,videoHeight:720,offsetWidth:1};}
  const $=id=>{if(!elements.has(id))elements.set(id,make(id));return elements.get(id);};
  $('stage-empty').classList.add('on');$('loop-interval').value='3';$('state').value='冷藏';$('loop-panel').hidden=true;
  const store=new Map();if(quick){const d=new Date(clock);store.set('箱见.quickmode.v1',d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0'));}
  const document={hidden:false,getElementById:$,createElement:()=>make(null),addEventListener(){},
    querySelector:sel=>sel==='.stage.on'?[...elements.values()].find(e=>e.id&&e.id.startsWith('stage-')&&e.classList.contains('on'))||null:null,querySelectorAll:()=>[]};
  class FakeDate extends Date{constructor(...a){super(...(a.length?a:[clock]));}static now(){return clock;}}
  const stream={getTracks:()=>[],getVideoTracks:()=>[{getSettings:()=>({deviceId:'usb',width:1280,height:720})}]};
  class CameraSession{constructor(m,on){this.on=on;}async start(){this.stream=stream;this.on('connected','ok',stream);}stop(msg){this.on('stopped',msg||'');}}
  const window={isSecureContext:true,addEventListener(){},
    browserModel:{info:async()=>({classes:['南瓜','土豆'],threshold:.8,name:'m',version:'v',size:224}),predict:async()=>{predicts++;return {candidates:[{name:'土豆',confidence:.9},{name:'南瓜',confidence:.1}],uncertain:false};}},
    ovenCamera:{CameraSession,profile:{preferredDeviceLabel:'icspring camera'},captureFrame:async()=>{captures++;return {type:'image/jpeg',size:100};}}};
  class Img{set src(v){}async decode(){}get naturalWidth(){return 1280;}get naturalHeight(){return 720;}}
  const ctx=vm.createContext({window,document,navigator:{mediaDevices:{getUserMedia:async()=>stream,enumerateDevices:async()=>[],addEventListener(){}}},
    localStorage:{getItem:k=>store.has(k)?store.get(k):null,setItem:(k,v)=>store.set(k,String(v)),removeItem:k=>store.delete(k)},
    Option:class{constructor(t,v){this.text=t;this.value=v;}},Image:Img,URL:{createObjectURL:()=>'blob:x',revokeObjectURL(){}},
    Date:FakeDate,Math,JSON,Number,String,Array,Object,Promise,Error,AbortController,Blob,
    setTimeout:(f)=>setImmediate(f),clearTimeout(){},setInterval:(f)=>{const id=++iid;intervals.set(id,f);return id;},clearInterval:id=>intervals.delete(id),
    requestAnimationFrame:f=>f(),confirm:()=>true,location:{protocol:'https:'}});
  ctx.window.browserModel&&(ctx.window=window);
  vm.runInContext(fs.readFileSync(require.resolve('../frontend/inference.js'),'utf8'),ctx);
  const settle=async()=>{for(let i=0;i<30;i++)await new Promise(r=>setImmediate(r));};
  const advance=async ms=>{clock+=ms;for(const f of [...intervals.values()])f();await settle();};
  const stageOn=()=>[...elements.values()].find(e=>e.id&&e.id.startsWith('stage-')&&e.classList.contains('on'))?.id;
  return {$,store,settle,advance,stageOn,predicts:()=>predicts,captures:()=>captures,records:()=>JSON.parse(store.get('箱见.records.v1')||'[]'),intervals};
}
async function openCamera(s){s.$('shoot').onclick();await s.settle();await s.$('camera-connect').onclick();await s.settle();}
async function startLoop(s){s.$('camera-continuous').checked=true;s.$('camera-continuous').onchange({target:s.$('camera-continuous')});await s.settle();}

test('topbar quick-mode switch is always available and toggles on/off with visible state',async()=>{
  const s=setup();await s.settle();
  assert.equal(s.$('quick-toggle').getAttribute('aria-checked'),'false');
  s.$('quick-toggle').onclick();
  assert.equal(s.$('quick-toggle').getAttribute('aria-checked'),'true');
  assert.match(s.$('quick-toggle-text').textContent,/开/);
  assert.equal(s.$('quick-row-btn').textContent,'关闭');
  s.$('quick-toggle').onclick();
  assert.equal(s.$('quick-toggle').getAttribute('aria-checked'),'false');
  assert.ok(!s.store.has('箱见.quickmode.v1'));
  s.$('quick-toggle').onclick();s.$('quick-off-inline').onclick();
  assert.equal(s.$('quick-toggle').getAttribute('aria-checked'),'false');
});

test('continuous mode keeps the live camera stage, shows inline result and a countdown before the next frame',async()=>{
  const s=setup();await s.settle();await openCamera(s);
  assert.equal(s.$('cam-live-badge').hidden,false);
  await startLoop(s);
  assert.equal(s.stageOn(),'stage-camera');
  assert.equal(s.predicts(),1);
  assert.equal(s.$('loop-panel').hidden,false);
  assert.equal(s.$('loop-name').textContent,'土豆');
  assert.match(s.$('loop-state').textContent,/3 秒后自动拍摄/);
  await s.advance(1500);
  assert.match(s.$('loop-state').textContent,/2 秒后/);
  assert.equal(s.predicts(),1);
  await s.advance(1600);
  assert.equal(s.predicts(),2);
  assert.equal(s.stageOn(),'stage-camera');
  assert.match(s.$('loop-count').textContent,/2 张/);
});

test('pause stops automatic capture, resume restarts the countdown, and save records the frame',async()=>{
  const s=setup();await s.settle();await openCamera(s);await startLoop(s);
  s.$('loop-save').onclick();
  assert.equal(s.records().length,1);assert.equal(s.records()[0].name,'土豆');
  s.$('loop-pause').onclick();
  assert.equal(s.$('loop-pause').textContent,'继续');
  await s.advance(10000);assert.equal(s.predicts(),1);
  s.$('loop-pause').onclick();
  assert.match(s.$('loop-state').textContent,/秒后自动拍摄/);
  await s.advance(3100);assert.equal(s.predicts(),2);
});

test('"改一下" pauses the loop, and confirming a correction returns to the live camera instead of the done page',async()=>{
  const s=setup();await s.settle();await openCamera(s);await startLoop(s);
  s.$('loop-fix').onclick();await s.settle();
  assert.equal(s.stageOn(),'stage-result');
  assert.equal(s.$('loop-pause').textContent,'继续');
  s.$('fix-select').onchange({target:{value:'南瓜'}});
  s.$('confirm').onclick();await s.settle();
  assert.equal(s.stageOn(),'stage-camera');
  assert.equal(s.records()[0].name,'南瓜');
  assert.equal(s.$('camera-continuous').checked,true);
  await s.advance(10000);assert.equal(s.predicts(),1);
});

test('quick mode auto-saves every continuous frame without stopping the loop',async()=>{
  const s=setup({quick:true});await s.settle();await openCamera(s);await startLoop(s);
  assert.equal(s.records().length,1);
  await s.advance(3100);
  assert.equal(s.records().length,2);
  assert.equal(s.stageOn(),'stage-camera');
  assert.match(s.$('loop-saved').textContent,/自动保存/);
});
