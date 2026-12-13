/* 箱见 · 应用胶水层。引擎（browser-model / model-contract / camera-session）不在此文件内。
   浏览器模式：window.browserModel 存在（GitHub Pages 静态版）。
   服务模式：POST /api/predict（oven-app Flask 版）。 */
(() => {
'use strict';
const $ = id => document.getElementById(id);
const mode = window.browserModel ? 'browser' : 'server';
const STORE = '箱见.records.v1', GUIDE_KEY = '箱见.guide.v1', CAM_KEY = 'oven-camera-device', QUICK_KEY = '箱见.quickmode.v1';
const BUSY_MIN = 600, STAGE_MS = 120;

let meta = null, classes = [], threshold = 0.8;
let activeJob = null, objectUrl = null, busy = false, lastData = null, uncertainFlag = false;
let source = 'file';
let pendingFeedback = '', viewRecordTs = null; // 本次识别的反馈 / 本次识别对应记录的 ts（重复确认时原地更新，不产生重复记录）
let records = [];
try { records = JSON.parse(localStorage.getItem(STORE) || '[]'); if (!Array.isArray(records)) records = []; } catch { records = []; }

/* ---------- 基础 UI ---------- */
function toast(text) {
  const el = $('toast'); el.textContent = text; el.classList.add('show');
  clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 2400);
}
let stageTimer;
function setStage(name) {
  clearTimeout(stageTimer);
  const cur = document.querySelector('.stage.on');
  const next = $('stage-' + name);
  if (cur === next) { cur.classList.remove('leave'); return; }
  const swap = () => {
    if (cur) cur.classList.remove('on', 'leave');
    next.classList.add('on', 'enter');
    if (name === 'camera') window.scrollTo?.(0, 0);
    requestAnimationFrame(() => requestAnimationFrame(() => next.classList.remove('enter')));
  };
  if (cur) { cur.classList.add('leave'); stageTimer = setTimeout(swap, STAGE_MS); } else swap();
}
function err(where, message) {
  if (where === 'camera') { $('camera-status').textContent = message; }
  else { $('err-empty').textContent = message; }
}
function clearErr() { $('err-empty').textContent = ''; }

/* ---------- 阶段切换动画的入场子元素由 CSS .rise 处理 ---------- */

/* ---------- 模型信息 ---------- */
async function loadInfo() {
  try {
    if (mode === 'browser') {
      meta = await window.browserModel.info();
      classes = meta.classes; threshold = meta.threshold;
    } else {
      const r = await fetch('/api/classes', { cache: 'no-cache' });
      if (!r.ok) throw Error('无法读取模型信息');
      const d = await r.json();
      if (!Array.isArray(d.classes) || !d.classes.length) throw Error('模型类别列表为空');
      classes = d.classes; threshold = 0.8;
      meta = { name: d.name || '本机食材分类模型', version: d.version || d.model || '', size: 224 };
    }
    $('pop-count').textContent = classes.length;
    $('pop-classes').textContent = classes.join('、') + '。';
    $('pop-tech').textContent = (meta.name || '') + ' · ' + (meta.version || '') +
      ' · letterbox ' + (meta.size || 224) + '×' + (meta.size || 224) + ' · 判定阈值 ' + threshold +
      ' · ' + (mode === 'browser' ? '浏览器 WASM 推理' : '本机服务推理');
    $('footer-tech').textContent = mode === 'browser'
      ? '识别在你的浏览器内完成（ONNX Runtime Web），图片不经过任何服务器；该模式用于演示，推理耗时与目标设备无关。识别给出的把握程度是模型输出的概率，不是准确率——所以每次结果都请你亲自确认。'
      : '识别由你这台电脑上的本机服务完成，图片即时处理、不保存；推理耗时为当前设备实测，不代表目标嵌入式设备（RK3506）的性能。把握程度是模型输出的概率，不是准确率——所以每次结果都请你亲自确认。';
    $('boot-retry').hidden = true;
    const select = $('fix-select');
    select.replaceChildren(new Option('请选择', ''));
    for (const name of classes) select.add(new Option(name, name));
    select.add(new Option('都不认识，手动输入…', '__manual'));
  } catch (error) {
    $('pop-tech').textContent = '模型信息读取失败';
    if (location.protocol === 'file:') {
      err('file', '这个页面是被直接双击打开的，浏览器不允许这样读取模型文件。请在这个文件夹里运行「python3 -m http.server 8000」，然后用浏览器打开 http://localhost:8000 。');
    } else {
      err('file', '模型信息没有加载出来，请检查网络后重试。');
      $('boot-retry').hidden = false;
    }
  }
}

/* ---------- 文件校验与入口 ---------- */
const ALLOWED = ['image/jpeg', 'image/png', 'image/webp'];
const STAGE_PCT = { '正在加载模型': 30, '正在处理图片': 55, '正在识别食材': 82 };
// 拍照、解码和推理共用同一个任务。关闭或暂停后，旧任务不能再换页、保存或覆盖缩略图。
function cancelCameraJob() {
  if (activeJob?.src !== 'camera') return;
  activeJob.controller.abort();
  activeJob = null;
  busy = false;
}
async function handleFile(input, src) {
  if (busy || !input) return;
  clearErr();
  const controller = new AbortController();
  const job = activeJob = {src, controller};
  const inline = src === 'camera' && loopOn;
  let url, timer;
  busy = true;
  camUi();
  try {
    const file = typeof input === 'function' ? await input() : input;
    if (job !== activeJob) return;
    if (!ALLOWED.includes(file.type)) throw Error('请选择 JPG、PNG 或 WebP 格式的图片。');
    if (!file.size || file.size > 10 * 1024 * 1024) throw Error('图片大小需在 0 到 10 MB 之间。');
    url = URL.createObjectURL(file);
    const probe = new Image(); probe.src = url;
    try { await probe.decode(); } catch { throw Error('这张图片读不出来，换一张试试。'); }
    if (job !== activeJob) return;
    if (probe.naturalWidth * probe.naturalHeight > 20000000) throw Error('图片像素超过两千万，请缩小后再试。');
    if (inline) {
      $('loop-state').textContent = '正在识别第 ' + (loopCount + 1) + ' 张…';
      $('loop-bar').style.width = '100%';
    } else {
      $('busy-photo').src = url;
      $('busy-bar').style.width = '8%';
      $('busy-text').textContent = '正在准备…';
      setStage('busy');
    }
    const started = Date.now();
    timer = setTimeout(() => controller.abort(), mode === 'browser' ? 120000 : 30000);
    let data;
    if (mode === 'browser') {
      data = await window.browserModel.predict(file, controller.signal, t => {
        if (job !== activeJob) return;
        if (inline) {
          $('loop-state').textContent = '第 ' + (loopCount + 1) + ' 张 · ' + t + '…';
          return;
        }
        if (STAGE_PCT[t]) $('busy-bar').style.width = STAGE_PCT[t] + '%';
        $('busy-text').textContent = t + '…';
      });
    } else {
      $('busy-bar').style.width = '40%';
      $('busy-text').textContent = '正在识别食材…';
      const body = new FormData(); body.append('image', file);
      const r = await fetch('/api/predict', { method: 'POST', body, signal: controller.signal });
      data = await r.json();
      if (!r.ok) throw Error(data.error || '识别失败');
    }
    const wait = inline ? 0 : Math.max(0, BUSY_MIN - (Date.now() - started));
    if (wait) await new Promise(res => setTimeout(res, wait));
    if (job !== activeJob) return;
    if (controller.signal.aborted) throw Error('识别超时，请重试。');
    if (!Array.isArray(data.candidates) || !data.candidates.length ||
        data.candidates.some(c => typeof c.name !== 'string' || !Number.isFinite(c.confidence) || c.confidence < 0 || c.confidence > 1)) {
      throw Error('识别结果无效，请重试');
    }
    if (!inline) {
      $('busy-bar').style.width = '100%';
      $('busy-text').textContent = '识别完成';
      await new Promise(res => setTimeout(res, 160));
      if (job !== activeJob) return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = url; url = null; source = src;
    lastData = data; uncertainFlag = data.uncertain === undefined ? data.candidates[0].confidence < threshold : !!data.uncertain;
    renderQuickUI();
    if (inline) showLoopResult();
    else showResult();
  } catch (error) {
    if (job !== activeJob) return;
    let message;
    if (error.name === 'AbortError') message = '识别超时，请重试';
    else if (/Load failed|Failed to fetch|NetworkError|NetworkError when attempting to fetch resource/i.test(error.message || '')) {
      message = '网络加载失败。如果页面是直接双击打开的，请改用本地服务器打开；否则检查网络后重试。';
    } else message = error.message || '识别失败，请重试。';
    err(src, message);
    if (src === 'camera') stopLoop('已停止连续识别。' + message);
    setStage(src === 'camera' ? 'camera' : 'empty');
  } finally {
    if (url) URL.revokeObjectURL(url);
    clearTimeout(timer);
    if (job === activeJob) { activeJob = null; busy = false; camUi(); }
  }
}

/* ---------- 结果展示 ---------- */
function setGuess(name, manual) {
  const el = $('guess-name');
  el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop');
  el.textContent = name;
  $('manual-tag').hidden = !manual;
  $('guess-lead').textContent = manual ? '更正为——' : '最可能是——';
  $('meter').style.display = manual ? 'none' : '';
  if (manual && quickOn()) autoSave();
}
/* 连续识别中暂停（保留开关状态，便于「继续」） */
function holdLoop() { if (loopOn && !loopPaused) pauseLoop(); }
function resetPanels() {
  for (const id of ['panel-fix', 'panel-more', 'panel-feedback']) $(id).classList.remove('open');
}
function showResult(fromLoop) {
  const c = lastData.candidates;
  $('result-photo').src = objectUrl;
  const prior = fromLoop && records.find(r => r.ts === loopSavedTs);
  const corrected = prior && prior.conf === '人工确认';
  setGuess(c[0].name, false);
  const meter = $('meter');
  meter.classList.toggle('unsure', uncertainFlag);
  $('meter-text').textContent = uncertainFlag ? '把握不大，请核对' : '把握较大';
  const bar = $('meter-bar'); bar.style.width = '0%';
  const rest = c.slice(1);
  const others = $('others');
  if (rest.length) {
    others.hidden = false; others.open = false;
    $('others-list').replaceChildren(...rest.map(x => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'other-chip'; b.textContent = x.name;
      b.onclick = () => { holdLoop(); setGuess(x.name, true); };
      return b;
    }));
  } else others.hidden = true;
  const select = $('fix-select'); select.value = '';
  $('fix-custom-wrap').hidden = true; $('fix-custom').value = '';
  $('weight').value = prior?.weight || ''; $('state').value = prior?.state || '冷藏';
  pendingFeedback = ''; viewRecordTs = fromLoop ? loopSavedTs : null;
  $('link-feedback').textContent = '认错了？反馈一下';
  resetPanels();
  setStage('result');
  renderQuickUI();
  if (corrected) setGuess(prior.name, true);
  else if (quickOn()) autoSave();
  requestAnimationFrame(() => requestAnimationFrame(() => {
    bar.style.width = Math.round(c[0].confidence * 100) + '%';
  }));
}

/* ---------- 记录 ---------- */
function saveRecords() {
  records = records.slice(0, 200);
  try { localStorage.setItem(STORE, JSON.stringify(records)); } catch {}
}
function dotClass(conf) { return (conf === '把握较大' || conf === '挺有把握') ? 'ok' : conf === '拿不准' ? 'unsure' : 'manual'; }
function timeLabel(ts) {
  const diff = Date.now() - ts;
  if (diff < 60000) return '刚刚';
  const d = new Date(ts);
  const pad = n => String(n).padStart(2, '0');
  return pad(d.getHours()) + ':' + pad(d.getMinutes());
}
function renderHistory(newTs) {
  const chips = $('chips');
  if (!records.length) {
    chips.replaceChildren();
    const span = document.createElement('span');
    span.className = 'empty';
    span.textContent = '还没有记录，识别并确认后会出现在这里。';
    chips.append(span);
  } else {
    const parts = records.slice(0, 6).map(r => {
      const chip = document.createElement('span');
      chip.className = 'chip' + (r.ts === newTs ? ' new' : '');
      const name = document.createElement('span'); name.textContent = r.name;
      const dot = document.createElement('i'); dot.className = 'dot ' + dotClass(r.conf); dot.setAttribute('aria-label', r.conf);
      const t = document.createElement('span'); t.className = 't'; t.textContent = timeLabel(r.ts);
      chip.append(name, dot, t); chip.title = r.conf + (r.feedback ? ' · 反馈：' + r.feedback : '');
      return chip;
    });
    if (records.length > 6) {
      const more = document.createElement('span');
      more.className = 'chip'; more.style.color = 'var(--faint)';
      more.textContent = '还有 ' + (records.length - 6) + ' 条…';
      parts.push(more);
    }
    chips.replaceChildren(...parts);
  }
  const chart = $('chart');
  if (records.length >= 5) {
    chart.hidden = false;
    const counts = {};
    for (const r of records) counts[r.name] = (counts[r.name] || 0) + 1;
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 4);
    $('chart-title').textContent = '最近 ' + records.length + ' 次记录概览';
    const rows = top.map(([name, count], i) => {
      const row = document.createElement('div'); row.className = 'row';
      const label = document.createElement('span'); label.textContent = name;
      const barWrap = document.createElement('div'); barWrap.className = 'bar';
      const bar = document.createElement('i');
      barWrap.append(bar);
      const n = document.createElement('span'); n.className = 'n'; n.textContent = count + ' 次';
      row.append(label, barWrap, n);
      setTimeout(() => { bar.style.width = Math.round(count / top[0][1] * 100) + '%'; }, 60 + i * 60);
      return row;
    });
    $('chart-rows').replaceChildren(...rows);
  } else chart.hidden = true;
}
function exportCsv() {
  if (!records.length) { toast('还没有记录可以导出'); return; }
  const head = '时间,食材,把握程度,重量(克),状态,反馈';
  const rows = records.map(r => {
    const t = new Date(r.ts).toLocaleString('zh-CN', { hour12: false });
    return [t, r.name, r.conf, r.weight, r.state, r.feedback || '']
      .map(v => '"' + String(v).replace(/"/g, '""') + '"').join(',');
  });
  const blob = new Blob(['\uFEFF' + head + '\n' + rows.join('\n')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = '箱见记录-' + new Date().toISOString().slice(0, 10) + '.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  toast('已导出 ' + records.length + ' 条记录');
}

/* ---------- 摄像头 ---------- */
const video = $('camera-video'), mediaDev = navigator.mediaDevices;
const camProfile = (window.ovenCamera && window.ovenCamera.profile) || { preferredDeviceLabel: 'icspring camera' };
let session = null, camConnected = false, camConnecting = false, listVersion = 0;
let loopOn = false, loopTimer = null, loopVersion = 0, wantsReconnect = false;
let loopPaused = false, loopCount = 0, loopSavedTs = null;
let remembered = ''; try { remembered = localStorage.getItem(CAM_KEY) || ''; } catch {}
const usable = () => camConnected && video.readyState >= 2 && video.videoWidth > 0;
function camUi() {
  $('camera-close').textContent = camConnected || camConnecting ? '关闭摄像头' : '返回首页';
  $('camera-connect').hidden = camConnected;
  $('camera-snapshot').hidden = loopOn;
  $('camera-connect').disabled = camConnecting || camConnected;
  $('camera-device').disabled = camConnecting;
  $('camera-snapshot').disabled = !usable() || busy || loopOn;
  $('camera-continuous').disabled = !usable() || (busy && !loopOn);
  $('cam-live-badge').hidden = !usable();
  $('loop-tip').textContent = loopOn
    ? (quickOn() ? '快速模式已开，每张结果自动保存。' : '点「保存这张」记录结果，换食材前可暂停。')
    : '换食材时可暂停，点「继续」重新倒计时。';
  $('loop-now').disabled = !loopOn || busy || !usable();
  $('loop-now').textContent = loopPaused ? '拍一张' : '立即拍摄';
  $('loop-pause').disabled = !loopOn || (loopPaused && busy);
  $('loop-pause').textContent = loopPaused ? '继续' : '暂停';
  $('loop-save').disabled = !loopOn || !lastData || loopSavedTs !== null || busy;
  $('loop-fix').disabled = !loopOn || !lastData || busy;
}
function clearCountdown() { clearInterval(loopTimer); clearTimeout(loopTimer); loopTimer = null; }
function stopLoop(message) {
  cancelCameraJob();
  if (loopOn && message) $('camera-status').textContent = message;
  loopOn = false; loopPaused = false; ++loopVersion; clearCountdown();
  $('camera-continuous').checked = false;
  $('loop-panel').hidden = true;
  $('loop-panel').classList.remove('paused');
  camUi();
}
function pauseLoop(message) {
  if (!loopOn) return;
  cancelCameraJob();
  loopPaused = true; ++loopVersion; clearCountdown();
  $('loop-panel').classList.add('paused');
  $('loop-bar').style.width = '0%';
  $('loop-state').textContent = message || '已暂停 · 点「继续」恢复';
  camUi();
}
function resumeLoop() {
  if (!loopOn || !usable() || document.hidden) return;
  loopPaused = false; ++loopVersion;
  $('loop-panel').classList.remove('paused');
  camUi();
  scheduleNext(loopVersion);
}
function loopSeconds() { const n = Number($('loop-interval').value); return n > 0 ? n : 3; }
/* 倒计时：明确告诉用户下一张什么时候拍 */
function scheduleNext(v) {
  clearCountdown();
  if (!loopOn || loopPaused || v !== loopVersion) return;
  const total = loopSeconds() * 1000, deadline = Date.now() + total;
  const tick = () => {
    if (!loopOn || loopPaused || v !== loopVersion) { clearCountdown(); return; }
    const left = Math.max(0, deadline - Date.now());
    $('loop-bar').style.width = Math.round((1 - left / total) * 100) + '%';
    $('loop-state').textContent = left > 0
      ? '下一张 ' + Math.ceil(left / 1000) + ' 秒后自动拍摄'
      : '正在拍第 ' + (loopCount + 1) + ' 张…';
    if (left <= 0) { clearCountdown(); runLoop(v); }
  };
  tick();
  if (loopOn && !loopPaused && v === loopVersion && !busy) loopTimer = setInterval(tick, 200);
}
function loopRecord(name, conf) {
  const ts = Date.now();
  records.unshift({ ts, name, conf, weight: '', state: '冷藏', feedback: '', mode, source: 'continuous' });
  saveRecords(); renderHistory(ts);
  return ts;
}
function showLoopResult() {
  const c = lastData.candidates[0];
  loopCount++; loopSavedTs = null;
  $('loop-result').hidden = false;
  $('loop-thumb').src = objectUrl;
  $('loop-name').textContent = c.name;
  const pct = Math.round(c.confidence * 100) + '%';
  $('loop-conf').textContent = (uncertainFlag ? '把握不大，请核对 · ' : '把握较大 · ') + pct;
  $('loop-conf').classList.toggle('unsure', uncertainFlag);
  $('loop-count').textContent = '已识别 ' + loopCount + ' 张';
  if (quickOn()) {
    loopSavedTs = loopRecord(c.name, uncertainFlag ? '拿不准' : '把握较大');
    $('loop-saved').textContent = '已自动保存';
  } else {
    $('loop-saved').textContent = '未保存';
  }
  camUi();
}
function onCameraState(state, message, stream) {
  if (state === 'connecting') { camConnecting = true; $('camera-status').textContent = message; camUi(); return; }
  if (state === 'connected') {
    camConnecting = false; camConnected = true;
    video.srcObject = stream;
    window.scrollTo?.(0, 0);
    $('camera-view').classList.add('live');
    $('camera-view').classList.add('alive');
    setTimeout(() => $('camera-view').classList.remove('alive'), 900);
    video.play().catch(() => { if (session && session.stream === stream) session.stop('预览无法播放，请重试连接。'); });
    const settings = stream.getVideoTracks()[0].getSettings();
    if (settings.deviceId) {
      remembered = settings.deviceId;
      try { localStorage.setItem(CAM_KEY, remembered); } catch {}
    }
    const size = settings.width && settings.height ? settings.width + '×' + settings.height + '，' : '';
    $('camera-status').textContent = size + '正在准备实时画面…';
    refreshDevices(); camUi(); return;
  }
  if (activeJob?.src === 'camera' && !loopOn) setStage('camera');
  camConnected = false; camConnecting = false; wantsReconnect = false;
  video.srcObject = null; $('camera-view').classList.remove('live'); stopLoop();
  $('camera-status').textContent = message;
  camUi();
}
async function refreshDevices() {
  if (!mediaDev || !mediaDev.enumerateDevices) return;
  const version = ++listVersion;
  try {
    const devices = (await mediaDev.enumerateDevices()).filter(d => d.kind === 'videoinput');
    if (version !== listVersion) return;
    const select = $('camera-device');
    const selected = select.value || remembered;
    select.replaceChildren(new Option('自动选择（优先 ' + camProfile.preferredDeviceLabel + '）', ''));
    devices.forEach((d, i) => select.add(new Option(d.label || '摄像头 ' + (i + 1), d.deviceId)));
    if (selected && !devices.some(d => d.deviceId === selected)) select.add(new Option('上次选择的摄像头（当前未检测到）', selected));
    const preferred = devices.find(d => (d.label || '').toLowerCase().includes(camProfile.preferredDeviceLabel.toLowerCase()));
    select.value = selected || (preferred && preferred.deviceId) || '';
    $('camera-note').textContent = devices.length
      ? '检测到 ' + devices.length + ' 个视频设备' + (preferred ? '；已优先选择 ' + preferred.label : '') + '；请确认选择的是烤箱摄像头。'
      : '未检测到视频设备；请插入 USB，或先连接以授权设备访问。';
    if (!camConnected && !camConnecting && wantsReconnect && select.value && devices.some(d => d.deviceId === select.value) && !document.hidden) connectCamera();
  } catch { $('camera-status').textContent = '无法刷新设备列表，请检查浏览器权限。'; }
}
async function connectCamera() {
  if (camConnecting || camConnected || document.hidden) return;
  if (!window.isSecureContext || !mediaDev || !mediaDev.getUserMedia) {
    $('camera-status').textContent = '此页面无法调用摄像头，请用 localhost 或 HTTPS 打开。'; return;
  }
  if (!session) session = new window.ovenCamera.CameraSession(mediaDev, onCameraState);
  wantsReconnect = true;
  await session.start($('camera-device').value);
  camUi();
}
async function snapshot() {
  if (!usable() || busy || document.hidden) return;
  $('camera-view').classList.add('scanning');
  setTimeout(() => $('camera-view').classList.remove('scanning'), 850);
  await handleFile(() => window.ovenCamera.captureFrame(video), 'camera');
}
async function runLoop(v, once = false) {
  if (!loopOn || (loopPaused && !once) || v !== loopVersion || busy) return;
  if (!usable() || document.hidden) { stopLoop('预览中断，已停止连续识别。'); return; }
  $('loop-state').textContent = '正在拍第 ' + (loopCount + 1) + ' 张…';
  await snapshot();
  if (!loopOn || v !== loopVersion) return;
  if (loopPaused) $('loop-state').textContent = '已暂停 · 点「继续」恢复';
  else scheduleNext(v);
}
function enterCamera() {
  clearErr();
  setStage('camera');
  if (!window.ovenCamera) { $('camera-status').textContent = '摄像头组件加载失败，请刷新页面。'; return; }
  if (!session) session = new window.ovenCamera.CameraSession(mediaDev, onCameraState);
  refreshDevices(); camUi();
}

/* ---------- 事件绑定 ---------- */
$('guide-ok').onclick = () => {
  const guide = $('guide');
  guide.style.opacity = '0';
  setTimeout(() => { guide.style.display = 'none'; }, 240);
  try { localStorage.setItem(GUIDE_KEY, '1'); } catch {}
};
try { if (localStorage.getItem(GUIDE_KEY)) $('guide').style.display = 'none'; } catch {}

$('pick').onclick = () => $('file-input').click();
$('shoot').onclick = enterCamera;
$('file-input').onchange = e => { handleFile(e.target.files[0], 'file'); e.target.value = ''; };
$('again').onclick = () => {
  goNextFromResult();
};
$('camera-connect').onclick = connectCamera;
$('camera-close').onclick = () => { stopLoop(); wantsReconnect = false; if (session) session.stop(); camConnected = false; video.srcObject = null; setStage('empty'); };
$('camera-device').onchange = () => { wantsReconnect = false; if (session) session.stop('设备已切换，请重新连接。'); camConnected = false; camUi(); };
$('camera-snapshot').onclick = snapshot;
$('camera-continuous').onchange = e => {
  if (e.target.checked) {
    if (usable() && !busy) {
      loopOn = true; loopPaused = false; loopCount = 0; loopSavedTs = null; lastData = null; ++loopVersion;
      $('loop-panel').hidden = false; $('loop-panel').classList.remove('paused');
      $('loop-result').hidden = true; $('loop-count').textContent = '已识别 0 张';
      $('camera-status').textContent = '关闭连续识别可停止拍摄，实时预览会保留。';
      camUi(); runLoop(loopVersion);
    }
    else e.target.checked = false;
  } else stopLoop('连续识别已停止，预览保持开启。');
};
$('loop-interval').onchange = () => {
  if (loopOn && !loopPaused && !busy) scheduleNext(++loopVersion);
  if (loopOn) $('camera-status').textContent = '识别完成后，等待 ' + loopSeconds() + ' 秒再拍。';
};
$('loop-pause').onclick = () => { if (loopPaused) resumeLoop(); else pauseLoop(); };
$('loop-now').onclick = () => {
  if (!loopOn || busy) return;
  clearCountdown(); runLoop(++loopVersion, loopPaused);
};
$('loop-save').onclick = () => {
  if (!loopOn || busy || !lastData || loopSavedTs !== null) return;
  loopSavedTs = loopRecord(lastData.candidates[0].name, uncertainFlag ? '拿不准' : '把握较大');
  $('loop-saved').textContent = '已保存到最近的记录';
  toast('已保存：' + lastData.candidates[0].name);
  camUi();
};
$('loop-fix').onclick = () => {
  if (!loopOn || busy || !lastData) return;
  pauseLoop();
  $('result-photo').src = objectUrl;
  showResult(true);
  togglePanel('panel-fix');
};
/* ---------- 快速模式（仅今日有效）：自动保存 + 跳过完成页 ---------- */
const QUICK_CTA = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 5v5h5" stroke-linecap="round" stroke-linejoin="round"/><path d="M4.5 10a8 8 0 1 1-1 5" stroke-linecap="round"/></svg>再来一张';
const CONFIRM_CTA = $('confirm').innerHTML;
function todayStr() { const d = new Date(); return d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0'); }
function quickOn() { try { return localStorage.getItem(QUICK_KEY) === todayStr(); } catch { return false; } }
function setQuick(on) {
  try { if (on) localStorage.setItem(QUICK_KEY, todayStr()); else localStorage.removeItem(QUICK_KEY); } catch {}
  renderQuickUI();
  camUi();
  if (quickOn() !== on) { toast('请允许浏览器使用本地存储后重试'); return; }
  if (on && $('stage-result').classList.contains('on') && lastData) autoSave();
  toast(on ? '快速模式已开，今天自动保存识别结果' : '已关闭快速模式，恢复手动确认');
}
function renderQuickUI() {
  const on = quickOn();
  $('quick-line-result').hidden = on;
  $('quick-line-done').hidden = on;
  $('autosave-note').hidden = !on;
  if (loopOn) $('confirm').textContent = on ? '返回实时画面' : '保存并返回实时画面';
  else $('confirm').innerHTML = on ? QUICK_CTA : CONFIRM_CTA;
  $('quick-row-label').textContent = on ? '快速模式：开启中（今日有效）——识别后自动保存、跳过完成页' : '快速模式：识别后自动保存并跳过完成页（顶栏右上角也可开关）';
  $('quick-row-btn').textContent = on ? '关闭' : '今日开启';
  $('quick-toggle').setAttribute('aria-checked', String(on));
  $('quick-toggle-text').textContent = on ? '快速模式 · 开' : '快速模式 · 关';
}
function autoSave() {
  const conf = $('manual-tag').hidden === false ? '人工确认' : (uncertainFlag ? '拿不准' : '把握较大');
  const name = $('guess-name').textContent;
  const prev = viewRecordTs ? records.find(r => r.ts === viewRecordTs) : null;
  let ts;
  if (prev) {
    prev.name = name; prev.conf = conf; prev.weight = $('weight').value || ''; prev.state = $('state').value;
    if (pendingFeedback) prev.feedback = pendingFeedback;
    ts = prev.ts;
  } else {
    ts = Date.now();
    records.unshift({ ts, name, conf, weight: $('weight').value || '', state: $('state').value, feedback: pendingFeedback, mode });
  }
  viewRecordTs = ts;
  saveRecords(); renderHistory(ts);
  $('autosave-text').textContent = prev ? '已按更正更新这条记录' : '已自动保存 · 已存入最近的记录';
  if (loopOn) {
    loopSavedTs = ts;
    $('loop-name').textContent = name;
    if (conf === '人工确认') {
      $('loop-conf').textContent = '已人工确认';
      $('loop-conf').classList.remove('unsure');
    }
    $('loop-saved').textContent = prev ? '已更新记录' : '已保存到最近的记录';
    camUi();
  }
  return !!prev;
}
function goNextFromResult() {
  if (source === 'camera' && camConnected) {
    setStage('camera'); camUi();
  }
  else {
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    clearErr(); setStage('empty');
  }
}
$('quick-start').onclick = () => setQuick(true);
$('quick-start2').onclick = () => setQuick(true);
$('quick-row-btn').onclick = () => setQuick(!quickOn());
$('quick-toggle').onclick = () => setQuick(!quickOn());
$('quick-off-inline').onclick = () => setQuick(false);
for (const id of ['weight', 'state']) $(id).addEventListener('change', () => {
  if (quickOn() && viewRecordTs) {
    const rec = records.find(r => r.ts === viewRecordTs);
    if (rec) { rec.weight = $('weight').value || ''; rec.state = $('state').value; saveRecords(); }
  }
});
renderQuickUI();
$('confirm').onclick = () => {
  if (quickOn()) { goNextFromResult(); return; }
  const prev = autoSave();
  const name = $('guess-name').textContent;
  if (loopOn && camConnected) {
    setStage('camera');
    toast('已保存「' + name + '」，点「继续」恢复连续识别');
    return;
  }
  $('done-sub').textContent = name + (prev ? ' · 已更新这条记录' : ' · 已存入最近的记录');
  const orb = $('check-orb');
  orb.classList.remove('animate'); void orb.offsetWidth; orb.classList.add('animate');
  const dp = $('done-photo');
  if (objectUrl) { dp.src = objectUrl; dp.hidden = false; } else dp.hidden = true;
  setStage('done');
};
$('link-fix').onclick = () => { holdLoop(); togglePanel('panel-fix'); };
$('link-more').onclick = () => togglePanel('panel-more');
$('link-feedback').onclick = () => togglePanel('panel-feedback');
function togglePanel(id) {
  const el = $(id), open = el.classList.contains('open');
  resetPanels();
  el.classList.toggle('open', !open);
}
$('fix-select').onchange = e => {
  const v = e.target.value;
  if (v === '__manual') { $('fix-custom-wrap').hidden = false; $('fix-custom').focus(); }
  else if (v) { $('fix-custom-wrap').hidden = true; holdLoop(); setGuess(v, true); }
};
$('fix-custom').onchange = e => {
  const v = e.target.value.trim();
  if (v) { holdLoop(); setGuess(v, true); }
};
let fbChoice = '认错了';
for (const b of document.querySelectorAll('.fb-opts button')) {
  b.onclick = () => {
    fbChoice = b.dataset.fb;
    document.querySelectorAll('.fb-opts button').forEach(x => x.classList.toggle('on', x === b));
  };
}
$('fb-send').onclick = () => {
  const note = $('fb-note').value.trim();
  pendingFeedback = fbChoice + (note ? '：' + note : '');
  if (viewRecordTs) { // 已确认过的识别（从完成页返回）：直接写进那条记录
    const rec = records.find(r => r.ts === viewRecordTs);
    if (rec) { rec.feedback = pendingFeedback; saveRecords(); renderHistory(viewRecordTs); }
  }
  $('fb-note').value = ''; resetPanels();
  $('link-feedback').textContent = '已记录反馈：' + fbChoice;
  if (fbChoice === '认错了' && $('manual-tag').hidden) toast('已记录。需要更正结果：点「不对，改一下」');
  else toast(viewRecordTs ? '已写入这条记录' : '已记录，确认后随这条记录一起保存');
};
$('done-fix').onclick = () => { setStage('result'); toast('改好后点「确认」，这条记录会更新'); };
$('export-csv').onclick = exportCsv;
$('clear-records').onclick = () => {
  if (!records.length) { toast('还没有记录'); return; }
  if (confirm('确定清空全部 ' + records.length + ' 条记录？清空后不可恢复。')) {
    records = []; saveRecords(); renderHistory(); toast('记录已清空');
  }
};
$('help-btn').onclick = () => $('help-dialog').showModal();
$('boot-retry').onclick = () => { clearErr(); $('boot-retry').hidden = true; loadInfo(); };
const aboutBtn = $('about-btn'), aboutPop = $('about-pop');
function closeAbout() { aboutPop.hidden = true; aboutBtn.setAttribute('aria-expanded', 'false'); }
aboutBtn.onclick = e => {
  e.stopPropagation();
  const show = aboutPop.hidden;
  aboutPop.hidden = !show;
  aboutBtn.setAttribute('aria-expanded', String(show));
};
aboutPop.onclick = e => e.stopPropagation();
document.addEventListener('click', e => { if (!aboutPop.hidden && !aboutWrapContains(e.target)) closeAbout(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !aboutPop.hidden) closeAbout(); });
function aboutWrapContains(t) { return aboutBtn.contains(t) || aboutPop.contains(t); }
$('help-close').onclick = () => $('help-dialog').close();
$('help-dialog').addEventListener('click', e => { if (e.target === $('help-dialog')) $('help-dialog').close(); });

/* 拖拽上传（空态整卡可用） */
let dragDepth = 0;
const card = $('card');
card.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; if (!busy && document.querySelector('.stage.on') === $('stage-empty')) card.classList.add('dragover'); });
card.addEventListener('dragover', e => e.preventDefault());
card.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; card.classList.remove('dragover'); } });
card.addEventListener('drop', e => {
  e.preventDefault(); dragDepth = 0; card.classList.remove('dragover');
  if (busy) { toast('正在识别中，请稍候'); return; }
  if (document.querySelector('.stage.on') !== $('stage-empty')) { toast('请先返回首页再拖入照片'); return; }
  if (e.dataTransfer.files.length !== 1) { err('file', '请一次放一张食材图片。'); return; }
  handleFile(e.dataTransfer.files[0], 'file');
});
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => e.preventDefault());

/* 页面隐藏/关闭时收尾 */
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    wantsReconnect = false;
    if (session && (camConnected || camConnecting)) session.stop('页面进入后台，摄像头已关闭，请重新连接。');
  } else { renderQuickUI(); camUi(); }
});
window.addEventListener('pagehide', () => { wantsReconnect = false; if (session) session.stop(); });
video.addEventListener('loadeddata', () => { if (camConnected) { $('camera-status').textContent = '预览已就绪，拍一张或开启连续识别。'; camUi(); } });
video.addEventListener('error', () => { if (session) session.stop('视频预览异常，请重新连接。'); });
if (mediaDev && mediaDev.addEventListener) mediaDev.addEventListener('devicechange', refreshDevices);

/* ---------- 启动 ---------- */
renderHistory();
loadInfo();
setStage('empty');
})();
