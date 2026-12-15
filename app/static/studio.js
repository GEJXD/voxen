const $ = id => document.getElementById(id);
const rows = new Map(), stars = new Set();
const feed = $('feed'), list = $('rows'), meter = $('meter');
const bars = Array.from({ length: 26 }, () => meter.appendChild(document.createElement('i')));
let state = 'connecting', connected = false, speaking = false, session, maxRows;
let device, requested, target, file, duration, languages = {}, devices = [];
let browsing = false, starred = false, following = true, focused = false;
let toastTimer, retry = 600, saved;
try { saved = JSON.parse(localStorage.getItem('voxen.display')); } catch { /* private window */ }
const time = ms => [ms / 3600000, ms / 60000 % 60, ms / 1000 % 60]
  .map(n => String(Math.floor(n)).padStart(2, '0')).join(':');
const press = (button, on) => button.setAttribute('aria-pressed', String(on));
const icon = (id, name) => $(id).setAttribute('href', '#' + name);

function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').hidden = true, 3200);
}
async function api(path, body, method = 'POST') {
  const response = await fetch('/api/' + path, body === undefined ? { cache: 'no-store' } : {
    method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查输入');
  return data;
}
async function control(button, path, payload) {
  button.disabled = true;
  try { await api(path, payload); }
  catch (error) { toast(error.message); }
  finally { updateControls(); }
}
function setOptions(select, choices, choice) {
  select.replaceChildren(...Object.entries(choices).map(([value, label]) => new Option(label, value)));
  select.value = choice;
}
function updateDevices() {
  const options = file ? { file: device } : { default: '系统声音', mic: '麦克风' };
  for (const item of devices) options[item.name] = item.description;
  if (requested && !options[requested]) options[requested] = device || requested;
  setOptions($('device'), options, requested);
  $('deviceName').textContent = options[requested] || '系统声音';
  $('deviceName').parentElement.title = device || '';
  icon('inputIcon', file ? 'file' : isMic() ? 'mic' : 'speaker');
}
const isMic = () => ['mic', 'microphone', 'input'].includes(requested) || (device && !device.endsWith('.monitor') && !file);
function updateControls() {
  const paused = state === 'paused';
  const disabled = !connected || ['draining','finished'].includes(state) || (file && state === 'error');
  $('toggle').disabled = disabled;
  $('toggleText').textContent = paused ? '继续' : state === 'finished' ? '已结束' : '暂停';
  icon('toggleIcon', paused ? 'play' : state === 'finished' ? 'done' : 'pause');
  $('toggle').title = state === 'finished' ? '录音处理完成' : '暂停或继续 (空格)';
  $('toggle').setAttribute('aria-label', $('toggleText').textContent);
  $('device').disabled = !connected || file;
  $('device').value = requested;
  $('target').disabled = disabled;
  $('target').value = target;
  $('targetName').textContent = languages[target] || '自动互译';
  $('target').title = target === 'auto' ? '中文、粤语译为英语，其他语种译为中文' : '目标语言';
  const labels = { paused: '已暂停', error: '采集异常', finished: '已完成', draining: '收尾中',
    connecting: '连接中', offline: '正在重连', running: speaking ? '识别中' : file ? '处理中' : '监听中' };
  $('status').textContent = labels[state] || state;
  $('status').parentElement.classList.toggle('idle', state !== 'running');
  if (state !== 'running') drawLevel(0);
  updateEmpty();
}
function updateEmpty() {
  $('empty').hidden = !!list.childElementCount;
  if ($('empty').hidden) return;
  const title = { connecting: '正在连接字幕服务', offline: '与字幕服务断开', paused: '已暂停',
    error: '音频输入异常', finished: '未检测到有效语音', draining: '正在完成翻译',
    running: speaking ? '正在识别语音' : '正在等待语音' };
  const hint = { connecting: '等待本地识别引擎', offline: '请确认后台服务正在运行，连接将自动恢复',
    paused: '按空格键继续', error: '请检查音源或切换输入设备', finished: '请检查录音的音量和内容',
    running: file ? device : isMic() ? '对着麦克风说话，字幕将在这里实时显示' : '播放视频或音频，字幕将在这里实时显示' };
  $('headline').textContent = browsing ? (rows.size ? '没有匹配的记录' : '还没有会话记录') : title[state];
  $('hint').textContent = browsing ? '仅显示已定稿的原文和对应译文' : hint[state] || '';
  $('ribbon').hidden = browsing;
  if (!browsing) ribbon(0);
}

// The illustration is an input indicator, not a fabricated audio waveform.
const ctx = $('ribbon').getContext('2d');
const gradient = ctx.createLinearGradient(0, 0, 920, 0);
['#70e6c700','#4f9f92','#93ffe0','#4f9f92','#70e6c700'].forEach((color, i) => gradient.addColorStop(i / 4, color));
function ribbon(volume) {
  ctx.clearRect(0, 0, 920, 210);
  ctx.strokeStyle = gradient;
  ctx.lineWidth = 5; ctx.lineCap = 'round';
  ctx.globalAlpha = state === 'running' ? 1 : .4;
  ctx.beginPath();
  for (let x = 4; x < 920; x += 12) {
    const t = (x - 460) / 460;
    const envelope = Math.exp(-t * t * 6);
    const wave = .48 + .26 * Math.cos(t * 20) + .19 * Math.cos(t * 49) + .10 * Math.cos(t * 89);
    const h = 2 + envelope * (65 + volume * 30) * wave;
    ctx.moveTo(x, 105 - h); ctx.lineTo(x, 105 + h);
  }
  ctx.stroke();
}
function drawLevel(level) {
  const strength = Math.min(1, Math.log10(1 + level * 60));
  if (!$('empty').hidden && !browsing) ribbon(strength);
  if (state !== 'running') {
    for (const bar of bars) { bar.removeAttribute('style'); bar.dataset.level = 0; }
    return;
  }
  for (let i = bars.length - 1; i >= 0; i--) {
    const v = i ? Number(bars[i - 1].dataset.level || 0) : strength;
    bars[i].dataset.level = v;
    bars[i].style.height = `${4 + v * 21}px`;
    bars[i].style.background = v > .035 ? 'var(--mint)' : '';
  }
}
function metrics(m) {
  if (m.elapsed_ms == null) return;
  $('clock').textContent = time(m.elapsed_ms) + (file && duration ? ' / ' + time(duration) : '');
  $('latency').textContent = [m.asr_interval_sec && `间隔 ${m.asr_interval_sec} s`,
    m.asr_ms && `识别 ${m.asr_ms} ms`, m.mt_first_ms != null && `首段 ${m.mt_first_ms} ms`,
    m.mt_ms && `翻译 ${m.mt_ms} ms`, m.mt_queue > 1 && `待译 ${m.mt_queue}`].filter(Boolean).join('  ·  ');
  $('latency').title = `最近一次识别、翻译耗时（首段指首次提前推送，不含排队和采集）。已提前断句 ${m.semantic_splits || 0} 次`;
}

function matches(row) {
  if (!browsing) return true;
  const query = $('query').value.trim().toLowerCase();
  return row.final && (!starred || stars.has(row.id)) && (!query ||
    row.src.toLowerCase().includes(query) || row.tgt.toLowerCase().includes(query));
}
function syncRow(row) {
  let node = $('r' + row.id);
  if (!matches(row)) { node?.remove(); return; }
  if (!node) {
    node = $('caption').content.firstElementChild.cloneNode(true);
    node.id = 'r' + row.id;
    node.dataset.id = row.id;
    node.querySelector('time').textContent = time(row.start_ms);
    // A delayed matching translation belongs in source order, not at the end.
    let after = list.lastElementChild;
    while (after && Number(after.dataset.id) > row.id) after = after.previousElementSibling;
    list.insertBefore(node, after ? after.nextSibling : list.firstChild);
  }
  node.classList.toggle('draft', !row.mt_final && !row.failed);
  node.classList.toggle('failed', row.failed);
  const label = row.lang === 'unknown' ? '···' : row.lang;
  node.querySelector('.meta span').textContent = label + ' → ' + (row.target || '···');
  node.querySelector('.src').textContent = row.src;
  node.querySelector('.tgt').textContent = row.failed ? '翻译失败，已保留原文' : row.tgt;
  press(node.querySelector('.bookmark'), stars.has(row.id));
}
function counts() {
  let count = 0;
  for (const row of rows.values()) if (row.final) count++;
  $('count').textContent = count;
  $('copyAll').disabled = !list.childElementCount;
  $('save').disabled = !count || !connected;
  updateEmpty();
  if (!browsing && following) feed.scrollTop = feed.scrollHeight;
}
function rebuild() {
  list.replaceChildren();
  for (const row of rows.values()) syncRow(row);
  counts();
}
function remove(id) {
  rows.delete(id); stars.delete(id); $('r' + id)?.remove();
}
function event(m) {
  if (m.row) {
    rows.set(m.id, m.row);
    if (rows.size > maxRows) remove(rows.keys().next().value);
    syncRow(m.row); counts();
    return;
  }
  switch (m.type) {
    case 'init':
      connected = true; retry = 600;
      if (session !== m.session) stars.clear();
      session = m.session; maxRows = m.max_rows;
      device = m.device; requested = m.device_requested; target = m.target;
      duration = m.duration_ms; file = requested === 'file'; languages = m.languages;
      document.body.classList.toggle('recording', file);
      setOptions($('target'), languages, target);
      setOptions($('termTarget'), Object.fromEntries(Object.entries(languages).filter(([code]) => code !== 'auto')), target === 'auto' ? 'zh' : target);
      const backend = { native: '原生', cached: '增量', tensorrt: 'TensorRT' }[m.asr_backend];
      $('asr').textContent = [m.asr.split('/').pop(), backend].filter(Boolean).join(' · ');
      devices = []; updateDevices();
      if (!file) api('devices').then(data => { devices = data.devices; updateDevices(); }).catch(error => toast(error.message));
      rows.clear();
      for (const row of m.rows) rows.set(row.id, row);
      rebuild();
      // init and status both carry the full capture state.
    case 'status':
      state = m.state; speaking = !!m.speaking;
      $('alert').textContent = m.error || ''; $('alert').hidden = !m.error;
      metrics(m); updateControls(); break;
    case 'level': drawLevel(m.value); metrics(m); break;
    case 'speech': speaking = m.active; updateControls(); break;
    case 'target': target = m.target; updateControls(); break;
    case 'device': device = m.device; requested = m.requested; updateDevices(); updateControls(); break;
    case 'drop': remove(m.id); counts(); break;
    case 'clear': rows.clear(); stars.clear(); rebuild(); break;
    case 'reset':
      for (const row of rows.values()) if (!row.final) remove(row.id);
      speaking = false; updateControls(); counts(); break;
    case 'error': toast(m.message); break;
  }
}
function connect() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onmessage = message => event(JSON.parse(message.data));
  ws.onclose = () => {
    connected = false; state = 'offline'; updateControls(); counts();
    setTimeout(connect, retry); retry = Math.min(8000, retry * 2);
  };
}

function latest() { following = true; $('follow').hidden = true; feed.scrollTop = feed.scrollHeight; }
feed.onscroll = () => {
  if (browsing) return;
  following = feed.scrollHeight - feed.clientHeight - feed.scrollTop < 50;
  $('follow').hidden = following;
};
$('follow').onclick = latest;
function browse(on) {
  browsing = on; following = !on;
  press($('live'), !on); press($('history'), on);
  $('filters').hidden = !on; $('follow').hidden = true;
  document.body.classList.toggle('browsing', on);
  rebuild();
  if (on) feed.scrollTop = 0;
}
$('history').onclick = () => browse(true);
$('live').onclick = () => browse(false);
$('query').oninput = rebuild;
$('stars').onclick = () => { starred = !starred; press($('stars'), starred); rebuild(); };
const plain = row => [row.src, row.tgt].filter(Boolean).join('\n');
async function copy(text) {
  if (!text) return;
  try { await navigator.clipboard.writeText(text); toast('已复制'); }
  catch { toast('无法访问剪贴板，请选中文字后手动复制'); }
}
list.onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  const id = Number(button.closest('article').dataset.id), row = rows.get(id);
  if (button.classList.contains('copy')) return copy(plain(row));
  if (stars.has(id)) stars.delete(id); else stars.add(id);
  syncRow(row); counts();
};
$('copyAll').onclick = () => copy([...rows.values()].filter(matches).map(plain).join('\n\n'));
$('toggle').onclick = () => control($('toggle'), 'pause', { paused: state !== 'paused' });
$('target').onchange = e => control(e.target, 'target', { target: e.target.value });
$('device').onchange = e => control(e.target, 'device', { device: e.target.value });
function focusMode(on) {
  focused = on;
  if (on && browsing) browse(false);
  document.body.classList.toggle('focused', on);
  $('unfocus').hidden = !on;
  latest();
}
$('focus').onclick = () => focusMode(true);
$('unfocus').onclick = () => focusMode(false);
function appearance() {
  const view = $('view').value, size = $('size').value, color = $('color').value;
  document.body.dataset.view = view;
  document.body.style.setProperty('--caption', size + 'px');
  document.body.style.setProperty('--ink', { mint: 'var(--mint)', gold: '#ffdf99', white: 'var(--fg)' }[color]);
  $('sizeValue').value = size + ' px';
  try { localStorage.setItem('voxen.display', JSON.stringify({ view, size, color })); } catch { /* storage disabled */ }
  if (following) latest();
}
for (const [key, initial] of Object.entries({ view: 'both', color: 'white', size: matchMedia('(max-width: 600px)').matches ? 24 : 30 })) {
  $(key).value = saved?.[key] || initial;
  $(key).oninput = appearance;
}
function openDialog(id) {
  const dialog = $(id);
  dialog.showModal();
  if (id === 'terms') {
    $('termTarget').value = target === 'auto' ? 'zh' : target;
    loadTerms();
  }
  if (id === 'export') {
    const count = [...rows.values()].filter(r => r.final && r.mt_final).length;
    $('aboutExport').textContent = `导出全部已定稿记录（最多 ${maxRows} 句），不受筛选影响。已有 ${count} 句完成翻译，未完成的译文不会写入。`;
    $('mode').value = $('view').value;
  }
}
for (const button of document.querySelectorAll('[data-open]')) button.onclick = () => openDialog(button.dataset.open);
for (const dialog of document.querySelectorAll('dialog')) {
  dialog.setAttribute('aria-label', dialog.querySelector('h2').textContent);
  const dismiss = document.createElement('button');
  dismiss.className = 'dismiss'; dismiss.setAttribute('aria-label', '关闭');
  dismiss.innerHTML = '<svg><use href="#close"/></svg>';
  dialog.append(dismiss);
  dismiss.onclick = () => dialog.close();
  dialog.querySelector('[data-close]')?.addEventListener('click', () => dialog.close());
}
$('confirmClear').onclick = async () => {
  try { await api('clear', {}); $('clear').close(); toast('会话记录已清空'); }
  catch (error) { $('clear').close(); toast(error.message); }
};
$('downloadFile').onclick = () => {
  const mode = $('mode').value;
  if (mode === 'translation' && ![...rows.values()].some(row => row.mt_final)) {
    $('aboutExport').textContent = '尚无已定稿译文，请改为导出原文或稍后再试。'; return;
  }
  const link = document.createElement('a');
  link.href = `/api/export/${$('format').value}?mode=${mode}`;
  link.download = ''; link.click(); $('export').close();
};
async function loadTerms() {
  const code = $('termTarget').value;
  $('termError').textContent = ''; $('termsText').value = '';
  $('applyTerms').disabled = $('termsText').disabled = true;
  try {
    const entries = await api('glossary/' + code);
    if ($('termTarget').value !== code) return;
    $('termsText').value = Object.entries(entries).map(([key, value]) => `${key} = ${value}`).join('\n');
    $('applyTerms').disabled = $('termsText').disabled = false;
  } catch (error) { $('termError').textContent = error.message; }
}
$('termTarget').onchange = loadTerms;
$('applyTerms').onclick = async () => {
  const entries = new Map();
  try {
    for (const [n, line] of $('termsText').value.split('\n').entries()) {
      if (!line.trim()) continue;
      const split = line.indexOf('='), key = line.slice(0, split).trim(), value = line.slice(split + 1).trim();
      if (split < 1 || !key || !value || entries.has(key)) throw new Error(`第 ${n + 1} 行格式错误或术语重复`);
      entries.set(key, value);
    }
    await api('glossary/' + $('termTarget').value, Object.fromEntries(entries), 'PUT');
    $('terms').close(); toast(`已保存 ${entries.size} 组术语`);
  } catch (error) { $('termError').textContent = error.message; }
};
document.addEventListener('keydown', e => {
  if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey || document.querySelector('dialog[open]')) return;
  if (e.key === 'Escape') { focusMode(false); browse(false); feed.focus(); return; }
  if (e.target.matches('input,select,textarea') || (e.target.matches('button') && e.key === ' ')) return;
  switch (e.key.toLowerCase()) {
    case ' ': $('toggle').click(); break;
    case 'f': focusMode(!focused); break;
    case '/': focusMode(false); browse(true); $('query').focus(); break;
    case 'b': $('view').selectedIndex = ($('view').selectedIndex + 1) % 3; appearance(); break;
    case '+': case '=': $('size').stepUp(); appearance(); break;
    case '-': $('size').stepDown(); appearance(); break;
    case '?': openDialog('keys'); break;
    default: return;
  }
  e.preventDefault();
});
appearance(); updateControls(); connect();
