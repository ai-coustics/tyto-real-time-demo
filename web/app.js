// Tyto real-time demo: the page. A thin client: it captures the mic, plays the
// agent, and renders the messages the bot sends over WebRTC or WebSocket.
// Sections 1 to 4 are the design handoff's renderer; 5 is the real call.

// ---------------------------------------------------------------------------
// 1. Tyto contract, a copy of tyto_demo/decision.py for colouring (keep in sync)
// ---------------------------------------------------------------------------
const TH = { noise: [0.20, 0.45], interfering_speech: [0.15, 0.35], packet_loss: [0.20, 0.45],
  codec_degradation: [0.30, 0.50], speaker_reverb: [0.30, 0.60], speaker_loudness: [0.12, 0.25] };
const RISK_TH = [0.30, 0.50];          // good < 0.30 <= warn <= 0.50 < bad
const RISK_LABEL = { good: 'Low risk', warn: 'Moderate risk', bad: 'High risk' };
const MIN_EXPLANATION = 0.30;
const NOISY_TRIP = 0.45;               // noise or interfering speech at or above: patient barge-in
const CAUSES = [                       // priority order for ties, as EXPLANATIONS in decision.py
  { key: 'noise', actionable: true }, { key: 'packet_loss', actionable: true },
  { key: 'interfering_speech', actionable: true }, { key: 'speaker_reverb', actionable: true }, { key: 'codec_degradation', actionable: false }];
const LABEL = { noise: 'Noise', speaker_reverb: 'Reverb', speaker_loudness: 'Loudness',
  interfering_speech: 'Interfering speech', packet_loss: 'Packet loss', codec_degradation: 'Codec' };

const band = (v, th = RISK_TH) => (v < th[0] ? 'good' : v <= th[1] ? 'warn' : 'bad');
const tone = (b) => `var(--${b})`;
function strongestCause(s) {
  let best = null, sev = 0;
  for (const c of CAUSES) {
    const v = s[c.key], thr = TH[c.key][1];
    if (c.key === 'speaker_reverb' && s.interfering_speech > TH.interfering_speech[1]) continue;
    if (c.key === 'codec_degradation' && v < 0.70) continue;
    if (v <= thr || v < MIN_EXPLANATION) continue;
    const x = (v - thr) / Math.max(1e-6, 1 - thr);
    if (x > sev) { best = { key: c.key, value: v }; sev = x; }
  }
  return best;
}

// ---------------------------------------------------------------------------
// 2. Live call renderer: handle(msg) takes the bot's messages (see README)
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
let clock0 = 0, clockOff = 0;          // the sample call runs on its own clock
const now = () => performance.now() - clock0 + clockOff;
let S;
function resetLive() {
  if (S) { clearTimeout(S.heroTimer); }
  S = { live: false, startedAt: 0, scores: null, dimKey: null, line: null, interim: { user: '', agent: '' },
    barges: 0, ignoredThisTurn: false, dropping: false, series: [], causeTotals: {}, modes: [], heroTimer: 0, heroHeld: 0, log: [],
    replayT: null, floor: { you: [], agent: [], rule: 0, shield: -99, pending: null, eot: null }, lat: [], ttfb: {}, vad: { ms: [], vf: [] } };
  $('live').classList.add('off'); $('live-l').textContent = 'Not connected'; $('clock').textContent = '00:00'; $('model').textContent = '';
  $('head').classList.remove('gone'); $('stamp').className = 'ty-stamp'; $('say').hidden = true; $('note').textContent = '';
  $('risk-n').textContent = '-.--'; $('risk-b').textContent = 'listening'; $('risk').style.setProperty('--tone', 'var(--ink-3)');
  $('dim').classList.add('off'); $('reading').classList.add('solo');
  for (const k of ['ms', 'vf']) {
    $('vad-' + k).classList.remove('on');
    $('vad-' + k + '-bar').style.width = '0%';
    $('vad-' + k + '-v').textContent = '-.--';
  }
  renderForce(); restHero(); $('turns').hidden = true; $('levels').hidden = true;
  prepareKnobs(); renderRule(); renderLat(); renderInput();
}

function handle(m) {
  switch (m.type) {
    case 'status':
      S.live = m.state === 'live'; $('live').classList.toggle('off', !S.live);
      S.sample = m.label === 'Sample'; renderInput();
      // The local WebRTC answer can arrive well before the data channel opens.
      if (S.live && S.connecting) setCallUi('live'); else syncKnobs();
      $('live-l').textContent = S.live ? (m.label === 'Sample' ? 'Sample call' : 'Live call') : (m.label || 'Disconnected');
      if (S.live) { S.startedAt = now(); $('head').classList.add('gone'); restHero(); startTurns(); }
      break;
    case 'config': $('model').textContent = m.backend; S.agent = m.agent || 'cascade'; controls = m.controls || null; renderRule(); syncKnobs(); if (m.stack) renderStack(m.stack); if (m.llms) renderLlms(m.llms); if (m.sources) renderSources(m.sources); break;
    case 'ttfb': if (S.ttfb[m.svc] == null) S.ttfb[m.svc] = m.s; break;      // the first one after your turn ended
    case 'tuning': onTuning(m); break;
    case 'scores': onScores(m.scores, m.cause); break;
    case 'rehearsal': inputMode = m.mode; renderInput(); break;
    case 'transcript': onTranscript(m.who, m.text, m.final, m.replace); break;
    case 'decision': onDecision(m); break;
    case 'card': onCard(m.status); break;
    case 'barge_in': onBargeIn(m); floorBarge(m.outcome); break;
    case 'floor': onFloor(m); break;
    case 'vad': onVad(m); break;
    case 'vadp': onVadLevel(m); break;
    case 'ended': onEnded(m); break;
  }
}

function onScores(s, key) {
  const first = !S.scores; S.scores = s; S.series.push({ t: (now() - S.startedAt) / 1000, risk: s.risk_score });
  // A live call includes the bot's assessment across recent readings. Only
  // scripted and older clients need to estimate it from a single score.
  const c = key === undefined ? strongestCause(s) : key ? {key, value: s[key]} : null;
  const agent = S.floor.agent.at(-1);
  if (agent && agent.b == null && s.interfering_speech > TH.interfering_speech[1]) agent.voices = true;
  if (c) S.causeTotals[c.key] = (S.causeTotals[c.key] || 0) + 1;
  // risk score
  const rb = band(s.risk_score);
  $('risk').style.setProperty('--tone', tone(rb));
  $('risk-n').textContent = s.risk_score.toFixed(2); $('risk-b').textContent = RISK_LABEL[rb];
  // Keep the existing slide and 0.03 release margin. Without a supported
  // cause, leave the risk centred instead of guessing from the largest score.
  const showCause = !!c && s.risk_score >= settings.nudge_threshold - (S.dimKey ? 0.03 : 0);
  S.dimKey = showCause ? c.key : null;
  $('dim').classList.toggle('off', !showCause); $('reading').classList.toggle('solo', !showCause);
  if (showCause) {
    $('dim').style.setProperty('--tone', tone(band(c.value, TH[c.key])));
    $('dim-l').textContent = LABEL[c.key]; $('dim-v').textContent = c.value.toFixed(2);
    $('dim-bar').style.width = Math.max(2, c.value * 100).toFixed(1) + '%';
    $('dim').title = WHY[c.key];
  }
  if (!S.sample) {
    $('levels').hidden = false;
    $('level-voices').textContent = s.interfering_speech.toFixed(2);
    $('level-noise').textContent = s.noise.toFixed(2);
    $('level-loss').textContent = s.packet_loss.toFixed(2);
    $('level-loud').textContent = s.speaker_loudness.toFixed(2);
  }
  // stamp: the line starts dropping out (once per episode)
  const pl = !!c && c.key === 'packet_loss' && s.packet_loss >= TH.packet_loss[1] && s.risk_score > RISK_TH[1];
  if (pl && !S.dropping) stamp('Line dropping out', 'packet loss while you speak', 'bad', true);
  S.dropping = pl ? true : s.packet_loss < TH.packet_loss[0] ? false : S.dropping;
  if ((first || S.heroRest) && !S.heroHeld) restHero();
  if (S.line && S.line.who === 'user') renderLine();
}

function onTranscript(who, text, final, replace) {
  if (who === 'agent' && (!S.line || S.line.who !== 'agent' || S.line.final)) S.ignoredThisTurn = false;
  if (!final) { S.interim[who] = replace ? text : S.interim[who] + text; S.line = { who, text: S.interim[who], final: false }; }
  else { S.interim[who] = ''; S.line = { who, text, final: true }; }
  // tags, from what Tyto has decided so far
  if (who === 'agent' && final && S.ignoredThisTurn) Object.assign(S.line, { tag: 'Finished', tone: 'good' });
  if (who === 'agent' && S.modes.some((d) => d.key === 'brief') && /\d/.test(S.line.text)) Object.assign(S.line, { tag: 'Read back', tone: 'main' });
  renderLine();
}

function renderLine() {
  const L = S.line; if (!L) return;
  $('say').hidden = false; $('head').classList.add('gone');
  $('who').textContent = L.who === 'agent' ? 'Agent' : 'You'; $('who').className = 'ty-who' + (L.who === 'agent' ? ' agent' : '');
  if (S.shownText !== L.text) { S.shownText = L.text;
    // a long line keeps its newest words: it must not grow up into the stamp above it
    const w = $('words'), rows = phone.matches ? 5 : 3; let t = L.text; w.textContent = t;
    const max = parseFloat(getComputedStyle($('line')).lineHeight) * (rows + .3);
    while ($('line').offsetHeight > max && t.includes(' ')) { t = t.slice(t.indexOf(' ') + 1); w.textContent = '\u2026 ' + t; } }
  const dropping = L.who === 'user' && S.dropping;
  const tag = dropping && !L.tag ? { tag: 'Dropping out', tone: 'bad' } : L;
  $('tag').hidden = !tag.tag; if (tag.tag) { $('tag').textContent = tag.tag; $('tag').style.setProperty('--tone', tone(tag.tone)); }
  $('line').className = 'ty-line' + (L.cut ? ' cut' : '') + (dropping && !L.final ? ' glitch' : '');
}

function onBargeIn({ outcome, background }) {
  // A noisy room alone cannot tell us who interrupted.
  const voices = S.sample ? !!S.scores : background;
  if (outcome === 'interrupted') {
    if (voices) S.barges++;
    if (S.line && S.line.who === 'agent') { S.line.cut = true; S.line.text = S.line.text.replace(/[.,]?$/, '…');
      Object.assign(S.line, voices ? { tag: 'Likely background', tone: 'bad' } : { tag: 'Interrupted', tone: 'main' }); renderLine(); }
    if (voices) stamp('Likely false barge-in', '×' + S.barges + ' · other voices heard as the agent stopped', 'bad', true);
    else stamp('Barge-in', 'speech interrupted the agent', 'main', false);
  } else {
    S.ignoredThisTurn = true;
    stamp('Barge-in ignored', 'the agent kept the floor', 'good', false);
  }
}

// ---- Agent decisions. The bot decides (tyto_demo/brain.py) and sends each one as
// { key, title, why, on }: on is true or false for a mode that starts or ends, null for a one-off.
// The column shows the newest decision large, and under it the modes still in force.
const ALERT = new Set(['repeat', 'confirm', 'hold', 'channel']);     // the agent refused to trust or commit something
function onDecision(m) {
  S.log.push({ t: Math.round((now() - S.startedAt) / 100) / 10, key: m.key, title: m.title, on: m.on });
  S.modes = S.modes.filter((d) => d.key !== m.key);
  if (m.on === true) S.modes.push(m);
  renderForce();
  // two modes can start in the same second: the first one keeps the big slot, both are in the list
  if (m.on === true && S.heroHeld > now()) return;
  showHero(m.title, m.why, m.on === false ? 'good' : ALERT.has(m.key) ? 'bad' : 'main');
  S.heroHeld = now() + 1500; clearTimeout(S.heroTimer); const call = S;
  if (m.on !== true) S.heroTimer = setTimeout(() => { if (S === call) restHero(); }, m.on === false ? 5000 : 9000);
  // the caller's line this was about
  if ((m.key === 'repeat' || m.key === 'confirm') && S.line && S.line.who === 'user') {
    Object.assign(S.line, m.key === 'repeat' ? { tag: 'Not used', tone: 'bad' } : { tag: 'Confirm first', tone: 'warn' }); renderLine(); }
}
// nothing new: back to the newest mode still in force, or to "no change"
function restHero() {
  S.heroHeld = 0; const d = S.modes[S.modes.length - 1];
  if (!S.sample && !settings.tyto_acts) showHero('Watching only', 'Tyto scores the audio. Turn on actions in Settings to let the agent adapt.', 'ink-3');
  else if (d) showHero(d.title, d.why, 'main');
  else if (!S.live) showHero('Nothing yet', 'What the agent does about your audio shows up here.', 'ink-3');
  else if (!S.scores) showHero('Listening', S.sample ? 'The first Tyto score comes a few seconds in.' : 'Scoring starts after 8 seconds. Speak when the agent finishes.', 'ink-3');
  else if (band(S.scores.risk_score) === 'good') showHero('No change needed', 'Your audio is fine. The agent runs as usual.', 'ink-3');
  else showHero('Watching', 'Risk is up. The agent acts once it lasts.', 'ink-3');
  S.heroRest = true;                        // nothing decided is on show, so the next score may change this text
}
function showHero(title, why, t) {
  S.heroRest = false;
  const h = $('hero'); if ($('hero-t').textContent === title && $('hero-s').textContent === why) return;
  $('hero-t').textContent = title; $('hero-s').textContent = why; h.style.setProperty('--tone', tone(t));
  h.classList.remove('in'); void h.offsetWidth; h.classList.add('in');
}
function renderForce() {
  $('force').hidden = !S.modes.length; $('force-l').textContent = '';
  S.modes.forEach((d) => { const li = document.createElement('li'); li.textContent = d.title; $('force-l').append(li); });
}
// the card update is the agent's one tool call: Tyto can hold it
function onCard(status) {
  if (status === 'updated') stamp('Card updated', !S.sample && !settings.tyto_acts ? 'Tyto was watching only' : 'audio was good enough to commit', 'good', false);
  else if (status === 'held') stamp('Update held', 'details were taken on bad audio', 'bad', true);
  else stamp('Moved to a text link', 'the audio did not improve', 'main', false);
}
function stamp(text, sub, t, shake) {
  const el = $('stamp'); el.querySelector('b').textContent = text; el.querySelector('span').textContent = sub; el.style.setProperty('--tone', tone(t));
  $('head').classList.add('gone'); el.className = 'ty-stamp'; void el.offsetWidth; el.className = 'ty-stamp hit' + (shake ? ' shake' : '');
}
setInterval(() => { if (!S.live) return; const sec = Math.max(0, Math.floor((now() - S.startedAt) / 1000));
  $('clock').textContent = mmss(sec); }, 250);
const mmss = (sec) => String(Math.floor(sec / 60)).padStart(2, '0') + ':' + String(Math.floor(sec % 60)).padStart(2, '0');

// ---------------------------------------------------------------------------
// 3. After the call: rank calls by mean risk; open one to see risk over time
// ---------------------------------------------------------------------------
const DEGRADED = 0.30, FLAG_FRACTION = 0.20;   // as tyto_demo/brain.py
const WHY = {
  interfering_speech: 'Other voices compete with yours, like a nearby conversation or a TV.',
  speaker_reverb: 'Room reflections make your voice linger. You may be far from the mic.',
  noise: 'Background sounds like a fan or traffic can cover up your words.',
  packet_loss: 'Parts of the audio dropped out.',
  codec_degradation: 'Compression reduced audio detail.',
};
const WAVE_W = 1412;
function summarize(name, series, causeTotals) {       // for a call the bot did not save (the sample call)
  const risks = series.map((x) => x.risk), n = Math.max(1, risks.length);
  const mean = risks.reduce((a, b) => a + b, 0) / n, degraded = risks.filter((r) => r >= DEGRADED).length / n;
  const dominant = Object.entries(causeTotals).sort((a, b) => b[1] - a[1])[0];
  const times = series.map((x) => x.t);
  return { name, risks, times, duration: (times[times.length - 1] || 0) + 1, mean, degraded, flagged: degraded >= FLAG_FRACTION,
    cause: dominant ? dominant[0] : null, audio: null, decisions: S.log.slice() };
}
let CALLS = [], LOCAL = [], selected = null, sweep = 0;
let recentFirst = false;
$('sort-risk').onclick = () => { recentFirst = false; renderCalls(); };
$('sort-recent').onclick = () => { recentFirst = true; renderCalls(); };
async function loadCalls() {
  try {
    const saved = await (await fetch('/api/calls')).json();
    // Put the full start time first so two calls in one minute are distinct even on a narrow screen.
    CALLS = saved.map((c) => ({ id: c.id, name: c.id.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)$/, '$4:$5:$6 · $1-$2-$3'),
      rehearsal: c.rehearsal, risks: c.risks, times: c.times, duration: c.duration, mean: c.mean_risk,
      degraded: c.degraded_fraction, flagged: c.flagged, cause: c.dominant, audio: c.audio, decisions: c.decisions || [] }));
  } catch (e) { CALLS = []; }
}
function renderCalls() {
  // The API returns recordings newest first. The sample has no recording or call ID.
  const all = [...CALLS, ...LOCAL];
  if (!recentFirst) all.sort((a, b) => b.mean - a.mean);
  const shown = all.slice(0, 6);
  $('call-sort').hidden = all.length < 2;
  $('sort-risk').setAttribute('aria-pressed', String(!recentFirst));
  $('sort-recent').setAttribute('aria-pressed', String(recentFirst));
  const order = recentFirst ? ' calls, newest first' : ' calls, ranked by audio risk';
  $('calls-h1').textContent = all.length ? all.length.toLocaleString('en') + (all.length === 1 ? ' call' : order) : 'No calls yet';
  const limit = recentFirst ? ' · showing the latest ' : ' · showing the top ';
  $('calls-sub').textContent = all.length ? all.filter((c) => c.flagged).length + ' flagged for review' + (all.length > shown.length ? limit + shown.length : '')
    : 'Finish a call and it shows up here, with its recording.';
  $('list').textContent = '';
  shown.forEach((c, i) => {
    const b = band(c.mean), row = document.createElement('button');
    row.className = 'ty-row' + (c === selected ? ' sel' : ''); row.style.setProperty('--tone', tone(b)); row.style.animationDelay = (i * 120) + 'ms';
    row.innerHTML = '<span class="ty-row-i">' + (i + 1) + '</span><span class="ty-row-n"></span><span class="ty-row-r">' + c.mean.toFixed(2) +
      '</span><span class="ty-row-bar"><i style="width:' + (c.mean * 100).toFixed(1) + '%"></i></span><span class="ty-row-d">' + (c.cause ? LABEL[c.cause] : '-') + '</span>';
    row.querySelector('.ty-row-n').textContent = c.name;
    row.onclick = () => openDetail(c);
    $('list').append(row);
  });
}
function openDetail(c) {
  selected = c; const b = band(c.mean), player = $('player');
  $('dt-n').textContent = c.name; $('dt-r').style.setProperty('--tone', tone(b));
  const effects = Array.isArray(c.rehearsal) ? c.rehearsal : [];
  $('dt-rehearsal').hidden = !effects.length;
  $('dt-rehearsal').title = effects.join(', ');
  $('dt-chip').textContent = c.flagged ? 'Needs review' : 'Looks fine'; $('dt-chip').style.setProperty('--tone', tone(c.flagged ? 'bad' : 'good'));
  $('dt-v').textContent = c.mean.toFixed(2);
  $('dt-b').textContent = RISK_LABEL[b].replace(' ', '\u00a0'); // keep the label together beside the explanation
  $('dt-why').textContent = c.cause ? WHY[c.cause] : 'no audio problem stood out';
  // one bar per score, placed at the second it was taken; the first 5 s have no score
  const dur = Math.max(c.duration || 0, (c.times[c.times.length - 1] || 0), 1), w = WAVE_W / dur;
  const did = (c.decisions || []).filter((d) => d.on !== false);
  // seconds with no score: the first 5 s, and windows the agent talked through (its echo is not your audio)
  const gaps = []; let prev = 0;
  c.times.forEach((tm) => { if (tm - prev > 1.6) gaps.push([prev, tm - 1]); prev = tm; }); if (dur - prev > 1.6) gaps.push([prev, dur]);
  $('dt-skip').hidden = gaps.length < 2 && !(gaps[0] && gaps[0][0] > 0);
  $('dt-wave').innerHTML = gaps.map((g) => '<line class="skip" x1="' + (g[0] * w + 4).toFixed(1) + '" x2="' + (g[1] * w - 4).toFixed(1) + '" y1="85" y2="85"/>').join('') + c.risks.map((r, i) => { const h = 16 + 150 * r, x = Math.max(0, (c.times[i] - 1) * w);
    return '<rect x="' + x.toFixed(1) + '" y="' + (85 - h / 2).toFixed(1) + '" width="' + Math.max(2, w * 0.58).toFixed(1) + '" height="' + h.toFixed(1) +
      '" rx="2" style="fill:' + tone(band(r)) + '"/>'; }).join('') +
    did.map((d, i) => '<circle data-i="' + i + '" cx="' + Math.min(WAVE_W - 7, Math.max(7, d.t * w)).toFixed(1) + '" cy="9" r="7" style="fill:var(--main)"/>').join('') +
    '<line id="dt-ph" x1="0" y1="0" x2="0" y2="170" style="stroke:var(--ink);stroke-width:3"/>';
  // what the agent did, in order (a mode ending is not listed), and where the call goes next
  const trail = $('dt-trail'), cols = did.length > 16 && !phone.matches ? 3 : 2; trail.textContent = ''; trail.classList.toggle('many', cols === 3);
  trail.style.setProperty('--cols', cols); trail.style.setProperty('--rows', Math.ceil(Math.max(did.length, 1) / cols));
  did.forEach((d, i) => { const li = document.createElement('li'); li.innerHTML = '<b>' + mmss(d.t) + '</b>'; li.append(d.title);
    const dot = () => $('dt-wave').querySelector('circle[data-i="' + i + '"]');
    li.onmouseenter = () => dot() && dot().classList.add('hot'); li.onmouseleave = () => dot() && dot().classList.remove('hot');
    if (c.audio) { li.classList.add('seek'); li.onclick = () => { player.currentTime = Math.max(0, d.t - 2); player.play(); }; }
    trail.append(li); });
  if (!did.length) { const li = document.createElement('li'); li.textContent = 'No agent decisions'; trail.append(li); }
  $('dt-route').textContent = (c.flagged ? 'QA review. Kept out of training and evaluation sets.' : 'Nowhere special. Good enough for training and evaluation sets.') +
    (b !== 'good' || c.flagged ? ' Check the audio path first.' : ' If the call went wrong, look at prompts and tools.');
  $('detail').classList.add('on'); $('v-after').classList.add('open');
  player.pause(); cancelAnimationFrame(sweep);
  $('dt-play').hidden = !c.audio; $('dt-play').textContent = 'Play recording'; $('dt-time').textContent = c.audio ? '00:00 / ' + mmss(dur) : '';
  if (c.audio) { player.src = c.audio; setPlayhead(0, dur); } else sweepPlayhead(c);
  // the playhead follows the recording
  player.ontimeupdate = player.onseeked = () => { if (selected !== c) return; const d = player.duration || dur; setPlayhead(player.currentTime / d, d); };
  player.onplay = () => { $('dt-play').textContent = 'Pause'; (function follow() { if (selected !== c || player.paused) return;
    const d = player.duration || dur; setPlayhead(player.currentTime / d, d); sweep = requestAnimationFrame(follow); })(); };
  player.onpause = player.onended = () => { $('dt-play').textContent = 'Play recording'; };
  $('dt-wave').onclick = (e) => { if (!c.audio) return; const r = $('dt-wave').getBoundingClientRect();
    player.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (player.duration || dur); };
}
function setPlayhead(p, dur) {
  const ph = $('dt-ph'); if (!ph) return; const x = Math.max(0, Math.min(1, p)) * WAVE_W;
  ph.setAttribute('x1', x); ph.setAttribute('x2', x);
  $('dt-wave').querySelectorAll('rect').forEach((r) => r.classList.toggle('later', +r.getAttribute('x') > x));
  if (selected && selected.audio) $('dt-time').textContent = mmss(p * dur) + ' / ' + mmss(dur);
}
// a call with no recording (the sample call): the playhead sweeps once
function sweepPlayhead(c) {
  const t0 = performance.now();
  (function step() { if (selected !== c) return; const p = Math.min(1, (performance.now() - t0) / 6000);
    setPlayhead(p, 1); if (p < 1) sweep = requestAnimationFrame(step); })();
}
$('dt-play').onclick = () => { const p = $('player'); if (p.paused) p.play(); else p.pause(); };
function closeDetail() { $('player').pause(); cancelAnimationFrame(sweep); $('detail').classList.remove('on'); $('v-after').classList.remove('open'); selected = null; }
$('detail-x').onclick = () => { closeDetail(); renderCalls(); };

function onEnded(m) {
  const wasLive = S.live;
  S.live = false; $('live').classList.add('off'); $('live-l').textContent = (m && m.text) || 'Call ended';
  clearTimeout(S.heroTimer); S.modes = []; renderForce(); showHero('Call ended', '', 'ink-3');
  hangUp(false);
  // the live view goes back to its start, out of sight, so the next call is one press away
  if (m && m.call) loadCalls().then(() => show('after', () => { const c = CALLS.find((x) => x.id === m.call); if (c) openDetail(c); resetLive(); }));
  else if (m && m.sample && S.series.length) { const c = summarize('sample call · ' + new Date().toTimeString().slice(0, 5), S.series, S.causeTotals);
    LOCAL = [c]; loadCalls().then(() => show('after', () => { openDetail(c); resetLive(); })); }
  else if (wasLive) { resetLive(); $('note').textContent = (m && m.text) || 'Call ended'; }
}

// ---------------------------------------------------------------------------
// 3b. Turn-taking strip: who had the floor in the last seconds, from the bot's floor events.
//     You: solid = speech that had the floor, dashed outline = speech held back.
//     Agent: solid = speaking; the dotted lead-in is how long it waited after your last word.
// ---------------------------------------------------------------------------
const TAIL = 0.2;                           // a word is reported about when it ends
const callT = () => (S.replayT != null ? S.replayT : (now() - S.startedAt) / 1000);
let turnsRaf = 0;
function onFloor(m) {
  const F = S.floor, t = callT() - (m.ago || 0), you = F.you[F.you.length - 1], ag = F.agent[F.agent.length - 1];
  if (m.who === 'user') {
    if (m.ev === 'rule') { F.rule = m.words || 0; renderRule(); }
    else if (m.ev === 'start' || m.ev === 'held') { F.you.push({ a: t, last: t, b: null, held: m.ev === 'held', ignored: false }); if (m.ev === 'start') F.pending = null; }
    else if (!you) return;
    else if (m.ev === 'words') you.last = m.ago == null ? t : t - TAIL;      // with 'ago' the time is the word's end itself
    else if (m.ev === 'let_in') { you.held = false; you.last = t; F.pending = null; }
    else if (m.ev === 'stop') { you.b = t; if (!you.held) { F.pending = Math.min(t, you.last + TAIL); F.eot = t; S.ttfb = {}; } }
  } else if (m.ev === 'shield') F.shield = t;
  else if (m.ev === 'start') {
    // the wait runs from your last word, or from the end of the agent's own line if it was still talking then
    // a speech-to-speech model can answer before it has reported your turn as over
    if (F.pending == null && S.agent === 'live' && you && you.b == null && !you.held) F.pending = you.last + TAIL;
    // transcripts report a word late (Flux a little, a live model about 0.5 s): when VAD Voice Focus heard
    // your voice stop just before that, its time is the end of your turn
    const vf = S.vad.vf[S.vad.vf.length - 1], heard = vf && vf.b != null ? vf.b - tuning.vad_stop : null;
    if (F.pending != null && heard != null && you && heard > you.a && heard < F.pending && F.pending - heard < 2) F.pending = heard;
    const shield = t - F.shield < 10, from = F.pending == null ? null : Math.max(F.pending, ag && ag.b != null ? ag.b : 0);
    F.agent.push({ a: t, b: null, cut: false, shield, from: from != null && t - from < 15 && t - from >= 0.2 ? from : null });
    // for the developer panel: last word -> Flux ends the turn -> the agent is heard
    if (from != null && t - from < 15) { const eot = Math.max(from, Math.min(t, F.eot == null ? from : F.eot));
      S.lat.push(S.agent === 'live' ? { total: t - from, model: tuning.llm } : { end: eot - from, reply: t - eot, total: t - from, llm: S.ttfb.llm, tts: S.ttfb.tts, model: tuning.llm }); renderLat(); }
    F.pending = null; if (shield) F.shield = -99;
  } else if (m.ev === 'stop' && ag && ag.b == null) ag.b = t;
}
function floorBarge(outcome) {
  const F = S.floor, t = callT(), you = F.you.at(-1);
  // Live transcripts arrive late. Match the reply that overlapped the start of speech.
  const live = S.agent === 'live';
  const ag = live && you ? F.agent.findLast((a) => a.a <= you.a && (a.b == null || a.b >= you.a)) : F.agent.at(-1);
  if (outcome === 'interrupted' && ag && (live || ag.b == null || t - ag.b < 1)) {
    ag.cut = true; if (ag.b == null) ag.b = t;
  }
  if (outcome === 'ignored' && you) {
    you.ignored = true;
    if (live) F.pending = null;
  }
}
function renderRule() {
  const n = S.floor.rule, el = $('turns-rule'), vad = tuning.barge_from && tuning.barge_from !== 'flux';
  el.textContent = 'Stops the agent: ' + (S.agent === 'live' ? 'the model decides' : vad ? SOURCE[tuning.barge_from] : n ? n + ' words in one go' : 'any speech');
  el.classList.toggle('on', S.agent !== 'live' && (!!n || vad));
}
// the two ai-coustics VADs on your microphone: when each one hears a voice (developer panel)
function onVad(m) {
  const list = S.vad[m.model], t = callT(), last = list && list[list.length - 1]; if (!list) return;
  if (m.on) list.push({ a: t, b: null }); else if (last && last.b == null) last.b = t;
  $('vad-' + m.model).classList.toggle('on', !!m.on);
}
function onVadLevel(m) {
  for (const k of ['ms', 'vf']) if (k in m) { $('vad-' + k + '-bar').style.width = (m[k] * 100).toFixed(0) + '%'; $('vad-' + k + '-v').textContent = m[k].toFixed(2); }
}
function startTurns() { $('turns').hidden = false; cancelAnimationFrame(turnsRaf);
  (function loop() { drawTurns(); if (S.live) turnsRaf = requestAnimationFrame(loop); })(); }
function drawTurns() {
  const small = phone.matches, dev = !$('dev').hidden;      // the developer panel adds the two VAD lanes
  const G = small ? (dev ? { h: 78, ty: 9, y: 13, v: 27, vs: 7, vh: 3, ta: 57, a: 61, bar: 8 } : { h: 60, ty: 9, y: 13, ta: 39, a: 43, bar: 8 })
    : (dev ? { h: 116, ty: 16, y: 24, v: 47, vs: 10, vh: 4, ta: 90, a: 98, bar: 14 } : { h: 92, ty: 16, y: 24, ta: 66, a: 74, bar: 14 });
  const F = S.floor, W = $('turns-lanes').clientWidth, span = small ? 14 : 24, pps = W / span, t = callT();
  if (!W) return;
  const x = (v) => W - (t - v) * pps, n = (v) => v.toFixed(1), r = G.bar / 4;
  F.you = F.you.filter((s) => (s.b == null ? t : s.b) > t - span - 2); F.agent = F.agent.filter((s) => (s.b == null ? t : s.b) > t - span - 2);
  let out = '<line class="lane" x1="0" x2="' + W + '" y1="' + (G.y + G.bar / 2) + '" y2="' + (G.y + G.bar / 2) + '"/>' +
    '<line class="lane" x1="0" x2="' + W + '" y1="' + (G.a + G.bar / 2) + '" y2="' + (G.a + G.bar / 2) + '"/>';
  const rect = (a, b, y, cls) => { const x1 = Math.max(-20, x(a)), w = Math.max(3, x(b) - x1);
    return '<rect class="' + cls + '" x="' + n(x1) + '" y="' + y + '" width="' + n(w) + '" height="' + G.bar + '" rx="' + r + '"/>'; };
  const dots = (a, b) => (x(b) - x(a) > 6 ? '<line class="wait" x1="' + n(x(a) + 3) + '" x2="' + n(x(b) - 5) + '" y1="' + (G.a + G.bar / 2) + '" y2="' + (G.a + G.bar / 2) + '"/>' : '');
  // labels: newest first, the events before the timings; one that would sit on another is left out
  const labels = [], cw = small ? 5.7 : 8.9;
  const label = (text, at, y, cls, end, prio) => labels.push({ text, y, cls, end, prio, a: end ? at - text.length * cw : at, b: end ? at : at + text.length * cw, at });
  ['ms', 'vf'].forEach((m, i) => { S.vad[m] = S.vad[m].filter((v) => (v.b == null ? t : v.b) > t - span - 2);
    if (!dev) return;
    S.vad[m].forEach((v) => { const x1 = Math.max(-20, x(v.a)), w = Math.max(2, x(v.b == null ? t : v.b) - x1);
      out += '<rect class="vad ' + m + '" x="' + n(x1) + '" y="' + (G.v + i * G.vs) + '" width="' + n(w) + '" height="' + G.vh + '" rx="' + G.vh / 2 + '"/>'; }); });
  let open = null;                          // you paused: the agent is deciding whether you are done
  F.you.forEach((s) => {
    // between two words the bar runs on; after a second of nothing it ends at the last word
    const end = s.b != null ? Math.min(s.b, s.last + TAIL) : (t - s.last < 1.2 ? t : s.last + TAIL);
    out += rect(s.a, Math.max(end, s.a), G.y, s.held || s.ignored ? 'held' : 'you');
    if (s.ignored) label('ignored', x(s.a), G.ty, '', false, 2);
    if (s.b == null && !s.held && t - s.last >= 1.2) open = s.last + TAIL;
  });
  F.agent.forEach((s) => {
    const end = s.b == null ? t : s.b;
    out += rect(s.a, end, G.a, s.shield ? 'agent shield' : 'agent');
    if (s.from != null) { out += dots(s.from, s.a); label('waited ' + n(s.a - s.from) + ' s', x(s.a) - 6, G.ta, '', true, 1); }
    if (s.shield) label('cannot be interrupted', x(s.a), G.ta, 'main', false, 2);
    // Speech that reached the mic but never opened a turn is an overlap.
    // Only the bot can say that a proposed turn was actually ignored.
    if (!s.cut && !s.shield && !S.sample && s.b != null && t - s.b > 1) {
      const overlaps = (v) => Math.min(v.b ?? t, end) - Math.max(v.a, s.a) >= .5;
      const heard = S.vad.vf.some(overlaps) || (s.voices && S.vad.ms.some(overlaps));
      if (heard && !F.you.some((u) => u.a <= end && (u.b ?? t) >= s.a))
        label('speech overlap', x(s.a), G.ta, 'main', false, 2);
    }
    if (s.cut) { out += '<rect class="cut" x="' + n(x(end) - 1) + '" y="' + (G.a - 5) + '" width="3" height="' + (G.bar + 10) + '" rx="1.5"/>';
      label('cut off', x(end) + 8, G.ta, 'bad', false, 2); }
  });
  // right now: the agent is waiting on you, or working on its reply
  const lastAg = F.agent[F.agent.length - 1], speaking = lastAg && lastAg.b == null;
  let from = open != null ? open : F.pending; if (from != null && lastAg && lastAg.b != null) from = Math.max(from, lastAg.b);
  if (S.live && !speaking && from != null && t - from < 12) { out += dots(from, t + 5 / pps); label(n(t - from) + ' s', W - 2, G.ta, '', true, 3); }
  const placed = [];
  labels.sort((p, q) => q.prio - p.prio || q.at - p.at).forEach((l) => {
    if (l.a < W * 0.08 || l.b > W || placed.some((o) => o.y === l.y && l.a < o.b + 8 && o.a < l.b + 8)) return;
    placed.push(l); out += '<text class="' + l.cls + '"' + (l.end ? ' text-anchor="end"' : '') + ' x="' + n(l.at) + '" y="' + l.y + '">' + l.text + '</text>'; });
  const svg = $('turns-svg'); svg.setAttribute('viewBox', '0 0 ' + W + ' ' + G.h); svg.innerHTML = out;
}

// ---------------------------------------------------------------------------
// 4. Views and the wipe between them
// ---------------------------------------------------------------------------
function show(view, then) {
  const w = $('wipe');
  w.className = 'ty-wipe'; void w.offsetWidth; w.className = 'ty-wipe cover';
  setTimeout(() => {
    $('v-live').hidden = view !== 'live'; $('v-after').hidden = view !== 'after';
    if (view !== 'after') $('player').pause();      // a recording does not play on behind the live view
    $('b-live').classList.toggle('on', view === 'live'); $('b-after').classList.toggle('on', view === 'after');
    if (view === 'after') { closeDetail(); renderCalls(); }
    if (then) then();   // under the wipe, so an opened call is there when it lifts
    if (phone.matches) scrollTo(0, 0);
    w.className = 'ty-wipe cover uncover';
  }, 480);
}
$('b-live').onclick = () => show('live');
$('b-after').onclick = () => loadCalls().then(() => show('after'));

// desktop: the stage is at least 1920 x 1080 and scaled to fit; the spare width or height of a
// window that is not 16:9 goes to the stage, so nothing is letterboxed (up to 21:9 and 4:3).
// Phones: one column, no scaling (app.css)
const phone = matchMedia('(max-aspect-ratio: 4/5)');
function fit() { const f = $('fit');
  if (phone.matches) { f.style.transform = ''; f.style.removeProperty('--stage-w'); f.style.removeProperty('--stage-h'); return; }
  const s = Math.min(innerWidth / 1920, innerHeight / 1080);
  const w = Math.min(innerWidth / s, 2560), h = Math.min(innerHeight / s, 1440);
  f.style.setProperty('--stage-w', w + 'px'); f.style.setProperty('--stage-h', h + 'px');
  f.style.transform = 'translate(' + (innerWidth - w * s) / 2 + 'px,' + (innerHeight - h * s) / 2 + 'px) scale(' + s + ')'; }
addEventListener('resize', fit); phone.addEventListener('change', fit); fit();

// ---------------------------------------------------------------------------
// 5. The call: WebRTC locally, WebSocket on the hosted demo
// ---------------------------------------------------------------------------
let pc = null, dc = null, mic = null, pingTimer = 0, endTimer = 0, timers = [];
let stopSocketAudio = null;
const saved = JSON.parse(localStorage.getItem('tyto-demo-settings') || '{}');
const settings = { nudge_threshold: saved.nudge_threshold || 0.40, tyto_acts: saved.tyto_acts !== false, agent: saved.agent === 'live' ? 'live' : 'cascade' };

function setCallUi(state) {            // 'idle' | 'connecting' | 'live'
  S.connecting = state === 'connecting';
  syncKnobs();
  $('b-call').disabled = state !== 'idle'; $('b-call').textContent = state === 'connecting' ? 'Connecting…' : 'Start call';
  $('b-sample').hidden = state !== 'idle'; $('b-hangup').hidden = state === 'idle';
}
function channelOpen() { return dc?.readyState === 'open' || dc?.readyState === WebSocket.OPEN; }
function sendToBot(msg) { if (channelOpen()) dc.send(JSON.stringify(msg)); }
function fail(text) { hangUp(false); resetLive(); $('note').textContent = text; }

// JSON controls share the socket with mono PCM16. The browser resamples the
// microphone to 16 kHz. Pipecat sends the agent's voice at 24 kHz.
async function startSocketCall(call) {
  const capture = new AudioContext({ sampleRate: 16000 });
  const playback = new AudioContext({ sampleRate: 24000 });
  const sources = new Set();
  let head = 0, tap;
  function clearPlayback() {
    for (const source of sources) source.stop();
    sources.clear(); head = 0;
  }
  function play(data) {
    const samples = new Int16Array(data);
    const buffer = playback.createBuffer(1, samples.length, 24000);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; ++i) channel[i] = samples[i] / 32768;
    const source = playback.createBufferSource();
    source.buffer = buffer; source.connect(playback.destination);
    sources.add(source); source.onended = () => sources.delete(source);
    // Allow for network jitter at the start of each utterance.
    if (head <= playback.currentTime) head = playback.currentTime + 0.06;
    source.start(head); head += buffer.duration;
  }
  const deadline = setTimeout(() => fail('The agent took too long to connect. Try again.'), 60000);
  stopSocketAudio = () => {
    clearTimeout(deadline);
    if (tap) { tap.port.close(); tap.disconnect(); }
    clearPlayback(); capture.close(); playback.close();
  };
  await Promise.all([capture.resume(), playback.resume(), capture.audioWorklet.addModule('/web/mic.js')]);
  if (S !== call) return;
  tap = new AudioWorkletNode(capture, 'mic', { numberOfOutputs: 0 });
  const params = new URLSearchParams({ agent: settings.agent, tyto_acts: settings.tyto_acts, ...manual[settings.agent] });
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(protocol + '//' + location.host + '/ws?' + params);
  dc = socket;
  socket.binaryType = 'arraybuffer';
  tap.port.onmessage = ({ data }) => {
    if (dc === socket && S.live && socket.readyState === WebSocket.OPEN) socket.send(data);
  };
  socket.onclose = () => {
    if (dc === socket) fail(S.live ? 'Disconnected. Start a new call.' : 'Could not connect to the agent. Reload and try again.');
  };
  socket.onmessage = ({ data }) => {
    if (dc !== socket) return;
    if (data instanceof ArrayBuffer) return play(data);
    const message = JSON.parse(data);
    if (message.type === 'error') return fail(message.text || 'The agent is unavailable. Try again.');
    if (message.type === 'clear') return clearPlayback();
    if (message.type === 'status' && message.state === 'live' && !S.live) {
      clearTimeout(deadline);
      sendToBot({ type: 'settings', ...settings, rehearsal: inputMode });
      capture.createMediaStreamSource(mic).connect(tap);
    }
    handle(message);
  };
}

async function startCall() {
  stopSample(); resetLive(); setDrawer(false); clock0 = 0; clockOff = 0; setCallUi('connecting');
  const call = S;
  if (!$('v-after').hidden) show('live');
  try {
    // Tyto has to hear the raw room, so the browser's noise suppression and gain control stay off
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false } });
    if (S !== call) return stream.getTracks().forEach((track) => track.stop());
    mic = stream;
  } catch (e) { if (S === call) fail('The microphone is blocked. Allow it for this page and start again.'); return; }
  if (document.documentElement.dataset.transport === 'websocket') {
    try { await startSocketCall(call); }
    catch (e) { if (S === call) fail('Could not start the audio connection. Reload and try again.'); }
    return;
  }
  try {
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
    pc = new RTCPeerConnection({ iceServers: local ? [] : [{ urls: 'stun:stun.l.google.com:19302' }] });
    const conn = pc;
    pc.addTransceiver(mic.getAudioTracks()[0], { direction: 'sendrecv' });
    pc.ontrack = (e) => { $('agent-audio').srcObject = e.streams[0] || new MediaStream([e.track]); $('agent-audio').play().catch(() => {}); };
    pc.onconnectionstatechange = () => { if (pc === conn && ['failed', 'closed'].includes(conn.connectionState)) onEnded({ text: 'Disconnected' }); };
    dc = pc.createDataChannel('demo', { ordered: true });
    dc.onopen = () => { if (pc !== conn) return;
      pingTimer = setInterval(() => { if (dc && dc.readyState === 'open') dc.send('ping: ' + Date.now()); }, 1000);
      sendToBot({ type: 'settings', ...settings, rehearsal: inputMode }); };
    dc.onmessage = (e) => { let m; try { m = JSON.parse(e.data); } catch (err) { return; }
      if (m.type === 'signalling') { if (m.message && m.message.type === 'peerLeft') onEnded({ text: 'Call ended' }); return; }
      if (pc === conn) handle(m); };
    await conn.setLocalDescription(await conn.createOffer());
    await new Promise((done) => {      // send the offer with its candidates in it
      if (conn.iceGatheringState === 'complete') return done();
      const t = setTimeout(done, 2000);
      conn.addEventListener('icegatheringstatechange', () => { if (conn.iceGatheringState === 'complete') { clearTimeout(t); done(); } });
    });
    if (pc !== conn) return;
    const res = await fetch('/api/offer', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type, request_data: { agent: settings.agent, tyto_acts: settings.tyto_acts, tuning: manual[settings.agent] } }) });
    if (!res.ok) throw new Error('offer refused: ' + res.status);
    if (pc === conn) await conn.setRemoteDescription(await res.json());
  } catch (e) { if (S === call) { console.error(e); fail('Could not reach the agent. Is bot.py running?'); } }
}

// ask the bot to end the call: it saves the recording and answers "ended" with the call's id
function requestHangUp() {
  if (timers.length) { stopSample(); resetLive(); setCallUi('idle'); return; }
  if (channelOpen() && (!stopSocketAudio || S.live)) { sendToBot({ type: 'hangup' }); $('b-hangup').disabled = true;
    endTimer = setTimeout(() => onEnded({ text: 'Call ended' }), 5000); }
  else { hangUp(); resetLive(); }
}
function hangUp() {
  inputMode = 'mic'; renderInput();
  clearInterval(pingTimer); clearTimeout(endTimer); $('b-hangup').disabled = false;
  if (stopSocketAudio) { stopSocketAudio(); stopSocketAudio = null; }
  if (dc) { dc.onmessage = null; try { dc.close(); } catch (e) {} dc = null; }
  if (pc) { const old = pc; pc = null; old.onconnectionstatechange = null; try { old.close(); } catch (e) {} }
  if (mic) { mic.getTracks().forEach((t) => t.stop()); mic = null; }
  $('agent-audio').srcObject = null; setCallUi('idle');
}
$('b-call').onclick = startCall; $('b-hangup').onclick = requestHangUp; $('detail-new').onclick = startCall;
addEventListener('pagehide', () => sendToBot({ type: 'hangup' }));

// settings drawer
// Effects are per call and never stored. Number keys only work in a live call.
let inputMode = 'mic';
const effects = {
  mic: ['Mic only', 'Use number keys during a live call to change the audio Tyto, the agent and the recording receive. Press 0 to clear.'],
  voices: ['Voices', WHY.interfering_speech + ' Pause for ten seconds, then speak.'],
  noise: ['Noise', WHY.noise + ' Pause briefly, then speak over the fan.'],
  reverb: ['Reverb', WHY.speaker_reverb + ' Speak in full sentences and listen back.'],
  crowd: ['Crowd', 'Adds a crowd. Pause until risk reaches 0.40, then give a detail. Press 0 before confirming.'],
  dropouts: ['Dropouts', 'Cuts gaps into your voice. Speak continuously for about ten seconds, then press 0 and repeat.'],
  quiet: ['Quiet', 'Turns your mic down. Speak in full sentences for at least ten seconds, then press 0.'],
};
const inputButtons = Array.from($('effects').querySelectorAll('button'));
function renderInput() {
  for (const b of inputButtons) {
    b.disabled = !!S.sample;
    b.setAttribute('aria-pressed', String(b.dataset.mode === inputMode));
  }
  $('effect-hint').textContent = S.sample ? 'Rehearsal effects are available on live calls.' : effects[inputMode][1];
  $('input-badge').hidden = inputMode === 'mic' || !!S.sample;
  $('input-badge').textContent = 'Rehearsal · ' + effects[inputMode][0] + ' ×';
}
function selectInput(mode) {
  if (S.sample) return;
  if (channelOpen()) sendToBot({ type: 'settings', rehearsal: mode });
  else { inputMode = mode; renderInput(); }
}
inputButtons.forEach((b) => { b.onclick = () => selectInput(b.dataset.mode); });
$('input-badge').onclick = () => selectInput('mic');
addEventListener('keydown', (e) => {
  if (!S.live || S.sample || $('v-live').hidden || e.repeat || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
  if (e.target.matches('input, select, textarea, [contenteditable]')) return;
  const button = inputButtons[e.key];
  if (/^[0-6]$/.test(e.key) && button) selectInput(button.dataset.mode);
});

function syncSettings() {
  for (const key of ['set-nudge', 'k-risk']) {
    $(key).value = settings.nudge_threshold;
    $(key + '-v').textContent = (+settings.nudge_threshold).toFixed(2);
  }
  $('set-acts').checked = $('k-acts').checked = settings.tyto_acts;
}
function saveSettings() { localStorage.setItem('tyto-demo-settings', JSON.stringify(settings)); sendToBot({ type: 'settings', ...settings }); syncSettings(); }
$('set-nudge').oninput = $('k-risk').oninput = (e) => { settings.nudge_threshold = +e.target.value; saveSettings(); };
$('set-acts').onchange = $('k-acts').onchange = (e) => {
  settings.tyto_acts = e.target.checked; saveSettings(); syncKnobs();
  if (!S.sample) { clearTimeout(S.heroTimer); S.modes = []; renderForce(); restHero(); }
};
function setDrawer(open) {
  $('drawer').hidden = !open;
  $('b-settings').classList.toggle('on', open);
  $('b-settings').setAttribute('aria-expanded', String(open));
  if (open) showDev(false);
}
$('b-settings').onclick = () => setDrawer($('drawer').hidden);
addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  if (!$('drawer').hidden) { setDrawer(false); $('b-settings').focus(); }
  else if (!$('dev').hidden) showDev(false);
  else if (selected) $('detail-x').click();
});

// ---------------------------------------------------------------------------
// 5b. Developer panel (press D): the pipeline's stack, its turn-taking knobs, and what
//     each turn cost in time. The bot owns the values and reports every change, so the
//     sliders also move when Tyto moves them.
// ---------------------------------------------------------------------------
const KNOB = { min_words: (v) => (v ? v + ' words' : 'any speech'), eot_threshold: (v) => (+v).toFixed(2),
  eot_timeout_ms: (v) => (v / 1000).toFixed(2) + ' s', speed: (v) => (+v).toFixed(2) + '×',
  vad_threshold: (v) => (+v).toFixed(2), vad_start: (v) => (+v).toFixed(2) + ' s', vad_stop: (v) => (+v).toFixed(2) + ' s',
  quiet_cap: (v) => (+v ? (+v).toFixed(2) + ' s' : 'off') };
const PICK = ['llm', 'barge_from', 'end_from'], SOURCE = { flux: 'Flux', ms: 'VAD Multi Speaker', vf: 'VAD Voice Focus' };
// User choices survive separate calls in this tab. Tyto's temporary changes
// and scripted messages never overwrite the user's starting values.
const manual = { cascade: {}, live: {} };
let presets = {}, tuning = {}, tunedBy = {}, controls = null;
function prepareKnobs() {
  const preset = presets[settings.agent];
  tuning = { ...preset?.defaults, ...manual[settings.agent] };
  controls = preset?.controls || null;
  tunedBy = {};
  const llm = preset?.llms.find(([id]) => id === tuning.llm);
  renderStack((preset?.stack || []).map(row => row[0] === 'LLM' && llm ? ['LLM', llm.join(', ')] : row));
  renderLlms(preset?.llms || []);
  renderSources(preset?.sources || []);
  syncKnobs();
}
function syncKnobs() {
  const agent = S.agent || settings.agent, modelOwnsTurns = agent === 'live', sample = !!S.sample;
  const connecting = S.connecting && !S.live;
  for (const k in KNOB) {
    if (tuning[k] == null) continue;
    $('k-' + k).value = tuning[k]; $('k-' + k + '-v').textContent = KNOB[k](tuning[k]);
  }
  PICK.forEach((k) => { if (tuning[k]) $('k-' + k).value = tuning[k]; });
  $('dev').style.setProperty('--thr', (tuning.vad_threshold ?? 0.7) * 100 + '%');
  for (const k of [...Object.keys(KNOB), ...PICK]) {
    const el = $('k-' + k), by = $('k-' + k + '-by');
    if (by) by.textContent = tunedBy[k] === 'tyto' ? 'Tyto' : '';
    const supported = sample ? k in tuning : controls?.includes(k);
    const source = k === 'min_words' ? tuning.barge_from : k === 'quiet_cap' ? tuning.end_from : null;
    const inactive = source && source !== 'flux';
    const label = el.closest('label');
    label.hidden = !supported;
    el.disabled = sample || connecting || !supported || !!inactive;
    label.title = inactive ? 'Choose Flux for ' + (k === 'min_words' ? 'barge-in' : 'end of turn') + ' in the VAD tab.' : '';
    if (inactive) $('k-' + k + '-v').textContent = 'Flux only';
  }
  $('k-agent').value = sample ? 'cascade' : settings.agent;
  $('agent-label').textContent = S.live && !sample ? 'Agent for the next call' : 'Agent';
  $('k-agent').disabled = sample || connecting;
  for (const key of ['set-acts', 'set-nudge', 'k-acts', 'k-risk']) $(key).disabled = sample;
  $('dev-status').textContent = sample ? 'Scripted sample. Start a live call to try your settings.'
    : connecting ? 'Connecting…' : S.live ? 'On this call · ' + (modelOwnsTurns ? 'Speech to speech' : 'Cascaded')
    : controls ? 'Changes apply from the next call in this tab.' : 'Connect to the demo server to load tuning options.';
  $('agent-note').textContent = modelOwnsTurns
    ? 'The model sets its own timing and voice. Choose Cascaded in Stack to control interruptions and speed.'
    : settings.tyto_acts ? 'Tyto can adjust timing and speed as the audio changes.' : 'The agent keeps your manual settings.';
  $('agent-note').hidden = sample;
  $('dev-reset').hidden = sample || connecting || !presets[agent] || !Object.keys(manual[agent]).length;
  $('dev-latency').hidden = !S.live;
  $('dev-note').textContent = modelOwnsTurns ? 'Total time from your last word to the first sound of the reply.'
    : 'LLM and TTS show time to first byte. Total runs from your last word to the first sound of the reply.';
}
function adjust(k, value) {
  if (S.sample || !controls?.includes(k)) return;
  const agent = S.agent || settings.agent;
  manual[agent][k] = value;
  if (channelOpen()) sendToBot({ type: 'tune', [k]: value });
  else prepareKnobs();
}
$('dev-reset').onclick = () => {
  const agent = S.agent || settings.agent, defaults = presets[agent].defaults;
  const changes = Object.fromEntries(Object.keys(manual[agent]).map(k => [k, defaults[k]]));
  manual[agent] = {};
  if (channelOpen()) sendToBot({ type: 'tune', ...changes });
  else prepareKnobs();
};
function onTuning(m) {
  (m.changed || []).forEach((k) => { tunedBy[k] = m.by; }); if (m.by === 'start') tunedBy = {};
  for (const k of [...Object.keys(KNOB), ...PICK]) if (k in m) tuning[k] = m[k];
  if (m.by === 'you' && m.changed?.length) {
    const mode = { min_words: 'barge_in', barge_from: 'barge_in', end_from: 'turn_end',
      eot_threshold: 'wait', eot_timeout_ms: 'wait', speed: 'brief' };
    const before = S.modes.length;
    S.modes = S.modes.filter(d => !m.changed.some(k => mode[k] === d.key));
    if (before !== S.modes.length) { renderForce(); restHero(); }
  }
  syncKnobs(); renderRule();
}
function renderStack(rows) {
  $('dev-stack').textContent = '';
  rows.forEach(([k, v]) => { const dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = k; dd.textContent = v; $('dev-stack').append(dt, dd); });
}
function renderLlms(list) {
  $('k-llm').textContent = '';
  list.forEach(([id, note]) => { const o = document.createElement('option'); o.value = id; o.textContent = id + ' \u00b7 ' + note; $('k-llm').append(o); });
  if (tuning.llm) $('k-llm').value = tuning.llm;
}
function renderSources(list) {
  list.forEach(([id, name]) => { SOURCE[id] = name; });
  ['barge_from', 'end_from'].forEach((k) => { $('k-' + k).textContent = '';
    list.forEach(([id, name]) => { const o = document.createElement('option'); o.value = id; o.textContent = name; $('k-' + k).append(o); }); $('k-' + k).value = tuning[k]; });
}
function renderLat() {
  const f = (v) => (v == null || isNaN(v) ? '\u2013' : v.toFixed(2) + ' s'), rows = S.lat.slice(-3).reverse();
  const mean = (list, k) => { const v = list.map((r) => r[k]).filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
  const tr = (r, cls) => '<tr' + (cls ? ' class="' + cls + '"' : '') + '><td>' + f(r.end) + '</td><td>' + f(r.llm) + '</td><td>' + f(r.tts) + '</td><td>' + f(r.total) + '</td></tr>';
  $('dev-lat').innerHTML = '<tr><th>Turn end</th><th>LLM</th><th>TTS</th><th>Total</th></tr>' +
    (rows.length ? rows.map((r) => tr(r)).join('') : '<tr><td colspan="4">No turn yet</td></tr>');
  // one line per model used on this call, so a switch can be compared
  const by = {}; S.lat.forEach((r) => { (by[r.model || ''] = by[r.model || ''] || []).push(r); });
  $('dev-models').innerHTML = !rows.length ? '' : '<tr><th>Average</th><th>LLM</th><th>Total</th><th>Turns</th></tr>' +
    Object.keys(by).map((m) => '<tr' + (m === tuning.llm ? ' class="on"' : '') + '><td class="name">' + (m || 'sample') + '</td><td>' + f(mean(by[m], 'llm')) + '</td><td>' + f(mean(by[m], 'total')) + '</td><td>' + by[m].length + '</td></tr>').join('');
}
for (const k in KNOB) {
  $('k-' + k).oninput = (e) => { $('k-' + k + '-v').textContent = KNOB[k](+e.target.value); };
  $('k-' + k).onchange = (e) => adjust(k, +e.target.value);      // on release: a change reconnects the service
}
PICK.forEach((k) => { $('k-' + k).onchange = (e) => adjust(k, e.target.value); });
$('dev-tabs').onclick = (e) => { const pane = e.target.dataset.pane; if (!pane) return;
  document.querySelectorAll('#dev-tabs button').forEach((b) => b.classList.toggle('on', b === e.target));
  document.querySelectorAll('#dev > [data-pane]').forEach((el) => { el.hidden = el.dataset.pane !== pane; }); };
$('k-agent').onchange = (e) => {
  settings.agent = e.target.value;
  saveSettings();
  if (!S.live) prepareKnobs();
};
function showDev(on) { $('dev').hidden = !on; document.body.classList.toggle('dev', on); localStorage.setItem('tyto-demo-dev', on ? '1' : ''); if (on) { setDrawer(false); syncKnobs(); } }
addEventListener('keydown', (e) => { const t = e.target, typing = t && (t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type === 'text'));
  if ((e.key === 'd' || e.key === 'D') && !e.metaKey && !e.ctrlKey && !e.altKey && !typing) showDev($('dev').hidden); });


// ---------------------------------------------------------------------------
// 6. Sample call: the film's call, replayed as bot messages. No mic, no keys
// ---------------------------------------------------------------------------
function scenario() {
  const ev = [], at = (t, msg) => ev.push({ t, msg });
  const say = (who, t0, t1, text, cutAt) => {           // stream words as deltas, then the final line
    const w = text.split(' '), end = cutAt || t1, n = cutAt ? Math.max(1, Math.round(w.length * (cutAt - t0) / (t1 - t0))) : w.length;
    for (let i = 0; i < n; i++) at(t0 + (end - t0) * i / n, { type: 'transcript', who, text: (i ? ' ' : '') + w[i], final: false });
    at(end, { type: 'transcript', who, text: w.slice(0, n).join(' '), final: true });
    if (who === 'agent') { at(t0, { type: 'floor', who, ev: 'start' }); at(end, { type: 'floor', who, ev: 'stop' }); }
    else { at(t0, { type: 'floor', who, ev: 'start' }); for (let i = 1; i < n; i++) at(t0 + (end - t0) * i / n, { type: 'floor', who, ev: 'words' });
      at(end + 0.3, { type: 'floor', who, ev: 'stop' }); }
  };
  // a voice behind the caller: it takes the floor, or is held back once Tyto has changed the rule
  const voice = (t0, t1, held) => { at(t0, { type: 'floor', who: 'user', ev: held ? 'held' : 'start' });
    for (let v = t0 + 0.25; v < t1; v += 0.3) at(v, { type: 'floor', who: 'user', ev: 'words' }); at(t1, { type: 'floor', who: 'user', ev: 'stop' }); };
  voice(3.6, 4.2); voice(5.4, 6.0); voice(7.3, 7.9); voice(14.9, 15.6, true); voice(17.6, 18.4, true);
  at(0, { type: 'status', state: 'live', label: 'Sample' });
  at(0, { type: 'config', backend: 'scripted replay', stack: [['Call', 'Scripted sample']], llms: [], sources: Object.entries(SOURCE) });
  at(0, { type: 'tuning', barge_from: 'flux', end_from: 'flux', min_words: 0, eot_threshold: 0.7, eot_timeout_ms: 5000, speed: 1, by: 'start', changed: [] });
  say('user', 0.3, 2.5, 'Hi, I would like to update the card on my account.');
  say('agent', 2.8, 4.4, 'Sure, I can help with that.', 3.7); at(3.7, { type: 'barge_in', outcome: 'interrupted' });
  say('agent', 4.6, 6.2, 'To do that, I will need a few details.', 5.5); at(5.5, { type: 'barge_in', outcome: 'interrupted' });
  say('agent', 6.5, 8.2, 'First, could you confirm your name?', 7.4); at(7.4, { type: 'barge_in', outcome: 'interrupted' });
  say('agent', 8.3, 10.6, 'Sorry, was that you, or someone near you?');
  say('user', 11.0, 13.4, 'That wasn’t me. But it’s actually really busy here.');
  say('agent', 14.0, 20.5, 'It’s busy around you, so I’ll keep going unless you talk to me. To find your account, I’ll need the last four digits of your card.');
  at(15.6, { type: 'barge_in', outcome: 'ignored' }); at(18.4, { type: 'barge_in', outcome: 'ignored' });
  say('user', 21.0, 23.4, 'It’s 4 7 2 9.');
  say('agent', 24.0, 28.0, 'Sorry, the line is cutting out. Let me read that back: 4, 7, 2, 9?');
  say('user', 28.4, 29.6, 'Yes, that’s right.');
  // Tyto: first score after a full 5 s window, then one per second, smoothed like the bot (EMA 0.2 on risk, 0.3 on the rest)
  const tr = (k, t) => { let a = k[0]; if (t <= a[0]) return a[1]; for (const b of k.slice(1)) { if (t <= b[0]) return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]); a = b; } return a[1]; };
  const RAW = { risk_score: [[0, .2], [3, .58], [19, .62], [21, .72], [25, .7], [28, .4], [32, .28]], interfering_speech: [[0, .1], [3, .6], [19, .63], [22, .32], [27, .12]],
    noise: [[0, .22]], packet_loss: [[0, .02], [19.5, .03], [21, .6], [25, .6], [28, .1]], codec_degradation: [[0, .08]], speaker_reverb: [[0, .3]], speaker_loudness: [[0, .21]] };
  let sm = null, busy = false, lossy = false, fast = false;
  for (let t = 5; t <= 31; t++) {
    const raw = {}; for (const k in RAW) raw[k] = Math.max(0, Math.min(1, tr(RAW[k], t)));
    sm = sm ? Object.fromEntries(Object.keys(raw).map((k) => [k, sm[k] + (k === 'risk_score' ? 0.2 : 0.3) * (raw[k] - sm[k])])) : raw;
    at(t, { type: 'scores', scores: { ...sm } });
    // the same decisions the bot's policy makes on these scores (other voices have to last, as in the bot)
    const KN = { barge_in: (on) => ({ min_words: on ? 4 : 0 }), wait: (on) => ({ eot_threshold: on ? 0.85 : 0.7, eot_timeout_ms: on ? 8000 : 5000 }), brief: (on) => ({ speed: on ? 0.9 : 1 }),
      turn_end: (on) => ({ end_from: on ? 'vf' : 'flux' }) };
    const dec = (key, title, why, on) => { at(t + .05, { type: 'decision', key, title, why, on }); const k = KN[key](on); at(t + .05, { type: 'tuning', ...k, by: 'tyto', changed: Object.keys(k) }); };
    if (!busy && t >= 8 && sm.interfering_speech >= NOISY_TRIP) { busy = true; const v = 'Other voices around you (' + sm.interfering_speech.toFixed(2) + ')';
      fast = true; dec('turn_end', 'Listen for your pause', 'Other voices can keep a turn open. The agent waits for your voice to pause.', true);
      dec('barge_in', 'Wait for four words', v + '. A short burst of speech will no longer interrupt the agent.', true);
      at(t + .05, { type: 'floor', who: 'user', ev: 'rule', words: 4 }); }
    if (busy && sm.interfering_speech < 0.30) { busy = false; if (fast) { fast = false; dec('turn_end', 'Normal end of turn', 'The room is quiet again.', false); }
      dec('barge_in', 'Any speech interrupts again', 'The room is quiet again.', false); at(t + .05, { type: 'floor', who: 'user', ev: 'rule', words: 0 }); }
    if (!lossy && sm.packet_loss >= 0.45) { lossy = true; if (fast) { fast = false; dec('turn_end', 'Normal end of turn', 'The line is dropping out: a gap is not the end of your turn.', false); } const v = 'The line is dropping out (' + sm.packet_loss.toFixed(2) + ')';
      dec('brief', 'Speak slower and shorter', v + ': less is lost when a word goes missing.', true);
      dec('wait', 'Wait longer for you', v + ': a gap is not taken as the end of your turn.', true); }
  }
  at(23.5, { type: 'decision', key: 'confirm', title: 'Read it back first', why: 'Risk was 0.72 while you spoke: the agent confirms before acting.', on: null });
  at(31.5, { type: 'ended', text: 'Sample call ended', sample: true });
  return ev.sort((a, b) => a.t - b.t);
}
function stopSample() { timers.forEach(clearTimeout); timers = []; }
function playSample(from = 0) {
  hangUp(); stopSample(); resetLive();
  if (!$('v-live').hidden) start(); else show('live', start);
  function start() {
    // Keep the scripted agent independent of the next real call's selection.
    tuning = {}; tunedBy = {}; controls = null;
    const ev = scenario(); clock0 = performance.now(); clockOff = from * 1000; setCallUi('live');
    ev.filter((e) => e.t <= from).forEach((e) => { S.replayT = e.t; handle(e.msg); }); S.replayT = null;
    S.startedAt = 0;
    ev.filter((e) => e.t > from).forEach((e) => timers.push(setTimeout(() => { if (e.msg.type === 'ended') timers = []; handle(e.msg); }, (e.t - from) * 1000)));
  }
}
$('b-sample').onclick = () => playSample(0);

window.handle = handle; window.playSample = playSample; window.openDetail = openDetail; window.show = show;
resetLive(); syncSettings(); setCallUi('idle');
if (new URLSearchParams(location.search).has('dev') || localStorage.getItem('tyto-demo-dev')) showDev(true);
fetch('/api/controls').then(r => r.json()).then(data => {
  presets = data;
  if (!S.live && !S.connecting) prepareKnobs();
}).catch(() => {}); // The scripted sample also works without a server.
const q = new URLSearchParams(location.search); if (q.has('t')) playSample(+q.get('t'));
