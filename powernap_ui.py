"""Live web dashboard for PowerNap Lab.

Started by powernap_pi.py when you pass --web. Open http://powernap.local:8000
from any device on the same network.
"""

import io
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image


class DashboardState:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {}
        self.frame = None
        self.commands = queue.Queue()

    def update(self, **kwargs):
        with self.lock:
            self.data.update(kwargs)

    def set_frame(self, rgb):
        with self.lock:
            self.frame = rgb

    def snapshot(self):
        with self.lock:
            return dict(self.data)

    def jpeg(self, quality=75):
        with self.lock:
            frame = self.frame
        if frame is None:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame)).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def make_handler(state, show_video):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/state":
                data = state.snapshot()
                data["show_video"] = show_video
                self._send(200, json.dumps(data).encode("utf-8"), "application/json")
            elif path == "/frame.jpg" and show_video:
                self._send(200, state.jpeg(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/control":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                action = json.loads(self.rfile.read(length) or b"{}").get("action")
            except ValueError:
                action = None
            if action in ("on", "off"):
                state.commands.put(action)
                self._send(200, b'{"ok": true}', "application/json")
            else:
                self._send(400, b'{"ok": false}', "application/json")

    return Handler


def start_server(state, port=8000, show_video=True):
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(state, show_video))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PowerNap Lab</title>
<link rel="icon" href="data:,">
<style>
  :root {
    --bg: #0b0e13;
    --panel: #12161d;
    --panel-2: #171c25;
    --line: #232a36;
    --text: #e8ecf2;
    --muted: #8b95a5;
    --awake: #f5b942;
    --awake-soft: rgba(245, 185, 66, 0.14);
    --nap: #6f8cff;
    --nap-soft: rgba(111, 140, 255, 0.14);
    --good: #4cc38a;
    --warn: #ef6b5b;
    --mono: ui-monospace, "SF Mono", "Cascadia Mono", Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 22px 22px 40px; }
  header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; gap: 12px; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
    background: var(--panel-2); border: 1px solid var(--line);
  }
  h1 { font-size: 20px; margin: 0; letter-spacing: 0.2px; }
  .sub { color: var(--muted); font-size: 13px; }
  .conn { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 13px; white-space: nowrap; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); }
  .dot.live { background: var(--good); box-shadow: 0 0 0 4px rgba(76, 195, 138, 0.15); }

  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
  .card h2 {
    font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;
    color: var(--muted); margin: 0 0 14px;
  }

  .hero { display: flex; align-items: center; gap: 22px; transition: background 0.4s, border-color 0.4s; }
  .hero.on { background: linear-gradient(135deg, var(--awake-soft), var(--panel) 60%); border-color: rgba(245, 185, 66, 0.35); }
  .hero.off { background: linear-gradient(135deg, var(--nap-soft), var(--panel) 60%); border-color: rgba(111, 140, 255, 0.35); }
  .ring { position: relative; width: 132px; height: 132px; flex: none; }
  .ring svg { transform: rotate(-90deg); }
  .ring .icon { position: absolute; inset: 0; display: grid; place-items: center; }
  .state-label { font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }
  .state-big { font-size: 44px; font-weight: 700; line-height: 1.05; margin: 2px 0 6px; }
  .on .state-big { color: var(--awake); }
  .off .state-big { color: var(--nap); }
  .note { color: var(--text); font-size: 15px; }
  .buttons { display: flex; gap: 10px; margin-top: 14px; }
  button {
    font: inherit; font-size: 13px; font-weight: 600; padding: 8px 14px; border-radius: 9px; cursor: pointer;
    border: 1px solid var(--line); background: var(--panel-2); color: var(--text);
  }
  button:hover { border-color: #3a4456; }
  button:disabled { opacity: 0.4; cursor: default; }
  button:focus-visible { outline: 2px solid var(--nap); outline-offset: 2px; }

  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 16px; }
  .stat { background: var(--panel-2); border: 1px solid var(--line); border-radius: 10px; padding: 12px; }
  .stat .k { color: var(--muted); font-size: 12px; }
  .stat .v { font-family: var(--mono); font-size: 20px; margin-top: 4px; font-variant-numeric: tabular-nums; }

  .cam { position: relative; border-radius: 10px; overflow: hidden; background: #000; aspect-ratio: 4 / 3; }
  .cam img { width: 100%; height: 100%; object-fit: cover; display: block; transition: filter 0.4s; }
  .cam.off img { filter: brightness(0.35) saturate(0.4); }
  .cam .badge {
    position: absolute; left: 12px; top: 12px; padding: 6px 10px; border-radius: 8px; font-size: 13px; font-weight: 600;
    background: rgba(11, 14, 19, 0.78); border: 1px solid var(--line); backdrop-filter: blur(4px);
  }
  .cam .novideo { position: absolute; inset: 0; display: grid; place-items: center; color: var(--muted); }
  .meter { height: 8px; background: var(--panel-2); border-radius: 99px; overflow: hidden; border: 1px solid var(--line); }
  .meter > div { height: 100%; width: 0; border-radius: 99px; transition: width 0.2s; }
  .row { display: grid; grid-template-columns: 92px 1fr 52px; align-items: center; gap: 10px; margin: 9px 0; }
  .row .name { font-family: var(--mono); font-size: 13px; color: var(--muted); }
  .row .val { font-family: var(--mono); font-size: 13px; text-align: right; font-variant-numeric: tabular-nums; }
  .row.hot .name { color: var(--text); }
  .person-line { display: flex; justify-content: space-between; margin-top: 12px; font-size: 13px; color: var(--muted); }
  .person-line b { color: var(--text); font-family: var(--mono); font-weight: 500; }

  .wide { grid-column: 1 / -1; }
  canvas { width: 100%; height: 190px; display: block; }
  .legend { display: flex; gap: 16px; font-size: 12px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }

  .events { list-style: none; margin: 0; padding: 0; max-height: 248px; overflow: auto; }
  .events li {
    display: grid; grid-template-columns: 74px 1fr auto; gap: 10px; align-items: center;
    padding: 9px 2px; border-bottom: 1px solid var(--line); font-size: 14px;
  }
  .events li:last-child { border-bottom: 0; }
  .events li.empty { display: block; }
  .events .t { font-family: var(--mono); color: var(--muted); font-size: 12px; }
  .pill { font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 99px; letter-spacing: 0.5px; }
  .pill.on { background: var(--awake-soft); color: var(--awake); }
  .pill.off { background: var(--nap-soft); color: var(--nap); }
  .empty { color: var(--muted); font-size: 14px; }
  footer { color: var(--muted); font-size: 12px; margin-top: 18px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  footer span { font-family: var(--mono); }

  @media (max-width: 860px) {
    .grid { grid-template-columns: 1fr; }
    .stats { grid-template-columns: repeat(2, 1fr); }
    .hero { flex-direction: column; text-align: center; }
    .buttons { justify-content: center; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#f5b942" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></svg>
      </div>
      <div>
        <h1>PowerNap Lab</h1>
        <div class="sub">A computer lab that switches itself off &middot; SDG 7: Affordable and Clean Energy</div>
      </div>
    </div>
    <div class="conn"><span class="dot" id="dot"></span><span id="conn">Connecting</span></div>
  </header>

  <div class="grid">
    <div>
      <section class="card hero on" id="hero">
        <div class="ring">
          <svg width="132" height="132" viewBox="0 0 132 132" aria-hidden="true">
            <circle cx="66" cy="66" r="58" fill="none" stroke="#232a36" stroke-width="8"/>
            <circle id="arc" cx="66" cy="66" r="58" fill="none" stroke="#f5b942" stroke-width="8"
                    stroke-linecap="round" stroke-dasharray="364.4" stroke-dashoffset="0"/>
          </svg>
          <div class="icon" id="icon"></div>
        </div>
        <div>
          <div class="state-label">Lab power</div>
          <div class="state-big" id="stateBig">ON</div>
          <div class="note" id="note">Starting</div>
          <div class="buttons">
            <button id="btnOn" type="button">Turn on</button>
            <button id="btnOff" type="button">Turn off</button>
          </div>
        </div>
      </section>

      <div class="stats">
        <div class="stat"><div class="k">Running</div><div class="v" id="sUp">0:00</div></div>
        <div class="stat"><div class="k">Time off</div><div class="v" id="sOff">0:00</div></div>
        <div class="stat"><div class="k">Energy saved*</div><div class="v" id="sKwh">0.000</div></div>
        <div class="stat"><div class="k">Switches</div><div class="v" id="sEv">0</div></div>
      </div>

      <section class="card" style="margin-top:16px">
        <h2>Microphone: keyword spotting</h2>
        <div id="kwRows"></div>
        <div class="row" style="margin-top:14px">
          <span class="name">mic level</span>
          <div class="meter"><div id="micBar" style="background:#8b95a5"></div></div>
          <span class="val" id="micVal">0.000</span>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>Camera: person detection</h2>
      <div class="cam on" id="cam">
        <img id="frame" alt="Live camera view">
        <div class="badge" id="badge">Checking</div>
      </div>
      <div class="person-line"><span>Person probability</span><b id="pVal">0.00</b></div>
      <div class="meter" style="margin-top:6px"><div id="pBar" style="background:#4cc38a"></div></div>
      <div class="person-line"><span>Threshold</span><b id="pThr">0.60</b></div>
    </section>

    <section class="card wide">
      <h2>Last 2 minutes</h2>
      <canvas id="chart"></canvas>
      <div class="legend">
        <span><i style="background:#4cc38a"></i>Person probability</span>
        <span><i style="background:#8b95a5"></i>Person threshold</span>
        <span><i style="background:rgba(111,140,255,0.35)"></i>Lab OFF</span>
        <span><i style="background:#f5b942"></i>Switch event</span>
      </div>
    </section>

    <section class="card wide">
      <h2>Events</h2>
      <ul class="events" id="events"><li class="empty">No switches yet</li></ul>
    </section>
  </div>

  <footer>
    <div>*Estimate using an assumed lab load of <span id="watts">0</span> W while the lab is off.</div>
    <div>Inference on Pi: person <span id="vMs">-</span> ms &middot; keyword <span id="kMs">-</span> ms</div>
  </footer>
</div>

<script>
const $ = (id) => document.getElementById(id);
const SUN = '<svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="#f5b942" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.2M12 19.8V22M4.9 4.9l1.6 1.6M17.5 17.5l1.6 1.6M2 12h2.2M19.8 12H22M4.9 19.1l1.6-1.6M17.5 6.5l1.6-1.6"/></svg>';
const MOON = '<svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#6f8cff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>';
const EVENT_TEXT = {
  voice_off: 'Heard "off"',
  voice_on: 'Heard "on"',
  person_entered: 'Person walked in',
  empty_timeout: 'Room empty, timed out',
  manual_on: 'Turned on from dashboard',
  manual_off: 'Turned off from dashboard',
};
const ARC = 364.4;
const history = [];
let lastEventCount = -1;
let lastEvents = [];
let iconState = null;

function fmtTime(s) {
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(sec).padStart(2, '0');
}

function render(d) {
  const on = d.state === 'ON';
  $('hero').className = 'card hero ' + (on ? 'on' : 'off');
  $('stateBig').textContent = on ? 'ON' : 'OFF';
  if (iconState !== d.state) { $('icon').innerHTML = on ? SUN : MOON; iconState = d.state; }
  $('note').textContent = d.note || '';
  $('btnOn').disabled = on;
  $('btnOff').disabled = !on;
  const arc = $('arc');
  arc.setAttribute('stroke', on ? '#f5b942' : '#6f8cff');
  const frac = on && d.timeout ? Math.max(0, Math.min(1, d.countdown / d.timeout)) : 1;
  arc.setAttribute('stroke-dashoffset', String(ARC * (1 - frac)));

  $('sUp').textContent = fmtTime(d.uptime);
  $('sOff').textContent = fmtTime(d.time_off);
  $('sKwh').textContent = (d.energy_saved_kwh || 0).toFixed(3) + ' kWh';
  $('sEv').textContent = (d.events || []).length;
  $('watts').textContent = Math.round(d.lab_watts || 0);
  $('vMs').textContent = d.vww_ms != null ? d.vww_ms.toFixed(1) : '-';
  $('kMs').textContent = d.kws_ms != null ? d.kws_ms.toFixed(1) : '-';

  const p = d.person_prob || 0;
  $('pVal').textContent = p.toFixed(2);
  $('pThr').textContent = (d.person_threshold || 0).toFixed(2);
  $('pBar').style.width = (p * 100) + '%';
  $('pBar').style.background = d.person_present ? '#4cc38a' : '#5b6575';
  $('badge').textContent = d.person_present ? 'Person detected' : 'Room looks empty';
  $('badge').style.color = d.person_present ? '#4cc38a' : '#c3cad6';
  $('cam').className = 'cam ' + (on ? 'on' : 'off');

  const labels = d.kw_labels || [], probs = d.kw_probs || [];
  const top = probs.length ? probs.indexOf(Math.max(...probs)) : -1;
  $('kwRows').innerHTML = labels.map((name, i) => {
    const v = probs[i] || 0;
    const isCmd = name === 'off' || name === 'on';
    const color = isCmd ? (name === 'off' ? '#6f8cff' : '#f5b942') : '#5b6575';
    return '<div class="row' + (i === top ? ' hot' : '') + '"><span class="name">' + name.replace(/_/g, '') +
      '</span><div class="meter"><div style="width:' + (v * 100) + '%;background:' + color + '"></div></div>' +
      '<span class="val">' + v.toFixed(2) + '</span></div>';
  }).join('');
  const mic = d.mic_level || 0;
  $('micBar').style.width = Math.min(100, mic * 1000) + '%';
  $('micVal').textContent = mic.toFixed(3);

  const ev = d.events || [];
  if (ev.length !== lastEventCount) {
    lastEventCount = ev.length;
    $('events').innerHTML = ev.length ? ev.slice().reverse().map(e =>
      '<li><span class="t">' + e.clock + '</span><span>' + (EVENT_TEXT[e.event] || e.event) +
      '</span><span class="pill ' + (e.state === 'ON' ? 'on' : 'off') + '">' + e.state + '</span></li>'
    ).join('') : '<li class="empty">No switches yet</li>';
  }

  history.push({ t: d.uptime, p: p, on: on, thr: d.person_threshold });
  while (history.length && d.uptime - history[0].t > 120) history.shift();
  lastEvents = ev;
  drawChart(ev, d.uptime);
}

function drawChart(events, now) {
  const c = $('chart'), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const padL = 34, padB = 22, pw = w - padL - 8, ph = h - padB - 8;
  const x = t => padL + pw * (1 - (now - t) / 120);
  const y = v => 8 + ph * (1 - v);

  g.font = '11px ui-monospace, Consolas, monospace';
  g.fillStyle = '#8b95a5'; g.strokeStyle = '#232a36'; g.lineWidth = 1;
  [0, 0.5, 1].forEach(v => {
    g.beginPath(); g.moveTo(padL, y(v)); g.lineTo(padL + pw, y(v)); g.stroke();
    g.fillText(v.toFixed(1), 6, y(v) + 4);
  });
  ['-2:00', '-1:00', 'now'].forEach((s, i) => g.fillText(s, padL + pw * i / 2 - (i === 2 ? 20 : i ? 14 : 0), h - 6));

  for (let i = 0; i < history.length; i++) {
    if (history[i].on) continue;
    const x0 = x(history[i].t), x1 = i + 1 < history.length ? x(history[i + 1].t) : padL + pw;
    g.fillStyle = 'rgba(111,140,255,0.18)';
    g.fillRect(Math.max(padL, x0), 8, Math.max(1, x1 - x0), ph);
  }
  if (history.length) {
    g.setLineDash([4, 4]); g.strokeStyle = '#8b95a5';
    g.beginPath(); g.moveTo(padL, y(history[history.length - 1].thr)); g.lineTo(padL + pw, y(history[history.length - 1].thr)); g.stroke();
    g.setLineDash([]);
  }
  g.strokeStyle = '#4cc38a'; g.lineWidth = 2; g.beginPath();
  history.forEach((pt, i) => { const px = Math.max(padL, x(pt.t)); i ? g.lineTo(px, y(pt.p)) : g.moveTo(px, y(pt.p)); });
  g.stroke();
  g.fillStyle = '#f5b942';
  (events || []).forEach(e => {
    if (now - e.t > 120) return;
    g.fillRect(x(e.t) - 1, 8, 2, ph);
  });
}

async function poll() {
  try {
    const r = await fetch('/state', { cache: 'no-store' });
    const d = await r.json();
    $('dot').className = 'dot live'; $('conn').textContent = 'Live from Pi';
    render(d);
    if (!d.show_video && !$('cam').querySelector('.novideo')) {
      $('frame').remove();
      $('cam').insertAdjacentHTML('beforeend', '<div class="novideo">Video turned off</div>');
    }
  } catch (e) {
    $('dot').className = 'dot'; $('conn').textContent = 'Disconnected';
  }
  setTimeout(poll, 300);
}

function nextFrame() {
  const img = $('frame');
  if (!img) return;
  img.onload = img.onerror = () => setTimeout(nextFrame, 200);
  img.src = '/frame.jpg?t=' + Date.now();
}

async function control(action) {
  try { await fetch('/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }) }); }
  catch (e) {}
}
$('btnOn').onclick = () => control('on');
$('btnOff').onclick = () => control('off');
window.addEventListener('resize', () => history.length && drawChart(lastEvents, history[history.length - 1].t));
poll();
nextFrame();
</script>
</body>
</html>
"""
