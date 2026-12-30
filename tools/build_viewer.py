"""Build a 100% standalone HTML5 Canvas replay viewer (viewer/xiuzhen_replay.html).

Embeds:
  - AI-generated modular character parts (head.png, body.png, cloak.png) with
    clean white-background alpha removal, resized to 96x96 base64 PNGs.
  - Recorded replay + Chinese seasonal biographies (viewer/replay_data.json).
Double-click viewer/xiuzhen_replay.html in any browser — zero server needed.
"""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image


def strip_bg_floodfill(im: Image.Image) -> Image.Image:
    """Remove only the exterior near-white background via border flood-fill,
    preserving pale ivory faces/robes inside the ink outline."""
    from collections import deque
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    r = arr[..., 0].astype(np.float32)
    g = arr[..., 1].astype(np.float32)
    b = arr[..., 2].astype(np.float32)
    is_bg_cand = np.sqrt((255.0 - r) ** 2 + (255.0 - g) ** 2 + (255.0 - b) ** 2) < 48.0

    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if is_bg_cand[0, x]:
            visited[0, x] = True; q.append((0, x))
        if is_bg_cand[h - 1, x]:
            visited[h - 1, x] = True; q.append((h - 1, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True; q.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True; q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    arr[visited, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def load_part_b64(path: Path, size: int = 96) -> str:
    """Load PNG/JPG, strip exterior white background cleanly, crop/resize, return data URI."""
    im = Image.open(path)
    out = strip_bg_floodfill(im)
    out = out.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>修真人工生命 · 众生演化回放器</title>
<style>
  :root {
    --bg: #0c1017;
    --panel: #131924;
    --border: #232f42;
    --text: #e6edf3;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --gold: #f59e0b;
    --jade: #10b981;
    --crimson: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .title-block { display: flex; align-items: baseline; gap: 12px; }
  .title-block h1 { font-size: 16px; font-weight: 700; letter-spacing: 0.5px; color: #f8fafc; }
  .time-badge {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #7dd3fc;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
  }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select {
    background: #1b2434;
    color: var(--text);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    cursor: pointer;
    transition: all 0.15s;
  }
  button:hover, select:hover { border-color: var(--accent); background: #223047; }
  button.primary { background: #1d4ed8; border-color: #3b82f6; color: #fff; font-weight: 600; }
  button.primary:hover { background: #2563eb; }
  button.gold { background: rgba(245, 158, 11, 0.18); border-color: rgba(245, 158, 11, 0.5); color: #fcd34d; font-weight: 600; }
  button.gold:hover { background: rgba(245, 158, 11, 0.3); }
  .main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 340px;
    min-height: 0;
  }
  .canvas-wrap {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle at center, #111927 0%, #090d14 100%);
    overflow: hidden;
  }
  canvas#world {
    cursor: crosshair;
    box-shadow: 0 0 40px rgba(0,0,0,0.7);
    border: 1px solid var(--border);
    border-radius: 6px;
  }
  .hud-float {
    position: absolute;
    left: 14px;
    bottom: 14px;
    background: rgba(13, 18, 28, 0.86);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    gap: 14px;
    backdrop-filter: blur(6px);
  }
  .hud-float span b { color: var(--text); }
  .sidebar {
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .card {
    padding: 14px;
    border-bottom: 1px solid var(--border);
  }
  .portrait-row {
    display: flex;
    gap: 12px;
    align-items: center;
  }
  canvas#portrait {
    width: 84px;
    height: 84px;
    border-radius: 10px;
    background: radial-gradient(circle, #1c2638 0%, #0e1420 100%);
    border: 1px solid var(--border);
    flex-shrink: 0;
  }
  .hero-info { flex: 1; min-width: 0; }
  .hero-name { font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 6px; }
  .realm-tag {
    font-size: 11px;
    padding: 1px 7px;
    border-radius: 4px;
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.4);
  }
  .hero-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-group { margin-top: 8px; display: flex; flex-direction: column; gap: 5px; }
  .bar-row { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }
  .bar-track { flex: 1; height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; transition: width 0.12s; }
  .bar-hp { background: linear-gradient(90deg, #dc2626, #ef4444); }
  .bar-mp { background: linear-gradient(90deg, #2563eb, #38bdf8); }
  .bio-header {
    padding: 10px 14px 6px;
    font-size: 12.5px;
    font-weight: 600;
    color: #cbd5e1;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .bio-list {
    flex: 1;
    overflow-y: auto;
    padding: 6px 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .bio-item {
    padding: 7px 9px;
    border-radius: 6px;
    background: rgba(255,255,255,0.03);
    border: 1px solid transparent;
    font-size: 12px;
    line-height: 1.45;
    cursor: pointer;
    transition: all 0.12s;
  }
  .bio-item:hover { background: rgba(56,189,248,0.08); border-color: rgba(56,189,248,0.3); }
  .bio-item.active { background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.5); }
  .bio-time { font-size: 11px; color: #7dd3fc; font-weight: 600; margin-right: 6px; }
  .bio-type-breakthrough { color: #fcd34d; font-weight: 600; }
  .bio-type-death { color: #f87171; }
  .bio-type-mi { color: #c084fc; }
  .bio-type-kill { color: #fb7185; font-weight: 600; }
  .bio-type-insight { color: #34d399; }
  .bio-type-travel { color: #38bdf8; }
  .bio-type-guard { color: #4ade80; }
  .bio-type-stone { color: #fbbf24; }
  .scrubber-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 18px;
    background: var(--panel);
    border-top: 1px solid var(--border);
  }
  input[type=range] { flex: 1; accent-color: var(--accent); cursor: pointer; }
  .legend { font-size: 11.5px; color: var(--muted); display: flex; gap: 10px; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>修真人工生命 · 众生演化回放器</h1>
    <span class="time-badge" id="timeBadge">第1年·春（第 0 轮）</span>
  </div>
  <div class="controls">
    <button class="primary" id="btnPlay">暂停</button>
    <select id="selSpeed" title="播放速度">
      <option value="2">慢速 (2轮/秒)</option>
      <option value="6" selected>常速 (6轮/秒 ≈ 1.5年/秒)</option>
      <option value="15">快进 (15轮/秒)</option>
      <option value="30">极速 (30轮/秒)</option>
    </select>
    <button class="gold" id="btnRandomHero">🎲 随机绑定主角</button>
    <button id="btnCam">🌍 切换全局俯瞰</button>
    <button id="btnColorMode">🎨 配色：血缘师门</button>
    <button id="btnAutoSlow">⚡ 大事自动慢放：开</button>
  </div>
</header>

<div class="main">
  <div class="canvas-wrap">
    <canvas id="world" width="704" height="704"></canvas>
    <div class="hud-float">
      <span>存活人数 <b id="hudPop">0</b></span>
      <span>闭关中 <b id="hudChan">0</b></span>
      <span>本轮秘法 <b id="hudMi">0</b></span>
      <span>提示：<b>点击任意小人可切换绑定</b></span>
    </div>
  </div>
  <aside class="sidebar">
    <div class="card">
      <div class="portrait-row">
        <canvas id="portrait" width="96" height="96"></canvas>
        <div class="hero-info">
          <div class="hero-name">
            <span id="heroId">未绑定</span>
            <span class="realm-tag" id="heroRealm">-</span>
          </div>
          <div class="hero-sub" id="heroSub">点击“随机绑定主角”观察他的一生</div>
          <div class="bar-group">
            <div class="bar-row"><span>血</span><div class="bar-track"><div class="bar-fill bar-hp" id="barHp" style="width:0%"></div></div></div>
            <div class="bar-row"><span>蓝</span><div class="bar-track"><div class="bar-fill bar-mp" id="barMp" style="width:0%"></div></div></div>
          </div>
        </div>
      </div>
    </div>
    <div class="bio-header">
      <span>生平传记时间线（1轮 = 1季度）</span>
      <span id="bioCount" style="color:var(--muted);font-weight:400;">0 条记录</span>
    </div>
    <div class="bio-list" id="bioList"></div>
  </aside>
</div>

<div class="scrubber-bar">
  <span style="font-size:12px;color:var(--muted);" id="frameLabel">0 / 0</span>
  <input type="range" id="scrubber" min="0" max="100" value="0" />
  <div class="legend">
    <span><i class="dot" style="background:#475569"></i>山脉关隘</span>
    <span><i class="dot" style="background:#f59e0b"></i>灵脉灵眼</span>
    <span><i class="dot" style="background:#10b981"></i>闭关护体</span>
    <span><i class="dot" style="background:#ef4444"></i>血煞杀气</span>
    <span><i class="dot" style="background:#c084fc"></i>秘法波纹</span>
  </div>
</div>

<script>
const SPRITE_B64 = __SPRITES_JSON__;
const REPLAY = __REPLAY_JSON__;

// Load modular AI sprites
const sprites = {};
let spritesReady = 0;
for (const k of ["head", "body", "cloak"]) {
  const img = new Image();
  img.onload = () => { spritesReady++; if (spritesReady === 3) render(); };
  img.src = SPRITE_B64[k];
  sprites[k] = img;
}

// Offscreen tint cache: key -> canvas
const tintCache = new Map();
function getTintedSprite(partName, rgbStr) {
  const key = partName + "_" + rgbStr;
  if (tintCache.has(key)) return tintCache.get(key);
  const src = sprites[partName];
  if (!src || !src.complete) return null;
  const c = document.createElement("canvas");
  c.width = 64; c.height = 64;
  const ctx = c.getContext("2d");
  ctx.drawImage(src, 0, 0, 64, 64);
  // Multiply tint while keeping alpha
  ctx.globalCompositeOperation = "multiply";
  ctx.fillStyle = rgbStr;
  ctx.fillRect(0, 0, 64, 64);
  ctx.globalCompositeOperation = "destination-in";
  ctx.drawImage(src, 0, 0, 64, 64);
  ctx.globalCompositeOperation = "source-over";
  if (tintCache.size > 600) tintCache.clear();
  tintCache.set(key, c);
  return c;
}

function hashColor(aid, salt) {
  let h = (aid * 2654435761 + salt * 40503) >>> 0;
  const r = 100 + (h & 0x7f);
  const g = 100 + ((h >> 8) & 0x7f);
  const b = 100 + ((h >> 16) & 0x7f);
  return `rgb(${r},${g},${b})`;
}

function quantColor(r, g, b) {
  // Quantize to 12 levels for crisp cache reuse
  const q = v => Math.round(70 + Math.min(1, Math.max(0, v)) * 185);
  const rq = Math.round(q(r) / 20) * 20;
  const gq = Math.round(q(g) / 20) * 20;
  const bq = Math.round(q(b) / 20) * 20;
  return `rgb(${rq},${gq},${bq})`;
}

function drawCharacter(ctx, cx, cy, sz, aid, realm, tagR, tagG, tagB, isChan, isHero, randomMode, kills = 0) {
  const robeColor = randomMode ? hashColor(aid, 1) : quantColor(tagR, tagG, tagB);
  const cloakColor = randomMode ? hashColor(aid, 2) : quantColor(tagR * 0.85 + 0.15, tagG * 0.7, tagB * 0.9 + 0.1);
  const headColor = hashColor(aid, 3);

  // Blood aura for serial killers (kills >= 3)
  if (kills >= 3) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, sz * 0.64, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(239, 68, 68, 0.25)";
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Realm aura for realm >= 2
  if (realm >= 2) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, sz * 0.56, 0, Math.PI * 2);
    ctx.fillStyle = realm >= 3 ? "rgba(245, 158, 11, 0.28)" : "rgba(56, 189, 248, 0.22)";
    ctx.fill();
    ctx.restore();
  }

  // Channeling (闭关) jade ring
  if (isChan) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, sz * 0.58, 0, Math.PI * 2);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = Math.max(1.5, sz * 0.07);
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.restore();
  }

  // Hero highlight ring
  if (isHero) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, sz * 0.68, 0, Math.PI * 2);
    ctx.strokeStyle = "#fcd34d";
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.restore();
  }

  // Layer 1: Cloak (realm >= 1 or hero) — all 3 assets share exact 1:1 alignment!
  if (realm >= 1 || isHero) {
    const ck = getTintedSprite("cloak", cloakColor);
    if (ck) ctx.drawImage(ck, cx - sz * 0.5, cy - sz * 0.5, sz, sz);
  }
  // Layer 2: Body robe
  const bd = getTintedSprite("body", robeColor);
  if (bd) ctx.drawImage(bd, cx - sz * 0.5, cy - sz * 0.5, sz, sz);
  // Layer 3: Head (subtle tint to keep face natural and crisp)
  const hd = getTintedSprite("head", randomMode ? headColor : "rgb(250,245,238)");
  if (hd) ctx.drawImage(hd, cx - sz * 0.5, cy - sz * 0.5, sz, sz);
}

// State
const worldCanvas = document.getElementById("world");
const wctx = worldCanvas.getContext("2d");
const portCanvas = document.getElementById("portrait");
const pctx = portCanvas.getContext("2d");

let frameIdx = 0;
let playing = true;
let speed = 6;
let followHero = true;
let userZoom = 3.6;
let panX = REPLAY.meta.w / 2;
let panY = REPLAY.meta.h / 2;
let isDragging = false;
let dragMoved = false;
let dragStartX = 0, dragStartY = 0;
let randomColorMode = false;
let autoSlow = true;
let slowUntil = 0;
let heroAid = REPLAY.meta.featured_aids.length ? REPLAY.meta.featured_aids[0] : null;
let lastTime = performance.now();
let accum = 0;

// Fill missing qi keyframes forward so every frame has valid heatmap
let lastQi = null;
for (const fr of REPLAY.frames) {
  if (fr.qi) lastQi = fr.qi;
  else fr.qi = lastQi;
}

const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, REPLAY.frames.length - 1);

function selectHero(aid, jumpToStart = false) {
  heroAid = aid;
  renderBioList();
  if (jumpToStart && aid != null) {
    const m = REPLAY.agents_meta[String(aid)];
    if (m) {
      const targetIdx = Math.max(0, m.first_seen - REPLAY.meta.start_tick);
      frameIdx = Math.min(REPLAY.frames.length - 1, targetIdx);
      scrubber.value = frameIdx;
    }
  }
  render();
}

function renderBioList() {
  const list = document.getElementById("bioList");
  list.innerHTML = "";
  if (heroAid == null) return;
  const evs = REPLAY.bios[String(heroAid)] || [];
  document.getElementById("bioCount").textContent = `${evs.length} 条记录`;
  for (const ev of evs) {
    const div = document.createElement("div");
    div.className = "bio-item";
    div.dataset.tick = ev.t;
    div.innerHTML = `<span class="bio-time">${ev.time}</span><span class="bio-type-${ev.type}">${ev.text}</span>`;
    div.onclick = () => {
      const idx = Math.max(0, Math.min(REPLAY.frames.length - 1, ev.t - REPLAY.meta.start_tick - 1));
      frameIdx = idx;
      scrubber.value = frameIdx;
      render();
    };
    list.appendChild(div);
  }
}

function updateHeroCard(agRow) {
  pctx.clearRect(0, 0, 96, 96);
  if (heroAid == null) return;
  const meta = REPLAY.agents_meta[String(heroAid)];
  document.getElementById("heroId").textContent = `修士 #${heroAid}`;
  if (agRow) {
    const [aid, y, x, realm, hp, mp, chan, age, glen, tr, tg, tb, kills = 0, mlen = 0, stones = 0] = agRow;
    const trait = (meta && meta.trait) ? ` · ${meta.trait}` : "";
    document.getElementById("heroRealm").textContent = REPLAY.meta.realm_names[realm] || `境界${realm}`;
    document.getElementById("heroSub").textContent =
      `${Math.floor(age / 4)}岁${trait} · 功${glen}步/秘${mlen}步 · 斩${kills} · 石${stones}` + (chan ? " · 闭关中" : "");
    document.getElementById("barHp").style.width = `${Math.min(100, hp * 100)}%`;
    document.getElementById("barMp").style.width = `${Math.min(100, mp * 100)}%`;
    drawCharacter(pctx, 48, 56, 60, aid, realm, tr, tg, tb, chan, false, randomColorMode, kills);
  } else if (meta) {
    document.getElementById("heroRealm").textContent = "已陨落 / 未出场";
    document.getElementById("heroSub").textContent = `最高 ${REPLAY.meta.realm_names[meta.max_realm]} · ${meta.trait || ""} · 斩${meta.kills} · 秘法${meta.mi_casts}次`;
    document.getElementById("barHp").style.width = "0%";
    document.getElementById("barMp").style.width = "0%";
    drawCharacter(pctx, 48, 56, 60, meta.aid, meta.max_realm, meta.tag[0], meta.tag[1], meta.tag[2], 0, false, randomColorMode, meta.kills || 0);
  }
  const curTick = REPLAY.frames[frameIdx].t;
  document.querySelectorAll(".bio-item").forEach(el => {
    el.classList.toggle("active", Math.abs(Number(el.dataset.tick) - curTick) <= 1);
  });
}

function render() {
  const f = REPLAY.frames[frameIdx];
  if (!f) return;
  const W = REPLAY.meta.w, H = REPLAY.meta.h;
  const cw = worldCanvas.width, ch = worldCanvas.height;

  document.getElementById("timeBadge").textContent = `${f.time}（第 ${f.t} 轮）`;
  document.getElementById("frameLabel").textContent = `${frameIdx + 1} / ${REPLAY.frames.length}`;
  document.getElementById("hudPop").textContent = f.agents.length;

  let heroRow = null;
  let chanCnt = 0;
  for (const ag of f.agents) {
    if (ag[0] === heroAid) heroRow = ag;
    if (ag[6]) chanCnt++;
  }
  document.getElementById("hudChan").textContent = chanCnt;
  document.getElementById("hudMi").textContent = f.fx.filter(x => x.kind === "mi").length;
  updateHeroCard(heroRow);

  // Camera transform (default zoomed-in protagonist view, mouse-wheel zoom & pan)
  let zoom = userZoom;
  let camX = panX, camY = panY;
  if (followHero && heroRow) {
    camX = heroRow[2] + 0.5;
    camY = heroRow[1] + 0.5;
    panX = camX;
    panY = camY;
  }
  const cellPx = (cw / W) * zoom;
  const toScreenX = gx => (gx - camX) * cellPx + cw / 2;
  const toScreenY = gy => (gy - camY) * cellPx + ch / 2;

  wctx.fillStyle = "#090d14";
  wctx.fillRect(0, 0, cw, ch);

  // 1. Qi concentration heatmap (downsampled 32x32)
  const qh = REPLAY.meta.qi_h, qw = REPLAY.meta.qi_w;
  const bwGrid = W / qw, bhGrid = H / qh;
  const blockW = cellPx * bwGrid, blockH = cellPx * bhGrid;
  if (f.qi) {
    for (let iy = 0; iy < qh; iy++) {
      const sy = toScreenY(iy * bhGrid);
      if (sy + blockH < 0 || sy > ch) continue;
      for (let ix = 0; ix < qw; ix++) {
        const sx = toScreenX(ix * bwGrid);
        if (sx + blockW < 0 || sx > cw) continue;
        const q = f.qi[iy * qw + ix];
        const norm = Math.min(1.0, q / 450.0);
        if (norm > 0.02) {
          const g = Math.round(45 + norm * 175);
          const b = Math.round(70 + norm * 165);
          wctx.fillStyle = `rgba(18, ${g}, ${b}, ${0.12 + norm * 0.45})`;
          wctx.fillRect(sx, sy, blockW + 0.6, blockH + 0.6);
        }
      }
    }
  }

  // 1.5 Mountain walls (basins terrain)
  const walls = REPLAY.meta.walls || [];
  if (walls.length) {
    wctx.fillStyle = "#1e293b";
    for (let i = 0; i < walls.length; i++) {
      const sy = toScreenY(walls[i][0]), sx = toScreenX(walls[i][1]);
      if (sx + cellPx < 0 || sx > cw || sy + cellPx < 0 || sy > ch) continue;
      wctx.fillRect(sx, sy, cellPx + 0.5, cellPx + 0.5);
    }
  }

  // 2. World Center Spiritual Eye + Outer Basin Veins
  const [cy, cx] = REPLAY.meta.center;
  const scx = toScreenX(cx + 0.5), scy = toScreenY(cy + 0.5);
  wctx.save();
  wctx.beginPath();
  wctx.arc(scx, scy, cellPx * 14, 0, Math.PI * 2);
  wctx.strokeStyle = "rgba(245, 158, 11, 0.22)";
  wctx.lineWidth = 1.5;
  wctx.setLineDash([6, 6]);
  wctx.stroke();
  wctx.setLineDash([]);
  wctx.beginPath();
  wctx.arc(scx, scy, cellPx * 1.2, 0, Math.PI * 2);
  wctx.fillStyle = "rgba(245, 158, 11, 0.65)";
  wctx.fill();
  for (const pk of (REPLAY.meta.peaks || [])) {
    if (pk[0] === cy && pk[1] === cx) continue;
    const px = toScreenX(pk[1] + 0.5), py = toScreenY(pk[0] + 0.5);
    wctx.beginPath();
    wctx.arc(px, py, cellPx * 0.9, 0, Math.PI * 2);
    wctx.fillStyle = "rgba(56, 189, 248, 0.55)";
    wctx.fill();
  }
  wctx.restore();

  // 3. FX (Mifa AoE waves, Melee, Breakthroughs, Deaths)
  for (const fx of f.fx) {
    if (fx.kind === "mi") {
      const fxX = toScreenX(fx.nx + 0.5), fxY = toScreenY(fx.ny + 0.5);
      const rad = (fx.R + 0.6) * cellPx;
      wctx.save();
      wctx.beginPath();
      wctx.arc(fxX, fxY, rad, 0, Math.PI * 2);
      const isUlt = fx.L >= 6;
      wctx.fillStyle = isUlt ? "rgba(239, 68, 68, 0.26)" : "rgba(192, 132, 252, 0.22)";
      wctx.strokeStyle = isUlt ? "#f87171" : "#c084fc";
      wctx.lineWidth = isUlt ? 2.5 : 1.5;
      wctx.fill();
      wctx.stroke();
      wctx.restore();
    } else if (fx.kind === "breakthrough") {
      const fxX = toScreenX(fx.x + 0.5), fxY = toScreenY(fx.y + 0.5);
      wctx.save();
      wctx.beginPath();
      wctx.arc(fxX, fxY, cellPx * 2.2, 0, Math.PI * 2);
      wctx.strokeStyle = "#fcd34d";
      wctx.lineWidth = 3;
      wctx.stroke();
      wctx.restore();
    } else if (fx.kind === "death") {
      const fxX = toScreenX(fx.x + 0.5), fxY = toScreenY(fx.y + 0.5);
      wctx.fillStyle = "rgba(239, 68, 68, 0.6)";
      wctx.fillRect(fxX - 3, fxY - 3, 6, 6);
    }
  }

  // 4. Adaptive LOD: clean dots in global overview, full modular AI parts when zoomed in
  const charSize = Math.max(14, cellPx * 1.15);
  const useSprites = (zoom >= 1.8);
  for (const ag of f.agents) {
    const [aid, y, x, realm, hp, mp, chan, age, glen, tr, tg, tb, kills = 0] = ag;
    const sx = toScreenX(x + 0.5), sy = toScreenY(y + 0.5);
    if (sx < -charSize || sx > cw + charSize || sy < -charSize || sy > ch + charSize) continue;
    const isHero = (aid === heroAid);
    if (useSprites || isHero) {
      drawCharacter(wctx, sx, sy, isHero ? charSize * 1.2 : charSize, aid, realm, tr, tg, tb, chan, isHero, randomColorMode, kills);
      if (zoom >= 2.2 || isHero) {
        const bw = Math.max(16, charSize * 0.85);
        wctx.fillStyle = "rgba(0,0,0,0.65)";
        wctx.fillRect(sx - bw / 2, sy + charSize * 0.46, bw, 5);
        wctx.fillStyle = "#ef4444";
        wctx.fillRect(sx - bw / 2, sy + charSize * 0.46, bw * Math.min(1, hp), 2.5);
        wctx.fillStyle = "#38bdf8";
        wctx.fillRect(sx - bw / 2, sy + charSize * 0.46 + 2.5, bw * Math.min(1, mp), 2.5);
      }
    } else {
      const rDot = Math.max(2.5, cellPx * 0.42 + realm * 0.9);
      wctx.beginPath();
      wctx.arc(sx, sy, rDot, 0, Math.PI * 2);
      wctx.fillStyle = randomColorMode ? hashColor(aid, 1) : quantColor(tr, tg, tb);
      wctx.fill();
      if (chan) {
        wctx.strokeStyle = "#10b981";
        wctx.lineWidth = 1.2;
        wctx.stroke();
      }
    }
  }
}

// Mouse wheel zoom & drag-pan
worldCanvas.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  userZoom = Math.min(7.0, Math.max(0.9, userZoom * factor));
  render();
}, { passive: false });

worldCanvas.addEventListener("mousedown", e => {
  isDragging = true;
  dragMoved = false;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
});
window.addEventListener("mousemove", e => {
  if (!isDragging) return;
  const dx = e.clientX - dragStartX;
  const dy = e.clientY - dragStartY;
  if (Math.hypot(dx, dy) > 4) {
    dragMoved = true;
    followHero = false;
    document.getElementById("btnCam").textContent = "🔍 跟随主角";
    const cellPx = (worldCanvas.width / REPLAY.meta.w) * userZoom;
    panX -= dx / cellPx;
    panY -= dy / cellPx;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    render();
  }
});
window.addEventListener("mouseup", () => { isDragging = false; });

// Click on map to bind nearest agent
worldCanvas.addEventListener("click", e => {
  if (dragMoved) return;
  const rect = worldCanvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (worldCanvas.width / rect.width);
  const my = (e.clientY - rect.top) * (worldCanvas.height / rect.height);
  const f = REPLAY.frames[frameIdx];
  const W = REPLAY.meta.w;
  let heroRow = f.agents.find(a => a[0] === heroAid);
  let camX = (followHero && heroRow) ? heroRow[2] + 0.5 : panX;
  let camY = (followHero && heroRow) ? heroRow[1] + 0.5 : panY;
  const cellPx = (worldCanvas.width / W) * userZoom;
  let bestAid = null, bestD = 30;
  for (const ag of f.agents) {
    const sx = (ag[2] + 0.5 - camX) * cellPx + worldCanvas.width / 2;
    const sy = (ag[1] + 0.5 - camY) * cellPx + worldCanvas.height / 2;
    const d = Math.hypot(sx - mx, sy - my);
    if (d < bestD) { bestD = d; bestAid = ag[0]; }
  }
  if (bestAid != null) selectHero(bestAid, false);
});

document.getElementById("btnPlay").onclick = () => {
  playing = !playing;
  document.getElementById("btnPlay").textContent = playing ? "暂停" : "播放";
};
document.getElementById("selSpeed").onchange = e => { speed = Number(e.target.value); };
document.getElementById("btnCam").onclick = () => {
  followHero = !followHero;
  if (followHero) {
    userZoom = Math.max(userZoom, 3.2);
  } else {
    userZoom = 1.0;
    panX = REPLAY.meta.w / 2;
    panY = REPLAY.meta.h / 2;
  }
  document.getElementById("btnCam").textContent = followHero ? "🌍 切换全局俯瞰" : "🔍 跟随主角";
  render();
};
document.getElementById("btnColorMode").onclick = () => {
  randomColorMode = !randomColorMode;
  tintCache.clear();
  document.getElementById("btnColorMode").textContent = randomColorMode ? "🎨 配色：纯随机" : "🎨 配色：血缘师门";
  render();
};
document.getElementById("btnAutoSlow").onclick = () => {
  autoSlow = !autoSlow;
  document.getElementById("btnAutoSlow").textContent = autoSlow ? "⚡ 大事自动慢放：开" : "⚡ 大事自动慢放：关";
};
document.getElementById("btnRandomHero").onclick = () => {
  const pool = REPLAY.meta.featured_aids;
  if (!pool.length) return;
  const pick = pool[Math.floor(Math.random() * pool.length)];
  selectHero(pick, true);
};
scrubber.oninput = e => {
  frameIdx = Number(e.target.value);
  render();
};

function loop(now) {
  const dt = (now - lastTime) / 1000;
  lastTime = now;
  if (playing && spritesReady === 3) {
    // Auto-slowdown when bound protagonist has a major event
    let effSpeed = speed;
    if (autoSlow && heroAid != null) {
      const f = REPLAY.frames[frameIdx];
      if (f && f.fx && f.fx.some(x => x.aid === heroAid && (x.kind === "breakthrough" || x.kind === "death" || (x.kind === "mi" && x.L >= 5)))) {
        slowUntil = now + 1400;
      }
      if (now < slowUntil) effSpeed = Math.min(speed, 1.5);
    }
    accum += dt * effSpeed;
    if (accum >= 1) {
      const steps = Math.floor(accum);
      accum -= steps;
      frameIdx = (frameIdx + steps) % REPLAY.frames.length;
      scrubber.value = frameIdx;
      render();
    }
  }
  requestAnimationFrame(loop);
}

renderBioList();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="viewer/assets")
    ap.add_argument("--replay", default="viewer/replay_data.json")
    ap.add_argument("--out", default="viewer/xiuzhen_replay.html")
    args = ap.parse_args()

    assets_dir = Path(args.assets)
    sprites = {}
    for name in ("head", "body", "cloak"):
        p = assets_dir / f"{name}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing sprite asset: {p}")
        sprites[name] = load_part_b64(p, size=96)

    replay_text = Path(args.replay).read_text(encoding="utf-8")
    import json
    html = (HTML_TEMPLATE
            .replace("__SPRITES_JSON__", json.dumps(sprites))
            .replace("__REPLAY_JSON__", replay_text))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Built standalone viewer -> {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
