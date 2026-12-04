// ShadowMark UI: zero-build vanilla JS (no bundler, no CDN), canvas galaxy + SVG charts.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = (p, opt) => fetch(p, opt).then(r => { if (!r.ok) throw new Error(p + " " + r.status); return r.json(); });
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;
const fmt = (x, d = 2) => (x == null || !isFinite(x)) ? "—" : Number(x).toFixed(d);
const fmtINR = (x) => {
  if (x == null || !isFinite(x)) return "—";
  const s = x < 0 ? "−" : "", a = Math.abs(x);
  if (a >= 1e7) return `${s}₹${(a / 1e7).toFixed(2)} cr`;
  if (a >= 1e5) return `${s}₹${(a / 1e5).toFixed(1)} L`;
  return `${s}₹${Math.round(a).toLocaleString("en-IN")}`;
};
const esc = (s) => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const RATING_COL = ["#67e8f9", "#5eead4", "#86efac", "#d9f99d", "#fde047", "#fdba74", "#fb7185"];
const RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "BBB"];
const LIQ_COL = { recent: "#5ef2d6", stale: "#ffb547", never: "#ff5d7a" };
const SECTOR_TINT = ["#38bdf8", "#a78bfa", "#f472b6", "#34d399", "#94a3b8", "#facc15", "#60a5fa", "#fb923c"];

function hexToRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function rgba(h, a) { const [r, g, b] = hexToRgb(h); return `rgba(${r},${g},${b},${a})`; }
function mix(h1, h2, t) { const a = hexToRgb(h1), b = hexToRgb(h2); const c = a.map((v, i) => Math.round(lerp(v, b[i], t))); return "#" + c.map(v => v.toString(16).padStart(2, "0")).join(""); }
function uncertCol(sd) { if (sd <= 6) return mix("#5ef2d6", "#ffb547", clamp((sd - 3) / 3, 0, 1) * 0.3); if (sd <= 16) return mix("#5ef2d6", "#ffb547", 0.3 + 0.7 * (sd - 6) / 10); return mix("#ffb547", "#ff5d7a", clamp((sd - 16) / 14, 0, 1)); }

// deterministic PRNG for layout
function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

const S = {
  ov: null, bonds: [], links: [], byI: new Map(), nodes: [], view: "galaxy", colorMode: "rating",
  selected: null, hover: null, cam: { x: 0, y: 0, k: 1 }, camT: null, ripples: [], pulses: [], stars: [],
  voiHighlight: new Set(), issuerHL: null, proofLoaded: false, askLoaded: false, shockKind: "rates",
  playing: false, ws: null, events: null, localTimer: null, localK: 0, speed: 6, nPrints: 0, t0: performance.now(),
};

// ---------------------------------------------------------------- boot
async function boot() {
  const [ov, bonds, links] = await Promise.all([api("/api/overview"), api("/api/bonds"), api("/api/links")]);
  S.ov = ov; S.bonds = bonds; S.links = links;
  bonds.forEach(b => S.byI.set(b.i, b));
  renderKPIs();
  initGalaxy();
  initShock();
  initTape();
  initNav();
  initSearch();
  setTimeout(() => $("#boot").classList.add("gone"), 250);
}

function renderKPIs() {
  const ov = S.ov, acc = ov.accuracy;
  const sm = acc["ShadowMark"].all.mae_bps, lt = acc["Last traded"].all.mae_bps;
  const never = S.bonds.filter(b => b.liquidity === "never").length;
  const cov90 = ov.coverage_curve.find(c => Math.abs(c.level - 0.9) < 1e-9);
  const k = [
    ["Bonds valued", `${ov.config.n_live}<small>${never} never traded</small>`],
    ["Spread error", `${fmt(sm, 1)} bps<small>vs ${fmt(lt, 1)} last-traded</small>`, true],
    ["90% band hit-rate", `${fmt(cov90.empirical * 100, 1)}%<small>out-of-sample</small>`, true],
    ["Typical band", `±${fmt(ov.median_band_halfwidth_bps, 1)} bps`],
    ["Book uncertainty", `${fmtINR(ov.book_sd_inr)}<small>Σ 1σ</small>`],
    ["Valued", `${new Date(ov.config.valuation_date).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" })}`],
  ];
  $("#kpis").innerHTML = k.map(([a, b, acc]) => `<div class="kpi ${acc ? "accent" : ""}"><div class="k">${a}</div><div class="v">${b}</div></div>`).join("");
}

// ---------------------------------------------------------------- galaxy
const canvas = $("#galaxy");
const ctx = canvas.getContext("2d");
let W = 0, H = 0, DPR = 1;
const WORLD = { rx: 440, ry: 250 };

function resize() {
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  const r = canvas.getBoundingClientRect();
  W = r.width; H = r.height;
  canvas.width = W * DPR; canvas.height = H * DPR;
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  fitCamera(true);
  const R = rng(99);
  S.stars = Array.from({ length: Math.round(W * H / 2600) }, () => ({ x: R() * W, y: R() * H, r: R() * 1.1 + 0.2, p: R() * 6.28, s: 0.4 + R() * 1.6 }));
}

function fitCamera(instant) {
  const k = Math.min((W - 420) / (WORLD.rx * 2 + 200), (H - 110) / (WORLD.ry * 2 + 240));
  const t = { x: 360 + (W - 360) / 2, y: (H - 90) / 2 + 22 * k, k };
  if (instant || !S.cam.k) S.cam = { ...t }; else S.camT = t;
}

function sectorAnchor(s) {
  const a = -Math.PI / 2 + (s / 8) * Math.PI * 2;
  return { x: Math.cos(a) * WORLD.rx, y: Math.sin(a) * WORLD.ry, a };
}

function nodeColor(n) {
  const b = n.b;
  if (S.colorMode === "uncert") return uncertCol(n.sd);
  if (S.colorMode === "liq") return LIQ_COL[b.liquidity];
  return RATING_COL[b.grade];
}

function initGalaxy() {
  const maxPv = Math.max(...S.bonds.map(b => b.pv01 || 0));
  const R = rng(7);
  const issuerAngle = new Map();
  S.nodes = S.bonds.map(b => {
    const an = sectorAnchor(b.sector_idx);
    if (!issuerAngle.has(b.issuer_idx)) issuerAngle.set(b.issuer_idx, R() * Math.PI * 2);
    const ia = issuerAngle.get(b.issuer_idx);
    const rr = 30 + R() * 70;
    const recency = b.days_since_trade == null ? 0.18 : 0.25 + 0.75 * Math.exp(-b.days_since_trade / 35);
    return {
      b, i: b.i, x: an.x + Math.cos(ia) * rr + (R() - .5) * 10, y: an.y + Math.sin(ia) * rr + (R() - .5) * 10, vx: 0, vy: 0,
      core: 2.8 + 3.0 * Math.sqrt((b.pv01 || 0) / maxPv), sd: b.sd_bps, sdT: b.sd_bps, spread: b.spread_bps, price: b.price,
      recency, flash: null, phase: R() * 6.28, shock: null,
    };
  });
  S.nodeByI = new Map(S.nodes.map(n => [n.i, n]));
  S.edges = S.links.map(l => ({ a: S.nodeByI.get(l.s), b: S.nodeByI.get(l.t), kind: l.kind })).filter(e => e.a && e.b);
  for (let t = 0; t < 420; t++) simStep(1 - t / 420);
  window.addEventListener("resize", resize);
  resize();
  bindCanvas();
  renderLegend();
  $$("#colorMode button").forEach(btn => btn.onclick = () => {
    $$("#colorMode button").forEach(x => x.classList.toggle("on", x === btn));
    S.colorMode = btn.dataset.mode; renderLegend();
  });
  requestAnimationFrame(frame);
}

function simStep(alpha) {
  const N = S.nodes;
  for (const e of S.edges) {
    const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y, d = Math.hypot(dx, dy) || 1;
    const rest = e.kind === "issuer" ? 22 : 60, k = e.kind === "issuer" ? 0.08 : 0.01;
    const f = (d - rest) * k * alpha, fx = dx / d * f, fy = dy / d * f;
    e.a.vx += fx; e.a.vy += fy; e.b.vx -= fx; e.b.vy -= fy;
  }
  for (const n of N) {
    const an = sectorAnchor(n.b.sector_idx);
    n.vx += (an.x - n.x) * 0.006 * alpha; n.vy += (an.y - n.y) * 0.006 * alpha;
  }
  for (let i = 0; i < N.length; i++) {
    const a = N[i];
    for (let j = i + 1; j < N.length; j++) {
      const b = N[j], dx = b.x - a.x, dy = b.y - a.y;
      if (Math.abs(dx) > 50 || Math.abs(dy) > 50) continue;
      const d = Math.hypot(dx, dy) || 0.01, min = a.core + b.core + 13;
      if (d < min) { const f = (min - d) / d * 0.25; a.vx -= dx * f; a.vy -= dy * f; b.vx += dx * f; b.vy += dy * f; }
    }
  }
  for (const n of N) { n.vx *= 0.6; n.vy *= 0.6; n.x += n.vx; n.y += n.vy; }
}

const toScreen = (x, y) => [x * S.cam.k + S.cam.x, y * S.cam.k + S.cam.y];
const toWorld = (x, y) => [(x - S.cam.x) / S.cam.k, (y - S.cam.y) / S.cam.k];
const haloR = (sd) => 5 + clamp(sd, 0, 45) * 0.95;

function frame(now) {
  const t = now / 1000;
  if (S.camT) {
    S.cam.x = lerp(S.cam.x, S.camT.x, 0.12); S.cam.y = lerp(S.cam.y, S.camT.y, 0.12); S.cam.k = lerp(S.cam.k, S.camT.k, 0.12);
    if (Math.abs(S.cam.k - S.camT.k) < 1e-3 && Math.abs(S.cam.x - S.camT.x) < .5) S.camT = null;
  }
  if (S.view === "galaxy") draw(t);
  requestAnimationFrame(frame);
}

function draw(t) {
  ctx.clearRect(0, 0, W, H);
  // backdrop
  const g = ctx.createRadialGradient(W * 0.55, H * 0.45, 0, W * 0.55, H * 0.45, Math.max(W, H) * 0.75);
  g.addColorStop(0, "#0a1326"); g.addColorStop(1, "#04060c");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  for (const s of S.stars) {
    const a = 0.25 + 0.35 * Math.sin(t * s.s + s.p);
    ctx.fillStyle = `rgba(200,220,255,${a * 0.6})`;
    ctx.fillRect(s.x, s.y, s.r, s.r);
  }
  const k = S.cam.k;
  // sector nebulae + labels
  ctx.globalCompositeOperation = "lighter";
  for (let s = 0; s < 8; s++) {
    const an = sectorAnchor(s); const [x, y] = toScreen(an.x, an.y);
    const rad = 120 * k;
    const ng = ctx.createRadialGradient(x, y, 0, x, y, rad);
    ng.addColorStop(0, rgba(SECTOR_TINT[s], 0.10)); ng.addColorStop(1, rgba(SECTOR_TINT[s], 0));
    ctx.fillStyle = ng; ctx.beginPath(); ctx.arc(x, y, rad, 0, 7); ctx.fill();
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.font = `650 ${clamp(10.5 * k, 10, 13)}px Inter, system-ui, sans-serif`;
  ctx.textAlign = "center";
  for (let s = 0; s < 8; s++) {
    const an = sectorAnchor(s);
    let [x, y] = toScreen(an.x, an.y - 108);
    x = clamp(x, 70, W - 70); y = clamp(y, 14, H - 104);
    ctx.fillStyle = rgba(SECTOR_TINT[s], 0.8);
    ctx.fillText(S.ov.sectors[s].toUpperCase(), x, y);
  }
  // orbit + core
  const [cx, cy] = toScreen(0, 0);
  ctx.strokeStyle = "rgba(140,170,220,.06)"; ctx.setLineDash([2, 6]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.ellipse(cx, cy, WORLD.rx * k, WORLD.ry * k, 0, 0, 7); ctx.stroke();
  ctx.beginPath(); ctx.ellipse(cx, cy, WORLD.rx * k * 0.45, WORLD.ry * k * 0.45, 0, 0, 7); ctx.stroke(); ctx.setLineDash([]);
  const cg = ctx.createRadialGradient(cx, cy, 0, cx, cy, 90 * k);
  cg.addColorStop(0, "rgba(94,242,214,.10)"); cg.addColorStop(1, "rgba(94,242,214,0)");
  ctx.fillStyle = cg; ctx.beginPath(); ctx.arc(cx, cy, 90 * k, 0, 7); ctx.fill();
  ctx.fillStyle = "rgba(230,237,247,.85)"; ctx.font = `700 ${clamp(26 * k, 16, 40)}px Inter, system-ui`;
  ctx.fillText(fmtINR(S.ov.book_value_inr), cx, cy + 4);
  ctx.fillStyle = "rgba(154,168,192,.7)"; ctx.font = `500 ${clamp(10 * k, 9, 13)}px Inter, system-ui`;
  ctx.fillText(`${S.ov.config.n_live} bonds · ${S.ov.config.n_issuers} issuers · marked to model`, cx, cy + 4 + clamp(22 * k, 14, 30));
  // edges
  const selIssuer = S.selected != null ? S.byI.get(S.selected).issuer_idx : S.issuerHL;
  ctx.lineWidth = 1;
  for (const e of S.edges) {
    const [x1, y1] = toScreen(e.a.x, e.a.y), [x2, y2] = toScreen(e.b.x, e.b.y);
    const hl = selIssuer != null && e.kind === "issuer" && e.a.b.issuer_idx === selIssuer;
    ctx.strokeStyle = hl ? "rgba(94,242,214,.65)" : e.kind === "issuer" ? "rgba(160,190,240,.13)" : "rgba(160,190,240,.045)";
    ctx.lineWidth = hl ? 1.6 : 1;
    if (e.kind === "peer") ctx.setLineDash([2, 4]); else ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
  ctx.setLineDash([]);
  // halos
  ctx.globalCompositeOperation = "lighter";
  for (const n of S.nodes) {
    n.sd = lerp(n.sd, n.sdT, 0.06);
    const [x, y] = toScreen(n.x, n.y);
    const col = nodeColor(n);
    const breathe = 1 + 0.04 * Math.sin(t * 1.3 + n.phase);
    const hr = haloR(n.sd) * k * breathe;
    const hg = ctx.createRadialGradient(x, y, Math.min(n.core * k * 0.5, hr * 0.5), x, y, Math.max(hr, 1));
    hg.addColorStop(0, rgba(col, 0.30 * (0.35 + n.recency)));
    hg.addColorStop(0.55, rgba(col, 0.07 * (0.35 + n.recency)));
    hg.addColorStop(1, rgba(col, 0));
    ctx.fillStyle = hg; ctx.beginPath(); ctx.arc(x, y, hr, 0, 7); ctx.fill();
    if (n.flash) {
      const age = t - n.flash.t0;
      if (age > 1.8) n.flash = null;
      else if (age >= 0) {
        const fr = (n.core + 6 + age * 20) * k;
        const fg = ctx.createRadialGradient(x, y, 0, x, y, fr);
        fg.addColorStop(0, rgba(n.flash.col, 0.55 * (1 - age / 1.8))); fg.addColorStop(1, rgba(n.flash.col, 0));
        ctx.fillStyle = fg; ctx.beginPath(); ctx.arc(x, y, fr, 0, 7); ctx.fill();
      }
    }
  }
  ctx.globalCompositeOperation = "source-over";
  // cores
  for (const n of S.nodes) {
    const [x, y] = toScreen(n.x, n.y);
    const col = nodeColor(n);
    const r = Math.max(1.6, n.core * Math.sqrt(k));
    if (n.b.liquidity === "never" && S.colorMode !== "liq") {
      ctx.strokeStyle = rgba(col, 0.85); ctx.lineWidth = 1.2; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.arc(x, y, r + 0.5, 0, 7); ctx.stroke(); ctx.setLineDash([]);
    } else {
      ctx.fillStyle = rgba(col, 0.45 + 0.55 * n.recency);
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
      if (n.recency > 0.7) { ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.beginPath(); ctx.arc(x, y, r * 0.4, 0, 7); ctx.fill(); }
    }
    if (S.voiHighlight.has(n.i)) {
      const pr = r + 7 + 3 * Math.sin(t * 4);
      ctx.strokeStyle = "rgba(167,139,250,.9)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(x, y, pr, 0, 7); ctx.stroke();
    }
    if (n.shock && Math.abs(n.shock) > 0.005) {
      ctx.strokeStyle = n.shock < 0 ? "rgba(255,93,122,.8)" : "rgba(74,222,128,.8)"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(x, y, r + 3 + clamp(Math.abs(n.shock) * 6, 0, 10), 0, 7); ctx.stroke();
    }
  }
  // selection ring
  const focus = S.selected ?? S.hover;
  if (focus != null) {
    const n = S.nodeByI.get(focus);
    const [x, y] = toScreen(n.x, n.y);
    ctx.save(); ctx.translate(x, y); ctx.rotate(t * 0.8);
    ctx.strokeStyle = S.selected === focus ? "rgba(94,242,214,.95)" : "rgba(255,255,255,.6)";
    ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.arc(0, 0, haloR(n.sd) * k * 0.55 + 6, 0, 7); ctx.stroke(); ctx.restore(); ctx.setLineDash([]);
    ctx.font = "600 11px Inter, system-ui"; ctx.textAlign = "left"; ctx.fillStyle = "rgba(230,237,247,.95)";
    ctx.fillText(n.b.id, x + 12, y - 10);
  }
  // pulses along issuer links
  S.pulses = S.pulses.filter(p => t - p.t0 < p.dur);
  for (const p of S.pulses) {
    const u = (t - p.t0) / p.dur, e = 1 - Math.pow(1 - u, 3);
    const [x1, y1] = toScreen(p.a.x, p.a.y), [x2, y2] = toScreen(p.b.x, p.b.y);
    const x = lerp(x1, x2, e), y = lerp(y1, y2, e);
    const pg = ctx.createRadialGradient(x, y, 0, x, y, 9);
    pg.addColorStop(0, rgba(p.col, 0.95 * (1 - u * 0.5))); pg.addColorStop(1, rgba(p.col, 0));
    ctx.fillStyle = pg; ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fill();
    ctx.strokeStyle = rgba(p.col, 0.35 * (1 - u)); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x, y); ctx.stroke();
  }
  // ripples
  S.ripples = S.ripples.filter(r => t - r.t0 < r.dur);
  for (const r of S.ripples) {
    const u = (t - r.t0) / r.dur;
    const [x, y] = toScreen(r.n.x, r.n.y);
    for (let w = 0; w < 2; w++) {
      const uu = clamp(u - w * 0.18, 0, 1); if (uu <= 0) continue;
      ctx.strokeStyle = rgba(r.col, 0.8 * (1 - uu)); ctx.lineWidth = 2 * (1 - uu) + 0.5;
      ctx.beginPath(); ctx.arc(x, y, 4 + uu * r.max * k, 0, 7); ctx.stroke();
    }
  }
}

function pick(mx, my) {
  let best = null, bd = 14;
  for (const n of S.nodes) {
    const [x, y] = toScreen(n.x, n.y); const d = Math.hypot(x - mx, y - my);
    if (d < bd) { bd = d; best = n; }
  }
  return best;
}

function bindCanvas() {
  let drag = null, moved = false;
  canvas.addEventListener("mousedown", e => { drag = { x: e.clientX, y: e.clientY, cx: S.cam.x, cy: S.cam.y }; moved = false; S.camT = null; });
  window.addEventListener("mouseup", e => {
    canvas.classList.remove("dragging");
    if (drag && !moved && e.target === canvas) {
      const r = canvas.getBoundingClientRect(); const n = pick(e.clientX - r.left, e.clientY - r.top);
      if (n) selectBond(n.i); else closeDrawer();
    }
    drag = null;
  });
  canvas.addEventListener("mousemove", e => {
    const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { moved = true; canvas.classList.add("dragging"); }
      S.cam.x = drag.cx + dx; S.cam.y = drag.cy + dy; return;
    }
    const n = pick(mx, my);
    S.hover = n ? n.i : null;
    const tt = $("#tooltip");
    if (n) {
      const b = n.b;
      tt.innerHTML = `<div class="t1">${esc(b.id)}</div><div class="t2">${esc(b.issuer)} · ${b.rating} · ${esc(b.sector)}</div>
        <div class="row">Price<b>₹${fmt(n.price ?? b.price, 3)}</b></div>
        <div class="row">90% band<b>${fmt(b.price_lo, 2)} – ${fmt(b.price_hi, 2)}</b></div>
        <div class="row">Spread<b>${fmt(n.spread, 1)} ± ${fmt(b.half_bps, 1)} bps</b></div>
        <div class="row">Last trade<b>${b.days_since_trade == null ? "never" : b.days_since_trade + " days ago"}</b></div>
        <div class="row">Own-data weight<b>${fmt(b.own_weight * 100, 0)}%</b></div>
        ${n.shock ? `<div class="row">Shock Δ price<b style="color:${n.shock < 0 ? "var(--rose)" : "var(--good)"}">${fmt(n.shock, 3)}</b></div>` : ""}`;
      tt.style.left = Math.min(mx + 18, W - 240) + "px"; tt.style.top = Math.min(my + 14, H - 190) + "px";
      tt.classList.add("on"); canvas.style.cursor = "pointer";
    } else { tt.classList.remove("on"); canvas.style.cursor = ""; }
  });
  canvas.addEventListener("mouseleave", () => { S.hover = null; $("#tooltip").classList.remove("on"); });
  canvas.addEventListener("wheel", e => {
    e.preventDefault(); S.camT = null;
    const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const [wx, wy] = toWorld(mx, my);
    S.cam.k = clamp(S.cam.k * Math.exp(-e.deltaY * 0.0015), 0.35, 6);
    S.cam.x = mx - wx * S.cam.k; S.cam.y = my - wy * S.cam.k;
  }, { passive: false });
  canvas.addEventListener("dblclick", () => fitCamera(false));
}

function flyTo(i, zoom = 2.2) {
  const n = S.nodeByI.get(i); if (!n) return;
  const offset = $("#drawer").classList.contains("on") ? 235 : 0;
  S.camT = { k: zoom, x: (W - offset) / 2 - n.x * zoom, y: (H - 90) / 2 - n.y * zoom };
}

function renderLegend() {
  const el = $("#legend");
  if (S.colorMode === "rating") el.innerHTML = RATINGS.map((r, i) => `<span><i class="sw" style="background:${RATING_COL[i]};color:${RATING_COL[i]}"></i>${r}</span>`).join("") + `<span style="width:100%;color:var(--ink3)">dashed ring = never traded</span>`;
  else if (S.colorMode === "uncert") el.innerHTML = `<span>3 bps</span><span class="bar" style="background:linear-gradient(90deg,#5ef2d6,#ffb547,#ff5d7a)"></span><span>30+ bps</span>`;
  else el.innerHTML = Object.entries({ recent: "traded < 60 days", stale: "stale", never: "never traded" }).map(([k, v]) => `<span><i class="sw" style="background:${LIQ_COL[k]};color:${LIQ_COL[k]}"></i>${v}</span>`).join("");
}

// ---------------------------------------------------------------- drawer
async function selectBond(i, fly = false) {
  S.selected = i;
  if (fly) flyTo(i);
  const d = await api(`/api/bond/${i}`);
  renderDrawer(d);
  $("#drawer").classList.add("on");
}
function closeDrawer() { S.selected = null; $("#drawer").classList.remove("on"); }

function renderDrawer(d) {
  const b = d.bond, n = S.nodeByI.get(b.i);
  const col = RATING_COL[b.grade];
  const evCol = (e, k) => e.kind === "own" ? (k === 0 ? "#5ef2d6" : "#2bd4b8") : e.kind === "sibling" ? ["#a78bfa", "#8b5cf6", "#c4b5fd", "#7c3aed"][k % 4] : e.kind === "curve" ? "#ffb547" : "#475569";
  let sibK = 0, ownK = 0;
  const evs = d.evidence.map(e => ({ ...e, col: evCol(e, e.kind === "sibling" ? sibK++ : e.kind === "own" ? ownK++ : 0) }));
  const residual = b.spread_bps - d.structural_bps;
  const liqTxt = { recent: "Traded in last 60 days", stale: "Stale", never: "Never traded" }[b.liquidity];
  $("#drawerBody").innerHTML = `
    <div class="d-tags">
      <span class="tag r" style="color:${col}">${b.rating}</span><span class="tag">${esc(b.sector)}</span>
      <span class="tag">${b.seniority}</span><span class="tag" style="color:${LIQ_COL[b.liquidity]}">${liqTxt}</span>
    </div>
    <div class="d-title">${esc(b.id)}</div>
    <div class="d-sub">${esc(b.issuer)} · ${fmt(b.coupon, 2)}% coupon · ${b.freq === 1 ? "annual" : "semi-annual"} · matures ${b.maturity}</div>
    <div class="d-price"><span class="p">₹${fmt(n.price ?? b.price, 3)}</span><span class="pm">clean / 100</span></div>
    <div class="d-band">90% band <b>₹${fmt(b.price_lo, 3)} – ₹${fmt(b.price_hi, 3)}</b> · the next print lands here 9 times out of 10</div>
    <div class="d-stats">
      <div class="d-stat"><div class="k">Spread</div><div class="v">${fmt(b.spread_bps, 1)}</div></div>
      <div class="d-stat"><div class="k">± band</div><div class="v">${fmt(b.half_bps, 1)}</div></div>
      <div class="d-stat"><div class="k">YTM</div><div class="v">${fmt(b.ytm, 3)}%</div></div>
      <div class="d-stat"><div class="k">Mod dur</div><div class="v">${fmt(b.duration, 2)}</div></div>
    </div>
    <div class="d-sec"><h3>Spread history & forward uncertainty cone <label><input type="checkbox" id="oracle"> oracle (simulator only)</label></h3>
      <div class="chart" id="coneChart"></div></div>
    <div class="d-sec"><h3>Evidence trail · where this price comes from</h3>
      <div class="ev-stack">${evs.map(e => `<div style="flex:${Math.max(e.weight, 0.002)};background:${e.col}" title="${esc(e.label)}"></div>`).join("")}</div>
      ${evs.map(e => `<div class="ev-row ${e.kind === "sibling" ? "link" : ""}" ${e.kind === "sibling" ? `data-go="${e.bond}"` : ""}>
        <span class="dot" style="background:${e.col}"></span>
        <span class="lab">${esc(e.label)}<small>${evDesc(e)}</small></span><span class="w">${fmt(e.weight * 100, 1)}%</span></div>`).join("")}
    </div>
    <div class="d-sec"><h3>Anatomy of the yield</h3>
      <div class="anatomy">
        <div><span>G-sec curve</span><b>${fmt(d.curve_bps / 100, 3)}%</b></div><div class="op">+</div>
        <div><span>Peer curve</span><b>${fmt(d.structural_bps, 1)}</b></div><div class="op">+</div>
        <div><span>Issuer / bond</span><b style="color:${residual >= 0 ? "var(--amber)" : "var(--cyan)"}">${residual >= 0 ? "+" : ""}${fmt(residual, 1)}</b></div><div class="op">=</div>
        <div><span>YTM</span><b>${fmt(b.ytm, 3)}%</b></div>
      </div></div>
    ${d.voi ? `<div class="d-sec"><h3>Ask the market</h3><div class="voi-box">One new print here would remove <b>${fmtINR(d.voi.gain_inr)}</b> of mark uncertainty across ${d.voi.bonds_affected} bond${d.voi.bonds_affected > 1 ? "s" : ""}: σ ${fmt(d.voi.sd_before_bps, 1)} → ${fmt(d.voi.sd_after_bps, 1)} bps.</div></div>` : ""}
    ${d.siblings.length ? `<div class="d-sec"><h3>Same issuer · ${d.siblings.length}</h3>${d.siblings.map(s => `<div class="sib" data-go="${s.i}"><span>${esc(s.id)} <span style="color:var(--ink3)">· ${fmt(s.tenor, 1)}y</span></span><span>${fmt(s.spread_bps, 1)} ± ${fmt(s.half_bps, 1)}</span></div>`).join("")}</div>` : ""}
    <div class="d-sec"><h3>Prints (${d.trades.length})</h3>
      ${d.trades.length ? `<table class="trades-tbl"><tr><th>Date</th><th>Clean</th><th>Spread</th><th>₹ cr</th><th>Weight</th></tr>
      ${d.trades.slice(-14).reverse().map(t => `<tr class="${t.weight === 0 ? "rej" : ""}"><td>${t.date}</td><td>${fmt(t.clean, 3)}</td><td>${fmt(t.spread_bps, 1)}</td><td>${fmt(t.size_cr, 1)}</td><td>${t.weight === 0 ? "rejected" : fmt(t.weight, 2)}</td></tr>`).join("")}</table>` : `<div style="color:var(--ink3)">No prints, ever. Priced entirely from siblings and the peer curve.</div>`}
    </div>`;
  drawCone(d, false);
  $("#oracle").onchange = e => drawCone(d, e.target.checked);
  $$("[data-go]", $("#drawerBody")).forEach(el => el.onclick = () => selectBond(+el.dataset.go, true));
}

function evDesc(e) {
  if (e.kind === "own") return e.date ? `${e.date} · ${e.age} days old · ${fmt(e.spread_bps, 1)} bps` : "older prints on this bond";
  if (e.kind === "sibling") return e.age != null ? `same issuer · last traded ${e.age} days ago` : "same issuer";
  if (e.kind === "curve") return "structural curve: rating, sector, seniority, tenor";
  return "long tail";
}

function drawCone(d, oracle) {
  const w = 426, h = 210, padL = 38, padR = 8, padT = 10, padB = 24;
  const cut = d.dates.cutoff_day, xmax = cut + 60;
  const ys = [...d.trades.map(t => t.spread_bps), ...d.cone.flatMap(c => [c.lo_bps, c.hi_bps]), d.bond.spread_bps];
  if (oracle) ys.push(...d.truth.map(t => t.spread_bps));
  let y0 = Math.min(...ys), y1 = Math.max(...ys); const pad = Math.max(6, (y1 - y0) * 0.12); y0 -= pad; y1 += pad;
  const X = v => padL + (v / xmax) * (w - padL - padR), Y = v => padT + (1 - (v - y0) / (y1 - y0)) * (h - padT - padB);
  const ticks = []; const step = niceStep((y1 - y0) / 4);
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) ticks.push(v);
  const conePts = d.cone.map(c => `${X(cut + c.h)},${Y(c.hi_bps)}`).join(" ") + " " + d.cone.slice().reverse().map(c => `${X(cut + c.h)},${Y(c.lo_bps)}`).join(" ");
  const truthPath = oracle ? "M" + d.truth.map(t => `${X(t.day)},${Y(t.spread_bps)}`).join("L") : "";
  const dots = d.trades.map(t => t.weight === 0
    ? `<g transform="translate(${X(t.day)},${Y(t.spread_bps)})" stroke="#ff5d7a" stroke-width="1.6"><line x1="-3.5" y1="-3.5" x2="3.5" y2="3.5"/><line x1="-3.5" y1="3.5" x2="3.5" y2="-3.5"/></g>`
    : `<circle cx="${X(t.day)}" cy="${Y(t.spread_bps)}" r="${2.2 + Math.min(t.size_cr, 30) / 10}" fill="${t.weight < 1 ? "#ffb547" : "#5ef2d6"}" fill-opacity="${0.35 + 0.65 * Math.exp(-(cut - t.day) / 90)}"/>`).join("");
  $("#coneChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">
    <defs><linearGradient id="cg" x1="0" x2="1"><stop offset="0" stop-color="#5ef2d6" stop-opacity=".35"/><stop offset="1" stop-color="#5ef2d6" stop-opacity=".06"/></linearGradient></defs>
    ${ticks.map(v => `<line x1="${padL}" x2="${w - padR}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(140,170,220,.09)"/><text x="${padL - 6}" y="${Y(v) + 3}" fill="#5f6d86" font-size="9.5" text-anchor="end">${Math.round(v)}</text>`).join("")}
    <line x1="${X(cut)}" x2="${X(cut)}" y1="${padT}" y2="${h - padB}" stroke="rgba(94,242,214,.35)" stroke-dasharray="3 3"/>
    <text x="${X(cut) - 4}" y="${padT + 9}" fill="#5ef2d6" font-size="9.5" text-anchor="end">today</text>
    <text x="${X(0)}" y="${h - 8}" fill="#5f6d86" font-size="9.5">${d.dates.first}</text>
    <text x="${X(xmax)}" y="${h - 8}" fill="#5f6d86" font-size="9.5" text-anchor="end">+60 days, no trade</text>
    <polygon points="${conePts}" fill="url(#cg)" stroke="rgba(94,242,214,.4)" stroke-width="1"/>
    ${oracle ? `<path d="${truthPath}" fill="none" stroke="#a78bfa" stroke-width="1.4" stroke-dasharray="4 3" opacity=".9"/>` : ""}
    ${dots}
    <circle cx="${X(cut)}" cy="${Y(d.bond.spread_bps)}" r="5" fill="#04060c" stroke="#5ef2d6" stroke-width="2"/>
    <text x="${X(cut) - 8}" y="${Y(d.bond.spread_bps) - 9}" fill="#e6edf7" font-size="10" text-anchor="end">${fmt(d.bond.spread_bps, 1)} bps</text>
    ${oracle ? `<text x="${w - padR}" y="${padT + 10}" fill="#a78bfa" font-size="9.5" text-anchor="end">true value now: ${fmt(d.truth_now_bps, 1)} bps</text>` : ""}
  </svg>
  <div class="legend-line"><span><i style="background:#5ef2d6"></i>print (size ∝ ₹)</span><span><i style="background:#ffb547"></i>down-weighted</span><span><i style="background:#ff5d7a"></i>rejected outlier</span><span><i style="background:rgba(94,242,214,.4);height:8px"></i>90% band if nobody trades</span></div>`;
}
function niceStep(x) { const p = Math.pow(10, Math.floor(Math.log10(x))); const m = x / p; return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p; }

// ---------------------------------------------------------------- live tape
function initTape() {
  $("#playBtn").onclick = () => setPlaying(!S.playing);
  $$("#speed button").forEach(b => b.onclick = () => {
    $$("#speed button").forEach(x => x.classList.toggle("on", x === b));
    S.speed = +b.dataset.s; send({ speed: S.speed });
    if (S.localTimer) { clearInterval(S.localTimer); S.localTimer = null; if (S.playing) startLocal(); }
  });
  $("#restartBtn").onclick = () => {
    resetMarks(); S.nPrints = 0; $("#tapeStream").innerHTML = ""; S.localK = 0;
    send({ restart: true }); setPlaying(true);
  };
  connectWS();
}

function connectWS() {
  try {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/replay`);
    ws.onopen = () => ws.send(JSON.stringify({ speed: S.speed, paused: !S.playing }));
    ws.onmessage = m => { const e = JSON.parse(m.data); if (e.type === "trade") onTrade(e); else if (e.type === "done") setPlaying(false, true); };
    ws.onerror = () => { S.ws = null; };
    ws.onclose = () => { S.ws = null; };
    S.ws = ws;
  } catch { S.ws = null; }
}
function send(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }

async function startLocal() {  // fallback when WebSockets are unavailable
  if (!S.events) S.events = await api("/api/replay");
  S.localTimer = setInterval(() => {
    if (S.localK >= S.events.length) { clearInterval(S.localTimer); S.localTimer = null; setPlaying(false, true); return; }
    onTrade(S.events[S.localK++]);
  }, 1000 / S.speed);
}

function setPlaying(p, done = false) {
  S.playing = p;
  $("#playIcon").textContent = p ? "❚❚" : (done ? "↺" : "▶");
  if (S.ws && S.ws.readyState === 1) send({ paused: !p });
  else if (p && !S.localTimer) startLocal();
  else if (!p && S.localTimer) { clearInterval(S.localTimer); S.localTimer = null; }
  if (done) { S.localK = 0; }
}

function onTrade(e) {
  if (S.view !== "galaxy") { /* keep state in sync silently */ }
  const now = performance.now() / 1000;
  const n = S.nodeByI.get(e.bond);
  const col = e.suspect ? "#ffb547" : e.covered ? "#5ef2d6" : "#ff5d7a";
  if (n) {
    S.ripples.push({ n, t0: now, dur: 1.6, col, max: 46 });
    n.flash = { col, t0: now }; n.recency = 1;
    for (const u of e.updated) {
      const m = S.nodeByI.get(u.i); if (!m) continue;
      m.sdT = u.sd_bps; m.spread = u.spread_bps; m.price = u.price;
      if (u.i !== e.bond) { S.pulses.push({ a: n, b: m, t0: now + Math.random() * 0.15, dur: 0.9, col: "#a78bfa" }); m.flash = { col: "#a78bfa", t0: now + 0.8 }; }
    }
  }
  S.nPrints++;
  $("#tapeN").textContent = S.nPrints;
  $("#tapeAlpha").textContent = fmt(e.alpha_t, 3);
  $("#tapeDate").textContent = e.date;
  const cov = e.static_coverage;
  $("#gaugeVal").textContent = fmt(cov * 100, 1) + "%";
  const arc = $("#gaugeArc");
  arc.style.strokeDashoffset = 113.1 * (1 - cov);
  arc.style.stroke = cov >= 0.88 ? "#5ef2d6" : cov >= 0.82 ? "#ffb547" : "#ff5d7a";
  const stream = $("#tapeStream");
  const hint = $(".tape-hint", stream); if (hint) hint.remove();
  const el = document.createElement("div");
  el.className = "print " + (e.suspect ? "sus-b" : e.covered ? "" : "miss-b");
  const mark = e.suspect ? `<span class="sus">⚠ suspect</span>` : e.covered ? `<span class="ok">✓ in band</span>` : `<span class="miss">✗ outside</span>`;
  el.innerHTML = `<div class="p1"><span>${esc(e.bond_id)}</span>${mark}</div><div class="p2"><span>${fmt(e.spread_bps, 1)}</span><span style="color:var(--ink3);font-size:10.5px">pred ${fmt(e.pred_bps, 1)} [${fmt(e.lo_bps, 0)}, ${fmt(e.hi_bps, 0)}]</span></div>`;
  el.onclick = () => { showView("galaxy"); selectBond(e.bond, true); };
  stream.prepend(el);
  while (stream.children.length > 24) stream.lastChild.remove();
}

function resetMarks() {
  for (const n of S.nodes) { n.sdT = n.b.sd_bps; n.spread = n.b.spread_bps; n.price = n.b.price; n.shock = null; n.recency = n.b.days_since_trade == null ? 0.18 : 0.25 + 0.75 * Math.exp(-n.b.days_since_trade / 35); }
}

// ---------------------------------------------------------------- shock lab
function initShock() {
  const tog = () => { const on = !$("#shock").classList.contains("on"); $("#shock").classList.toggle("on", on); $("#shockToggle").classList.toggle("active", on); if (on) showView("galaxy"); };
  $("#shockToggle").onclick = tog; $("#shockClose").onclick = tog;
  $$("#shockTabs button").forEach(b => b.onclick = () => {
    $$("#shockTabs button").forEach(x => x.classList.toggle("on", x === b));
    $$(".shock-pane").forEach(p => p.classList.toggle("on", p.dataset.k === b.dataset.k)); S.shockKind = b.dataset.k;
  });
  $("#dgIssuer").innerHTML = S.ov.issuers.map(([i, name]) => `<option value="${i}">${esc(name)}</option>`).join("");
  $("#secTarget").innerHTML = S.ov.sectors.map((s, i) => `<option value="${i}">${esc(s)}</option>`).join("");
  const sign = v => (v > 0 ? "+" : "") + v;
  $("#ratesSize").oninput = e => $("#ratesVal").textContent = sign(e.target.value) + " bps";
  $("#dgSize").oninput = e => $("#dgVal").textContent = e.target.value;
  $("#secSize").oninput = e => $("#secVal").textContent = sign(e.target.value) + " bps";
  $("#dgIssuer").onchange = e => { S.issuerHL = +e.target.value; };
  $("#shockApply").onclick = applyShock;
  $("#shockReset").onclick = () => { resetMarks(); $("#shockResult").innerHTML = ""; S.issuerHL = null; };
}

async function applyShock() {
  const k = S.shockKind;
  const body = k === "rates" ? { kind: k, size: +$("#ratesSize").value }
    : k === "downgrade" ? { kind: k, target: +$("#dgIssuer").value, size: +$("#dgSize").value }
    : { kind: k, target: +$("#secTarget").value, size: +$("#secSize").value };
  resetMarks();
  const r = await api("/api/shock", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const now = performance.now() / 1000;
  r.changed.forEach((c, idx) => {
    const n = S.nodeByI.get(c.i); if (!n) return;
    n.sdT = c.sd_bps; n.spread = c.spread_bps; n.price = c.price; n.shock = c.d_price;
    const col = c.d_price < 0 ? "#ff5d7a" : "#4ade80";
    setTimeout(() => { n.flash = { col, t0: performance.now() / 1000 }; S.ripples.push({ n, t0: performance.now() / 1000, dur: 1.4, col, max: 30 }); }, Math.min(idx * 6, 900));
  });
  if (k === "downgrade" && r.changed.length) { S.issuerHL = body.target; flyTo(r.changed[0].i, 2.0); }
  const top = [...r.changed].sort((a, b) => Math.abs(b.d_price) - Math.abs(a.d_price)).slice(0, 8);
  const pnlCls = r.pnl_inr < 0 ? "neg" : "pos";
  $("#shockResult").innerHTML = `
    <div style="color:var(--ink3);font-size:11px;text-transform:uppercase;letter-spacing:.06em">Book P&L (₹${S.ov.notional_cr} cr face per bond)</div>
    <div class="big-pnl ${pnlCls}" id="pnlNum">₹0</div>
    <div class="sr-row">Bonds repriced<b>${r.n_changed}</b></div>
    <div class="sr-row">Book uncertainty<b>${fmtINR(r.book_sd_before)} → ${fmtINR(r.book_sd_after)}</b></div>
    <div class="impact">${top.map(c => `<div data-go="${c.i}"><span>${esc(S.byI.get(c.i).id)} <span style="color:var(--ink3)">${S.byI.get(c.i).rating}</span></span><span style="color:${c.d_price < 0 ? "var(--rose)" : "var(--good)"}">${c.d_price > 0 ? "+" : ""}${fmt(c.d_price, 3)}</span></div>`).join("")}</div>`;
  $$("[data-go]", $("#shockResult")).forEach(el => el.onclick = () => selectBond(+el.dataset.go, true));
  countUp($("#pnlNum"), r.pnl_inr);
}

function countUp(el, target) {
  const t0 = performance.now(), dur = 900;
  const step = () => { const u = clamp((performance.now() - t0) / dur, 0, 1), e = 1 - Math.pow(1 - u, 3); el.textContent = fmtINR(target * e); if (u < 1) requestAnimationFrame(step); };
  step();
}

// ---------------------------------------------------------------- nav, search
function initNav() {
  $$(".rail-btn[data-view]").forEach(b => b.onclick = () => showView(b.dataset.view));
  $("#drawerClose").onclick = closeDrawer;
  window.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); if (e.key === " " && e.target.tagName !== "INPUT") { e.preventDefault(); setPlaying(!S.playing); } });
}

function showView(v) {
  S.view = v;
  $$(".rail-btn[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === v));
  $$(".view").forEach(el => el.classList.toggle("active", el.id === "view-" + v));
  if (v !== "galaxy") { $("#shock").classList.remove("on"); $("#shockToggle").classList.remove("active"); }
  if (v === "ask" && !S.askLoaded) loadAsk();
  if (v === "proof" && !S.proofLoaded) loadProof();
}

function initSearch() {
  const inp = $("#search"), out = $("#searchResults");
  inp.oninput = () => {
    const q = inp.value.trim().toLowerCase();
    if (!q) { out.style.display = "none"; return; }
    const hits = S.bonds.filter(b => b.id.toLowerCase().includes(q) || b.issuer.toLowerCase().includes(q)).slice(0, 8);
    out.innerHTML = hits.map(b => `<div data-i="${b.i}">${esc(b.id)}<span>${esc(b.issuer)}</span></div>`).join("") || `<div><span>No match</span></div>`;
    out.style.display = "block";
    $$("[data-i]", out).forEach(el => el.onclick = () => { out.style.display = "none"; inp.value = ""; selectBond(+el.dataset.i, true); });
  };
}

// ---------------------------------------------------------------- ask the market
async function loadAsk() {
  S.askLoaded = true;
  const voi = await api("/api/voi");
  const maxSd = Math.max(...voi.map(v => v.sd_before_bps));
  $("#askList").innerHTML = voi.map((v, k) => `
    <div class="ask-card" data-i="${v.bond}" style="animation-delay:${k * 45}ms">
      <div class="ask-rank">#${k + 1}</div>
      <div class="a1">${esc(v.bond_id)}</div>
      <div class="a2">${esc(v.issuer)} · ${v.rating} · ${esc(v.sector)}</div>
      <div class="ask-gain">${fmtINR(v.gain_inr)}<small>uncertainty removed</small></div>
      <div class="sdbar"><div class="lbl"><span>σ on this bond</span><span>${fmt(v.sd_before_bps, 1)} → ${fmt(v.sd_after_bps, 1)} bps</span></div>
        <div class="track"><div class="before" style="width:${100 * v.sd_before_bps / maxSd}%"></div><div class="after" style="width:0" data-w="${100 * v.sd_after_bps / maxSd}"></div></div></div>
      <div class="ask-meta"><span>${v.bonds_affected} bond${v.bonds_affected > 1 ? "s" : ""} sharpened</span><span>${v.days_since_trade == null ? "never traded" : "last print " + v.days_since_trade + "d ago"}</span><span>${fmt(v.gain_pct, 2)}% of book σ</span></div>
    </div>`).join("");
  requestAnimationFrame(() => $$(".sdbar .after").forEach(el => el.style.width = el.dataset.w + "%"));
  $$(".ask-card").forEach(el => el.onclick = () => {
    const i = +el.dataset.i; const iss = S.byI.get(i).issuer_idx;
    S.voiHighlight = new Set(S.bonds.filter(b => b.issuer_idx === iss).map(b => b.i));
    setTimeout(() => { S.voiHighlight = new Set(); }, 9000);
    showView("galaxy"); selectBond(i, true);
  });
}

// ---------------------------------------------------------------- proof
async function loadProof() {
  S.proofLoaded = true;
  const p = await api("/api/proof");
  const cov90 = p.coverage_curve.find(c => Math.abs(c.level - 0.9) < 1e-9);
  const acc = p.accuracy, dg = p.diagnostics, tm = p.timings;
  const allOk = p.checks.every(c => c.ok);
  const card = (cls, title, sub, body, delay) => `<div class="card ${cls}" style="animation-delay:${delay}ms"><h2>${title}</h2><div class="sub">${sub}</div>${body}</div>`;
  $("#proofGrid").innerHTML = [
    card("c5", "Calibration: does 90% mean 90%?", `${p.n_oos} future prints, calibrated only on earlier windows. Whiskers are 95% Wilson intervals.`,
      `<div class="big-claim">${fmt(cov90.empirical * 100, 1)}% <small>of prints landed inside the 90% band</small></div><div id="calChart" class="chart"></div>
       <div class="legend-line"><span><i style="background:#5ef2d6"></i>ShadowMark (conformal)</span><span><i style="background:#ff5d7a"></i>same model, naive Gaussian band</span><span><i style="background:#5f6d86"></i>perfect calibration</span></div>`, 0),
    card("c7", "Accuracy against ground truth", "Mean absolute spread error (bps) vs the simulator's true value on the valuation date, by how recently the bond traded. Lower is better.",
      `<div id="accChart" class="chart"></div><div class="legend-line"><span><i style="background:#5ef2d6"></i>ShadowMark</span><span><i style="background:#ffb547"></i>Last traded</span><span><i style="background:#ff5d7a"></i>Matrix (rating × tenor)</span></div>`, 60),
    card("c7", "Live replay: adaptive conformal inference", `Running coverage while ${p.live.n} prints stream in. ACI nudges α<sub>t</sub> after every miss or hit, so coverage converges to target under drift. ${p.live.suspect} print(s) flagged as suspect.`,
      `<div id="aciChart" class="chart"></div><div class="legend-line"><span><i style="background:#5ef2d6"></i>coverage with ACI</span><span><i style="background:#94a3b8"></i>static conformal</span><span><i style="background:#a78bfa"></i>α<sub>t</sub> (right axis)</span></div>`, 120),
    card("c5", `Invariants ${allOk ? "· all green" : "· ATTENTION"}`, "Re-checked on every startup against the live book; the pytest suite (property-based, adversarial) covers them in depth.",
      p.checks.map(c => `<div class="check"><span class="lamp ${c.ok ? "ok" : "bad"}"></span><span class="cn">${esc(c.name)}</span><span class="cd">${esc(c.detail)}</span></div>`).join(""), 180),
    card("c6", "Coverage by Mondrian bucket", "Guarantee holds per rating group × liquidity bucket, not just on average. Small buckets borrow the pooled quantile (marked).",
      `<table class="tbl"><tr><th>Bucket</th><th>OOS prints</th><th>Coverage @90%</th><th>Today's q</th></tr>
      ${p.by_bucket.map((b, k) => `<tr><td>${esc(b.bucket)}${b.pooled ? ' <span style="color:var(--ink3)">(pooled)</span>' : ""}</td><td>${b.n}</td><td>${b.coverage == null ? "—" : fmt(b.coverage * 100, 1) + "%"}</td><td>${fmt(p.conformal[k].q, 2)}</td></tr>`).join("")}</table>
      <div class="sub" style="margin-top:12px">Honest limits: with the model frozen for 30 days (no incremental updates) coverage is <b style="color:var(--amber)">${fmt(p.frozen_stress * 100, 1)}%</b>. The guaranteed band also contains the hidden true value for <b>${fmt(p.band_truth_coverage * 100, 1)}%</b> of bonds. It falls short of 90% because calibration only ever sees bonds that trade.</div>`, 240),
    card("c6", "Model internals", "Every hyperparameter is estimated from the data (type-II ML, variogram, Kalman MLE), none hand-tuned.",
      `<div class="stat-grid">
        <div><div class="k">Issuer dispersion τ<sub>u</sub></div><div class="v">${fmt(dg.tau_u_bps, 1)} bps</div></div>
        <div><div class="k">Bond dispersion τ<sub>v</sub></div><div class="v">${fmt(dg.tau_v_bps, 1)} bps</div></div>
        <div><div class="k">Staleness drift q</div><div class="v">${fmt(dg.q_idio_bps2_per_day, 2)} bps²/day</div></div>
        <div><div class="k">Factor drift</div><div class="v">${fmt(dg.q_factor_bps2_per_day, 2)} bps²/day</div></div>
        <div><div class="k">Print noise (liquid / illiquid)</div><div class="v">${fmt(dg.noise_bps.liquid, 1)} / ${fmt(dg.noise_bps.illiquid, 1)} bps</div></div>
        <div><div class="k">Outliers rejected / down-weighted</div><div class="v">${dg.n_rejected} / ${dg.n_downweighted}</div></div>
        <div><div class="k">G-sec curve fit RMSE</div><div class="v">${fmt(dg.curve_rmse_bps, 2)} bps</div></div>
        <div><div class="k">CRPS</div><div class="v">${fmt(p.crps_bps, 2)} bps</div></div>
        <div><div class="k">Fit time / cutoff</div><div class="v">${fmt(tm.fit_s_each, 2)} s</div></div>
        <div><div class="k">Mark + price all bonds</div><div class="v">${fmt(tm.mark_all_bonds_ms, 0)} ms</div></div>
        <div><div class="k">End-to-end pipeline</div><div class="v">${fmt(tm.total_s, 1)} s</div></div>
        <div><div class="k">Determinism hash</div><div class="v">${p.determinism_hash}</div></div>
      </div>
      <div class="sub" style="margin:14px 0 6px">Learned rating curve (bps over AAA): monotone by construction</div><div id="ratingChart" class="chart"></div>`, 300),
  ].join("");
  calChart(p); accChart(acc); aciChart(p.aci_trail); ratingChart(dg.rating_curve_bps);
}

function svgAxes(w, h, pad, xt, yt, X, Y, xf = v => v, yf = v => v) {
  return `${yt.map(v => `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(140,170,220,.08)"/><text x="${pad.l - 6}" y="${Y(v) + 3}" fill="#5f6d86" font-size="10" text-anchor="end">${yf(v)}</text>`).join("")}
    ${xt.map(v => `<text x="${X(v)}" y="${h - 6}" fill="#5f6d86" font-size="10" text-anchor="middle">${xf(v)}</text>`).join("")}`;
}

function calChart(p) {
  const w = 460, h = 270, pad = { l: 40, r: 10, t: 10, b: 24 };
  const X = v => pad.l + (v - 0.45) / 0.55 * (w - pad.l - pad.r), Y = v => pad.t + (1 - (v - 0.3) / 0.7) * (h - pad.t - pad.b);
  const pct = v => Math.round(v * 100) + "%";
  const cc = p.coverage_curve, nc = p.naive_curve;
  $("#calChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${svgAxes(w, h, pad, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [0.3, 0.5, 0.7, 0.9, 1.0], X, Y, pct, pct)}
    <line x1="${X(0.45)}" y1="${Y(0.45)}" x2="${X(1)}" y2="${Y(1)}" stroke="#5f6d86" stroke-dasharray="4 4"/>
    <polyline points="${nc.map(c => `${X(c.level)},${Y(c.empirical)}`).join(" ")}" fill="none" stroke="#ff5d7a" stroke-width="1.5" stroke-dasharray="5 3"/>
    ${nc.map(c => `<circle cx="${X(c.level)}" cy="${Y(c.empirical)}" r="3" fill="#ff5d7a"/>`).join("")}
    <polyline points="${cc.map(c => `${X(c.level)},${Y(c.empirical)}`).join(" ")}" fill="none" stroke="#5ef2d6" stroke-width="2.2"/>
    ${cc.map(c => `<line x1="${X(c.level)}" x2="${X(c.level)}" y1="${Y(c.ci_lo)}" y2="${Y(c.ci_hi)}" stroke="#5ef2d6" stroke-opacity=".55" stroke-width="2"/><circle cx="${X(c.level)}" cy="${Y(c.empirical)}" r="4.5" fill="#04060c" stroke="#5ef2d6" stroke-width="2"/>`).join("")}
    <text x="${w - pad.r}" y="${h - 20}" fill="#5f6d86" font-size="10" text-anchor="end">nominal level →</text>
  </svg>`;
}

function accChart(acc) {
  const cls = [["traded_last_60d", "Traded < 60d"], ["stale", "Stale"], ["never_traded", "Never traded"], ["all", "All bonds"]];
  const meth = [["ShadowMark", "#5ef2d6"], ["Last traded", "#ffb547"], ["Matrix (rating x tenor)", "#ff5d7a"]];
  const w = 640, h = 250, pad = { l: 36, r: 10, t: 16, b: 26 };
  const ymax = Math.max(...cls.flatMap(([c]) => meth.map(([m]) => acc[m][c].mae_bps))) * 1.15;
  const gw = (w - pad.l - pad.r) / cls.length, bw = gw / 4.2;
  const Y = v => pad.t + (1 - v / ymax) * (h - pad.t - pad.b);
  const yt = []; const st = niceStep(ymax / 4); for (let v = 0; v <= ymax; v += st) yt.push(v);
  let bars = "";
  cls.forEach(([c, lab], gi) => {
    meth.forEach(([m, col], mi) => {
      const v = acc[m][c].mae_bps, x = pad.l + gi * gw + gw * 0.12 + mi * bw * 1.08;
      bars += `<rect x="${x}" y="${Y(v)}" width="${bw}" height="${Y(0) - Y(v)}" rx="3" fill="${col}" fill-opacity="${mi === 0 ? 0.95 : 0.55}"><animate attributeName="height" from="0" to="${Y(0) - Y(v)}" dur=".8s" fill="freeze"/><animate attributeName="y" from="${Y(0)}" to="${Y(v)}" dur=".8s" fill="freeze"/></rect>
        <text x="${x + bw / 2}" y="${Y(v) - 4}" fill="${mi === 0 ? "#e6edf7" : "#9aa8c0"}" font-size="9.5" text-anchor="middle">${fmt(v, 1)}</text>`;
    });
    bars += `<text x="${pad.l + gi * gw + gw / 2}" y="${h - 6}" fill="#9aa8c0" font-size="10.5" text-anchor="middle">${lab} (${acc.ShadowMark[c].n})</text>`;
  });
  $("#accChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${yt.map(v => `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(140,170,220,.08)"/><text x="${pad.l - 6}" y="${Y(v) + 3}" fill="#5f6d86" font-size="10" text-anchor="end">${Math.round(v)}</text>`).join("")}${bars}</svg>`;
}

function aciChart(trail) {
  const w = 640, h = 220, pad = { l: 40, r: 40, t: 10, b: 22 };
  const n = trail.length; if (!n) return;
  const X = i => pad.l + i / (n - 1) * (w - pad.l - pad.r), Y = v => pad.t + (1 - (v - 0.6) / 0.4) * (h - pad.t - pad.b);
  const amax = Math.max(0.2, ...trail.map(t => t.alpha_t)), amin = Math.min(0, ...trail.map(t => t.alpha_t));
  const YA = v => pad.t + (1 - (v - amin) / (amax - amin)) * (h - pad.t - pad.b);
  const skip = Math.min(8, n - 1);
  const line = (key, Yf) => trail.slice(skip).map((t, i) => `${X(i + skip)},${Yf(t[key])}`).join(" ");
  $("#aciChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${svgAxes(w, h, pad, [0, Math.floor(n / 2), n - 1], [0.6, 0.7, 0.8, 0.9, 1.0], X, Y, v => "#" + v, v => Math.round(v * 100) + "%")}
    <line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(0.9)}" y2="${Y(0.9)}" stroke="#5ef2d6" stroke-opacity=".35" stroke-dasharray="6 4"/>
    <text x="${w - pad.r - 4}" y="${Y(0.9) - 5}" fill="#5ef2d6" font-size="10" text-anchor="end" opacity=".7">target 90%</text>
    <polyline points="${line("alpha_t", YA)}" fill="none" stroke="#a78bfa" stroke-width="1" opacity=".75"/>
    <polyline points="${line("static", Y)}" fill="none" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4 3"/>
    <polyline points="${line("coverage", Y)}" fill="none" stroke="#5ef2d6" stroke-width="2.2"/>
    <text x="${w - pad.r + 6}" y="${YA(amax) + 8}" fill="#a78bfa" font-size="9.5">α ${fmt(amax, 2)}</text>
    <text x="${w - pad.r + 6}" y="${YA(amin)}" fill="#a78bfa" font-size="9.5">α ${fmt(amin, 2)}</text>
  </svg>`;
}

function ratingChart(vals) {
  const w = 420, h = 110, pad = { l: 8, r: 8, t: 14, b: 18 };
  const vmax = Math.max(...vals) * 1.1 || 1, bw = (w - pad.l - pad.r) / vals.length;
  $("#ratingChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${vals.map((v, i) => {
    const bh = (h - pad.t - pad.b) * v / vmax, x = pad.l + i * bw + bw * 0.15;
    return `<rect x="${x}" y="${h - pad.b - bh}" width="${bw * 0.7}" height="${bh}" rx="3" fill="${RATING_COL[i]}" fill-opacity=".8"/><text x="${x + bw * 0.35}" y="${h - pad.b - bh - 3}" fill="#9aa8c0" font-size="9.5" text-anchor="middle">${Math.round(v)}</text><text x="${x + bw * 0.35}" y="${h - 5}" fill="#5f6d86" font-size="9.5" text-anchor="middle">${RATINGS[i]}</text>`;
  }).join("")}</svg>`;
}

boot().catch(err => { $("#boot .boot-text").textContent = "Failed to load: " + err.message; console.error(err); });
