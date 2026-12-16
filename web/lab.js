// The Training tab (docs/training_tab.md has the standard every training follows).
//
// The robot stays on the left, always visible; this panel follows the policy that drives it.
// Top to bottom: what is the same for every training (run, lesson, policy, live network, its
// rewards now and along its training, the weights of the next one), and last what is particular
// to the lesson, its orchestration.
// The panel's rules (José, 2026-12-12):
//   1. charts never move: fixed places, fixed heights;
//   2. clear scales: units, ticks, colour legends with numbers;
//   3. same start: the live and the training chart share the left margin and colours, and the one list of rewards chooses for both;
//   4. zoom by dragging across a chart, "Reset" goes back to live;
//   5. nothing changes by itself in front of the reader.
// Talks to ControlService only through call() (app.js).

(() => {
  const ML = 150;   // left margin of every time chart (px): the same start for all
  const MR = 64;    // right margin (colour legend / scale)
  const KEEP_S = 60; // seconds of frames kept in the page
  const REWARD_PALETTE = ['#4fd1c1', '#ff7a3d', '#4f9dff', '#e8c23a', '#c77dff', '#7fcf4a', '#ff5d8f',
    '#9be7ff', '#ffb17a', '#a0a8ff', '#d7f37b', '#ff9de2', '#6fe3a1', '#f0c987', '#8fb8ff', '#ffd1dc'];

  const L = {
    open: false, name: null, info: null, weights: null, frames: [], since: 0, dt: 0.02,
    live: true, span: 20, t0: null, t1: null, cursorT: null, pollTimer: null, polling: false,
    hiddenTerms: new Set(), termColors: {},
    rowScale: {}, check: null, topK: 40, anim: null, netDirty: true, lastNetKey: '',
    netEdges: [], strip: null, drag: null, perf: {},
    trainings: null, trId: null, pupH: 300, sel: new Set(), selName: '', hover: null, netMode: 'intensity', glow: {}, sigRef: {}, sigSwing: {}, edgeRef: {}, runs: null, order: 'body', orderUser: false,
    actOrder: {}, selJoint: null, jointState: null, rewardTerms: null,
  };
  window.__lab = L; // for debugging from the console: __lab.perf, __lab.frames

  // Theme colours, read once a second at most: getComputedStyle forces a style recalculation,
  // and the charts ask for colours hundreds of times per draw.
  let cssCache = {}, cssAt = 0;
  const css = (name) => {
    const now = performance.now();
    if (now - cssAt > 1000) { cssCache = {}; cssAt = now; }
    if (!(name in cssCache)) cssCache[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
    return cssCache[name];
  };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 2) => (v == null || !isFinite(v) ? '—' : Number(v).toFixed(d));

  function b64i8(b64) {
    const s = atob(b64);
    const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return new Int8Array(u.buffer);
  }

  // ---------- DOM skeleton (fixed, built once) ----------
  const root = document.getElementById('lab');
  if (!root) return;

  function layerName(i, n) {
    if (i === 0) return 'Sensors (input)';
    if (i === n - 1) return 'Output (actions)';
    return `Hidden ${i}`;
  }

  // ---------- side panel: Operation | Training tabs ----------
  // José, 2026-12-12: the robot is always visible on the left; on the right, a panel of about
  // half the screen with two tabs. Operation = the controls (#panel). Training = this lab. The
  // Training tab always shows the policy that is driving; picking another one switches to it, and
  // every chart keeps its place so the two can be compared.
  const LS_TAB = 'giar.side.tab.v1', LS_SPLIT = 'giar.side.width.v1', LS_TREE = 'giar.lab.tree.v1', LS_TRAINING = 'giar.lab.training.v1', LS_PUPPET = 'giar.lab.puppet.v1', LS_REWARDS = 'giar.lab.rewards.v1', LS_LAYERS = 'giar.lab.layers.v1', LS_NET = 'giar.lab.net.v1', LS_MODE = 'giar.lab.netmode.v1';
  const mainEl = document.querySelector('main');
  const panelEl = document.getElementById('panel');
  const split = document.getElementById('side-split');
  const tabs = [...document.querySelectorAll('#side-tabs [data-tab]')];
  const lsGet = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } };
  const curStatus = () => (typeof latestStatus !== 'undefined' ? latestStatus : null);

  function showTab(t) {
    tabs.forEach((b) => b.classList.toggle('on', b.dataset.tab === t));
    if (panelEl) panelEl.hidden = t !== 'op';
    root.hidden = t !== 'train';
    lsSet(LS_TAB, t);
    if (t === 'train') startLab(); else { stopLab(); placeMap(false); }
  }

  function infoShown() { const d = document.getElementById('policy-info-dock'); return d && !d.hidden; }
  function setInfo(show) {
    if (show && typeof openPolicyInfo === 'function') openPolicyInfo(L.name);
    if (!show && typeof closePolicyInfo === 'function' && infoShown()) closePolicyInfo();
    syncInfoBtn();
  }
  function syncInfoBtn() { root.querySelector('#lab-toggle-info').classList.toggle('on', infoShown()); }

  function bindSplit() {
    if (!split || !mainEl) return;
    // Resizing the live 3D view is expensive (see #views in index.html), so the drag moves a
    // thin guide line and the widths change once, on release.
    let ghost = null;
    split.addEventListener('pointerdown', (e) => {
      split.setPointerCapture(e.pointerId);
      split.classList.add('drag');
      ghost = el('div'); ghost.id = 'lab-split-ghost'; ghost.style.left = `${e.clientX}px`;
      document.body.appendChild(ghost);
    });
    split.addEventListener('pointermove', (e) => { if (ghost) ghost.style.left = `${e.clientX}px`; });
    const end = (e) => {
      if (!ghost) return;
      ghost.remove(); ghost = null; split.classList.remove('drag');
      const r = mainEl.getBoundingClientRect();
      const pct = Math.max(25, Math.min(80, 100 * (r.right - e.clientX) / r.width));
      document.body.style.setProperty('--side-w', `${pct.toFixed(1)}%`);
      lsSet(LS_SPLIT, pct.toFixed(1));
      setTimeout(() => { if (L.open) { drawStrip(); L.netDirty = true; } }, 50);
    };
    split.addEventListener('pointerup', end);
    split.addEventListener('pointercancel', end);
  }

  function startLab() {
    if (L.open) return;
    L.open = true;
    L.brainKey = L.treeText = null; // drawn while hidden, the tree could not scroll to the selected one
    // Before the socket is up the experiments come with the page's hello (window.labHello).
    if (!L.trainings && typeof ws !== 'undefined' && ws && ws.readyState === WebSocket.OPEN) loadExperiments();
    pushJoint();
    syncActive(true);
    if (!L.pollTimer) L.pollTimer = setInterval(poll, 100);
    if (!L.trainTimer) L.trainTimer = setInterval(pollTrain, 3000);
    if (!L.anim) L.anim = requestAnimationFrame(animate);
  }
  function stopLab() {
    if (L.open && L.selJoint != null) call('lab_select_joint', { joint: null }).catch(() => {}); // its can leaves the robot
    L.open = false;
    clearInterval(L.pollTimer); L.pollTimer = null;
    clearInterval(L.trainTimer); L.trainTimer = null;
    if (L.anim) cancelAnimationFrame(L.anim);
    L.anim = null;
  }

  // The ⚙ of a policy: the Training tab, driving that policy.
  function openLab(name) {
    showTab('train');
    const st = curStatus();
    if (name && st && st.active !== name) call('request_switch', { name }).catch((e) => note(`select: ${e.message}`));
  }

  // Follow the driving policy: a switch (from here, Operation, a ladder's live cut) reloads what
  // belongs to the policy -- info, weights, training curves -- without moving a chart.
  function syncActive(force) {
    if (!L.open) return;
    const st = curStatus();
    if (!st) return;
    renderBrain(st);
    renderRunNow(st);
    syncScene(st);
    renderControl(st);
    const name = st.active;
    if (!name || name === 'damping' || (name === L.name && !force)) return;
    L.name = name;
    note('');
    renderTrain();
    L.weights = null; L.actOrder = {}; L.netDirty = true;
    loadInfo();
    loadTraining();
    loadRewardTerms();
  }

  // The page's first state (app.js sayHello): fill the Training combo from it.
  window.labHello = (h) => { if (L.open) pushJoint(); loadExperiments(h.experiments); };
  // A new server process (relaunch): frame numbers restart, the policy may differ.
  window.labReset = () => {
    L.epoch = (L.epoch || 0) + 1; L.polling = false; // an answer the old process never sent must not block the polling
    L.since = 0; L.frames = []; L.name = null; L.sceneKey = null; L.families = null; L.famKey = null; L.netEdges = []; L.cursorT = null;
    if (L.open) syncActive(true); };

  // The scene playing is the server's (status.scene), WATCH reads it. A page that loads opens on it;
  // one already open keeps the lesson its reader chose and only says what is playing.
  const curScene = () => ((curStatus() || {}).scene) || null;
  function syncScene(st) {
    const sc = st.scene || null;
    const key = sc ? `${sc.id}|${sc.started}` : '';
    if (key === L.sceneKey) return;
    L.sceneKey = key;
    renderWatch();
    sayElsewhere(sc);
  }

  function sayElsewhere(sc) {
    const t = sc && sc.id !== L.trId && (L.trainings || []).find((x) => x.id === sc.id);
    const line = root.querySelector('#lab-active-note');
    if (t) { note(`Playing now, started from another page or the MCP: ${t.order}. ${t.title}`); line.dataset.scene = '1'; }
    else if (line.dataset.scene) { note(''); delete line.dataset.scene; }
  }

  window.openLab = openLab;

  function loadInfo() {
    const name = L.name;
    call('lab_info', { name }).then((info) => {
      if (name !== L.name) return;
      const sameNet = L.info && L.info.sizes.join() === info.sizes.join();
      L.info = info;
      L.dt = info.dt || 0.02;
      renderSummary();
      if (!sameNet || !L.strip) buildStrip(); else drawStrip();
      if (info.available) {
        call('lab_weights', { name }).then((w) => { if (name !== L.name) return; L.weights = decodeWeights(w); L.netDirty = true; });
      }
      root.querySelector('#lab-active-note').textContent = info.available ? ''
        : `No neurons to show for ${name}: ${info.reason || 'no readable layers'}`;
    }).catch((e) => { root.querySelector('#lab-net-sum').textContent = `Couldn't load the lab: ${e.message}`; });
  }

  function decodeWeights(w) {
    if (!w) return null;
    return w.layers.map((ly) => {
      const q = b64i8(ly.q);
      const f = new Float32Array(q.length);
      for (let j = 0; j < ly.out; j++) {
        const s = ly.scale[j] / 127;
        for (let i = 0; i < ly.in; i++) f[j * ly.in + i] = q[j * ly.in + i] * s;
      }
      return { out: ly.out, in: ly.in, w: f };
    });
  }

  // ---------- the summary line under the policy picker ----------
  function renderSummary() {
    const info = L.info;
    const params = info.available ? info.sizes.slice(1).reduce((n, s, i) => n + s * info.sizes[i] + s, 0) : 0;
    root.querySelector('#lab-net-sum').textContent = info.available
      ? `network ${info.sizes.join(' → ')} · ${info.activation} · ${params.toLocaleString()} parameters${info.antagonist ? ' · 2 muscles per joint' : ''}`
      : 'no readable network';
    updateCheck();
  }

  // ---------- polling ----------
  function poll() {
    if (!L.open || L.polling) return;
    const stopped = !!(curStatus() || {}).paused;
    if (stopped && L.wasStopped) { syncActive(false); return; } // a stopped robot sends nothing new
    L.wasStopped = stopped;
    L.polling = true;
    const epoch = L.epoch;
    call('lab_poll', { since: L.since }).then((r) => {
      if (epoch !== L.epoch) return;
      L.polling = false;
      L.dt = r.dt || L.dt;
      L.check = r.check;
      if (r.frames.length) {
        for (const f of r.frames) {
          // 16 bits at the two ends: s is kept so that q / 127 * s is the value in both cases
          f.L = f.layers ? f.layers.map(([b, s, bits]) => (bits === 16 ? { q: new Int16Array(b64i8(b).buffer), s: s * 127 / 32767, top: s } : { q: b64i8(b), s, top: s })) : null;
          delete f.layers;
          L.frames.push(f);
        }
        L.since = r.frames[r.frames.length - 1].k;
        const tEnd = L.frames[L.frames.length - 1].t;
        let cut = 0;
        while (cut < L.frames.length && L.frames[cut].t < tEnd - KEEP_S) cut++;
        if (cut) L.frames.splice(0, cut);
        L.netDirty = true;
      }
      updateCheck();
      syncActive(false);
      if (r.joint && L.selJoint != null) { L.jointState = r.joint; drawJointCan(); }
      updateRewardValues();
      if (performance.now() - (L.lastStrip || 0) > 200) { L.lastStrip = performance.now(); drawStrip(); }
    }).catch(() => { if (epoch === L.epoch) L.polling = false; });
  }

  function updateCheck() {
    const dd = document.getElementById('lab-check');
    if (!dd || !L.check) return;
    if (L.info && !L.info.available) { dd.textContent = ''; return; }
    const e = L.check.max_abs_err;
    if (e == null) { dd.textContent = 'waiting for the policy to drive'; return; }
    const ok = e < 1e-3;
    dd.textContent = `${ok ? '✓' : '≠'} shadow network vs live action: mean max |Δ| = ${e.toExponential(1)}`
      + (ok ? ' (it is the network driving)' : ' (a switch ramp, or not the same network)');
    dd.className = ok ? 'lab-ok' : 'lab-warn';
  }

  // ---------- 2. time strip ----------
  function layerHeight(i, n) { return i === 0 ? 130 : (i === n - 1 ? 100 : 110); }
  function buildStrip() {
    const wrap = root.querySelector('#lab-strip-charts');
    wrap.innerHTML = '';
    const charts = [], sizes = (L.info && L.info.sizes) || [];
    // Every neuron over time, under the network it belongs to: folded until asked for.
    if (L.layersOn) sizes.forEach((n, i) => charts.push({ id: `L${i}`, layer: i, title: layerName(i, sizes.length), unit: `${n} neurons`, h: layerHeight(i, sizes.length) }));
    charts.push({ id: 'rew', title: 'Rewards per term', unit: 'per second', h: 230 });
    charts.push({ id: 'axis', title: '', unit: '', h: 26 });
    L.strip = charts;
    L.heights = L.heights || {};
    for (const c of charts) {
      c.h0 = c.h;
      if (L.heights[c.id]) c.h = L.heights[c.id];
      const cv = el('canvas', 'lab-chart');
      cv.style.height = `${c.h}px`;
      cv.dataset.chart = c.id;
      c.canvas = cv;
      wrap.appendChild(cv);
      if (c.id === 'rew') {
        cv.addEventListener('mousemove', (e) => {
          const [a, b] = stripWindow(), x = e.clientX - cv.getBoundingClientRect().left;
          const f = x < ML || x > cv.clientWidth - MR ? null : frameAt(a + (x - ML) / (cv.clientWidth - MR - ML) * (b - a));
          const all = f && f.rew ? { ...f.rew, total: Object.values(f.rew).reduce((s, v) => s + v, 0) } : null;
          chartTip(e, f ? `${fmt(f.t - (L.origin || 0), 2)} s` : '', all && Object.entries(all).filter(([t]) => !L.hiddenTerms.has(t)));
        });
        cv.addEventListener('mouseleave', () => chartTip());
      }
    }
    const cursor = el('div', 'lab-cursor');
    cursor.hidden = true;
    cursor.appendChild(el('div', 'lab-cursor-grip'));
    wrap.appendChild(cursor);
    const sel = el('div', 'lab-select');
    sel.hidden = true;
    wrap.appendChild(sel);
    bindStripMouse(wrap);
    for (const c of charts) if (c.id !== 'axis') addGrip(wrap, c);
    placeGrips();
    drawStrip();
  }

  // The ✛ at the bottom right of every chart: drag it down for more vertical detail (that chart),
  // sideways to zoom in time (every chart, the left edge stays at 0). Double-click: reset.
  function addGrip(wrap, c) {
    const g = el('div', 'lab-grip', '✛');
    g.title = 'Drag down: taller chart · drag sideways: zoom in time · double-click: reset';
    c.grip = g;
    wrap.appendChild(g);
    g.addEventListener('mousedown', (e) => {
      e.preventDefault(); e.stopPropagation();
      const [a, b] = stripWindow();
      const d = { y0: e.clientY, x0: e.clientX, h0: c.h, span0: b - a };
      let raf = 0;
      const move = (ev) => {
        const dy = ev.clientY - d.y0, dx = ev.clientX - d.x0;
        c.h = Math.max(30, Math.min(900, Math.round(d.h0 + dy)));
        L.heights[c.id] = c.h;
        c.canvas.style.height = `${c.h}px`;
        if (Math.abs(dx) > 3) L.zoomSpan = Math.max(0.2, Math.min(KEEP_S, d.span0 * Math.exp(-dx / 160)));
        if (!raf) raf = requestAnimationFrame(() => { raf = 0; placeGrips(); drawStrip(); });
      };
      const up = () => { window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up); };
      window.addEventListener('mousemove', move);
      window.addEventListener('mouseup', up);
    });
    g.addEventListener('dblclick', (e) => {
      e.stopPropagation();
      c.h = c.h0; delete L.heights[c.id];
      c.canvas.style.height = `${c.h}px`;
      resetZoom();
    });
  }
  function placeGrips() {
    if (!L.strip) return;
    for (const c of L.strip) {
      if (!c.grip) continue;
      c.grip.style.top = `${c.canvas.offsetTop + c.canvas.offsetHeight - 22}px`;
      c.grip.style.left = `${c.canvas.offsetWidth - MR - 20}px`;
    }
  }
  function resetZoom() {
    L.zoomSpan = null; L.live = true;
    placeGrips(); drawStrip();
  }

  function stripWindow() {
    const fr = L.frames;
    const tNow = fr.length ? fr[fr.length - 1].t : 0;
    if (L.live && L.xmode === 'pulse' && fr.length && fr[fr.length - 1].pulse != null) {
      // this instance only: from its first frame, at least `span` wide, growing if it lasts longer
      const id = fr[fr.length - 1].pulse;
      let i = fr.length - 1;
      while (i > 0 && fr[i - 1].pulse === id) i--;
      const a = fr[i].t - fr[i].pt;
      L.origin = a;
      return [a, a + (L.zoomSpan || Math.max(L.span, tNow - a + L.dt))];
    }
    L.origin = 0;
    if (L.live) return [tNow - (L.zoomSpan || L.span), tNow];
    return [L.t0, L.t1];
  }

  function chartGeom(cv) {
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h, x0: ML, x1: w - MR, y0: 6, y1: h - 6 };
  }

  function lowerBound(t) {
    const fr = L.frames;
    let lo = 0, hi = fr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (fr[m].t < t) lo = m + 1; else hi = m; }
    return lo;
  }

  function niceTicks(a, b, n = 6) {
    const span = b - a;
    if (!(span > 0)) return [a];
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) || mag * 10;
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function drawFrameChrome(g, c, a, b) {
    const { ctx, w, h, x0, x1, y0, y1 } = g;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = css('--bg');
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeStyle = css('--line');
    ctx.lineWidth = 1;
    for (const t of niceTicks(a, b)) {
      const x = x0 + (t - a) / (b - a) * (x1 - x0);
      ctx.beginPath(); ctx.moveTo(x + 0.5, y0); ctx.lineTo(x + 0.5, y1); ctx.stroke();
    }
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
    if (c.title) {
      ctx.fillStyle = css('--ink');
      ctx.font = '600 12px -apple-system, sans-serif';
      ctx.fillText(c.title, 8, y0 + 13);
      ctx.fillStyle = css('--muted');
      ctx.font = '11px -apple-system, sans-serif';
      ctx.fillText(c.unit, 8, y0 + 28);
    }
  }

  function drawStrip() {
    if (!L.open || !L.strip) return;
    const t0perf = performance.now();
    try { drawStripInner(); } finally { L.perf.strip = performance.now() - t0perf; }
  }

  function drawStripInner() {
    const [a, b] = stripWindow();
    if (!(b > a)) return;
    const i0 = lowerBound(a), i1 = lowerBound(b + 1e-9);
    const fr = L.frames.slice(Math.max(0, i0 - 1), Math.min(L.frames.length, i1 + 1));
    updateScales(fr);
    drawWires(fr, a, b);
    if (!L.strip[0].canvas.clientWidth) return; // folded: the scales above still serve the network
    L.perf.charts = {};
    for (const c of L.strip) {
      const tc = performance.now();
      const g = chartGeom(c.canvas);
      L.perf.charts[c.id + '_geom'] = Math.round(performance.now() - tc);
      if (c.id === 'axis') { drawAxis(g, a, b); continue; }
      drawFrameChrome(g, c, a, b);
      if (c.id === 'rew') drawRewards(g, fr, a, b); else drawLayer(g, c, fr, a, b);
      L.perf.charts[c.id] = Math.round(performance.now() - tc);
    }
    // a policy change inside the window: a dashed line across every chart, named on the rewards
    for (const c of L.strip) {
      if (c.id === 'axis') continue;
      const g = chartGeom(c.canvas);
      for (let i = 1; i < fr.length; i++) {
        if (fr[i].policy === fr[i - 1].policy) continue;
        const x = xOf(g, a, b, fr[i].t);
        g.ctx.strokeStyle = css('--accent'); g.ctx.setLineDash([4, 3]); g.ctx.lineWidth = 1.5;
        g.ctx.beginPath(); g.ctx.moveTo(x, g.y0); g.ctx.lineTo(x, g.y1); g.ctx.stroke();
        g.ctx.setLineDash([]); g.ctx.lineWidth = 1;
        if (c.id === 'rew') { g.ctx.fillStyle = css('--accent'); g.ctx.font = '10px -apple-system, sans-serif'; g.ctx.fillText(`→ ${fr[i].policy}`, x + 3, g.y0 + 12); }
      }
    }
    drawOrderMarks(a, b);
    placeGrips();
    placeCursor();
    root.querySelector('#lab-live').textContent = L.live ? '❚❚ Pause charts' : '▶ Live';
    root.querySelector('#lab-window').textContent = `${fmt(a, 2)} → ${fmt(b, 2)} s · ${fmt(b - a, 2)} s shown`;
    const last = L.frames[L.frames.length - 1];
    root.querySelector('#lab-pulse-head').textContent = L.origin && last
      ? `Instance #${last.pulse}: ${last.pl || 'episode'} · ${fmt(last.pt, 1)} s` : '';
  }

  // This order's expected settle time (orange) and when both hands reached (green), from the
  // server's live reward bins: the marks the training's own live chart carried.
  function drawOrderMarks(a, b) {
    if (!L.origin) return;
    const bins = (typeof latestStatus !== 'undefined' && latestStatus && latestStatus.live_rewards && latestStatus.live_rewards.bins) || [];
    const o = bins.length ? bins[bins.length - 1].order : null;
    const last = L.frames[L.frames.length - 1];
    if (!o || !last || last.pl !== `point ${o.n}`) return;
    const marks = [];
    if (o.expected_s != null) marks.push([o.expected_s, '#f0883e', `expected ${fmt(o.expected_s, 1)} s`]);
    if (o.reached_s != null) marks.push([o.reached_s, '#3fb950', `reached ${fmt(o.reached_s, 1)} s`]);
    for (const c of L.strip) {
      if (c.id === 'axis') continue;
      const g = chartGeom(c.canvas);
      for (const [ts, col, txt] of marks) {
        const t = L.origin + ts;
        if (t < a || t > b) continue;
        const x = xOf(g, a, b, t);
        g.ctx.strokeStyle = col; g.ctx.lineWidth = 1.5;
        g.ctx.beginPath(); g.ctx.moveTo(x, g.y0); g.ctx.lineTo(x, g.y1); g.ctx.stroke();
        g.ctx.lineWidth = 1;
        if (c.id === 'rew') { g.ctx.fillStyle = col; g.ctx.font = '10px -apple-system, sans-serif'; g.ctx.fillText(txt, x + 3, g.y1 - 4); }
      }
    }
  }

  function drawAxis(g, a, b) {
    const { ctx, w, h, x0, x1 } = g;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = css('--muted');
    ctx.font = '11px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    for (const t of niceTicks(a, b)) {
      const x = x0 + (t - a) / (b - a) * (x1 - x0);
      ctx.fillRect(x, 0, 1, 5);
      ctx.fillText(`${+(t - (L.origin || 0)).toFixed(2)}`, x, 17);
    }
    ctx.textAlign = 'left';
    ctx.fillText(L.origin ? 'time (s since this instance began)' : 'time (s of simulation)', 8, 17);
    ctx.textAlign = 'start';
  }

  function yScale(g, lo, hi) {
    if (!(hi > lo)) { hi = lo + 1; }
    const pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    return { lo, hi, y: (v) => g.y1 - (v - lo) / (hi - lo) * (g.y1 - g.y0) };
  }

  function drawYTicks(g, ys, digits) {
    const { ctx, x1 } = g;
    ctx.fillStyle = css('--muted');
    ctx.font = '10px -apple-system, sans-serif';
    for (const v of niceTicks(ys.lo, ys.hi, 3)) {
      const y = ys.y(v);
      if (y < g.y0 + 4 || y > g.y1 - 2) continue;
      ctx.fillRect(x1, y, 4, 1);
      ctx.fillText(fmt(v, digits), x1 + 6, y + 3);
    }
  }

  function xOf(g, a, b, t) { return g.x0 + (t - a) / (b - a) * (g.x1 - g.x0); }

  function termColor(name) {
    if (!L.termColors[name]) L.termColors[name] = REWARD_PALETTE[Object.keys(L.termColors).length % REWARD_PALETTE.length];
    return L.termColors[name];
  }

  function drawRewards(g, fr, a, b) {
    const { ctx } = g;
    const terms = new Set();
    for (const f of fr) for (const k of Object.keys(f.rew || {})) terms.add(k);
    const shown = [...terms].filter((t) => !L.hiddenTerms.has(t));
    let lo = Infinity, hi = -Infinity;
    for (const f of fr) {
      let tot = 0;
      for (const t of terms) { const v = f.rew[t] || 0; tot += v; if (!L.hiddenTerms.has(t)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
      if (!L.hiddenTerms.has('total')) { lo = Math.min(lo, tot); hi = Math.max(hi, tot); }
    }
    if (!isFinite(lo)) { lo = -1; hi = 1; }
    lo = Math.min(lo, 0); hi = Math.max(hi, 0);
    const ys = yScale(g, lo, hi);
    ctx.strokeStyle = css('--muted');
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(g.x0, ys.y(0)); ctx.lineTo(g.x1, ys.y(0)); ctx.stroke();
    ctx.setLineDash([]);
    const line = (get, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
      fr.forEach((f, i) => { const x = xOf(g, a, b, f.t), y = ys.y(get(f)); if (i && !f.reset && f.t - fr[i - 1].t < 3 * L.dt) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke();
    };
    for (const t of shown) line((f) => f.rew[t] || 0, termColor(t), 1.2);
    if (!L.hiddenTerms.has('total')) line((f) => Object.values(f.rew || {}).reduce((s, v) => s + v, 0), css('--ink'), 2.2);
    drawYTicks(g, ys, 2);
    const last = fr[fr.length - 1];
    if (last) {
      const val = (t) => (t === 'total' ? Object.values(last.rew || {}).reduce((s, v) => s + v, 0) : last.rew[t] || 0);
      endLabels(g, [...shown, ...(L.hiddenTerms.has('total') ? [] : ['total'])].map((t) => ({ t, v: val(t) })), ys, xOf(g, a, b, last.t));
    }
    noteTerms(terms);
  }

  // The charts carry their own names: the biggest lines, at their end, in their colour.
  const lineColor = (t) => (t === 'total' ? css('--ink') : termColor(t));
  function endLabels(g, lines, ys, x) {
    const { ctx } = g, H = 12, max = Math.max(1, Math.min(8, Math.floor((g.y1 - g.y0) / H)));
    const top = lines.sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, max).map((l) => ({ ...l, y: ys.y(l.v) })).sort((p, q) => p.y - q.y);
    let y = g.y0 + 8;
    for (const l of top) { l.y = Math.max(l.y, y); y = l.y + H; }
    y = g.y1 - 4;
    for (const l of [...top].reverse()) { l.y = Math.min(l.y, y); y = l.y - H; }
    ctx.font = '11px -apple-system, sans-serif';
    const wide = Math.max(0, ...top.map((l) => ctx.measureText(l.t).width));
    const left = x + 6 + wide > g.x1;
    ctx.textAlign = left ? 'right' : 'left'; ctx.lineWidth = 3; ctx.strokeStyle = css('--bg');
    for (const l of top) {
      const px = left ? Math.min(x, g.x1) - 6 : x + 6;
      ctx.strokeText(l.t, px, l.y + 3); ctx.fillStyle = lineColor(l.t); ctx.fillText(l.t, px, l.y + 3);
    }
    ctx.textAlign = 'start'; ctx.lineWidth = 1;
  }

  // What the pointer is on: the drawn rewards there, the biggest first.
  document.addEventListener('scroll', () => chartTip(), true);
  function chartTip(e, head, vals) {
    if (!L.chartTip && !vals) return;
    const tip = L.chartTip || (L.chartTip = document.body.appendChild(el('div', 'lab-chart-tip')));
    tip.hidden = !vals || !vals.length;
    if (tip.hidden) return;
    tip.innerHTML = '';
    tip.appendChild(el('div', 'lab-muted', head));
    const top = vals.sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]));
    for (const [t, v, color] of top.slice(0, 12)) {
      const d = el('div'), sw = el('span', 'lab-swatch'); sw.style.background = color || lineColor(t);
      d.append(sw, document.createTextNode(t), el('b', null, fmt(v, 3))); tip.appendChild(d);
    }
    if (top.length > 12) tip.appendChild(el('div', 'lab-muted', `and ${top.length - 12} smaller`));
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.max(8, Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8))}px`;
  }

  function divergingRGB(v) { // v in [-1, 1]: teal (neg) — ink-black — orange (pos)
    v = Math.max(-1, Math.min(1, v));
    if (v >= 0) return [Math.round(v * 255), Math.round(v * 122), Math.round(v * 61)];
    const m = -v;
    return [Math.round(m * 79), Math.round(m * 209), Math.round(m * 193)];
  }

  // The output layer keeps its own order: with two muscles per joint the pair (agonist,
  // antagonist) sits side by side there, which is what the joint picker relies on.
  // In the live network, "by the body" also orders the output (Puppet): see netOrder.
  const byBody = () => L.order === 'body' && !!puppet();
  function puppet() {
    if (L.pupInfo !== L.info) { L.pupInfo = L.info; L.pup = L.info && L.info.available ? Puppet.build(L.info) : null; keepSelection(); sizeNet(); }
    return L.pup;
  }
  function netOrder(li, n) {
    if (!byBody()) return layerOrder(li, n);
    return li === 0 ? L.pup.inOrder : li === L.info.sizes.length - 1 ? L.pup.outOrder : null;
  }
  function layerOrder(li, n) {
    if (!L.info || li === L.info.sizes.length - 1) return null;
    if (L.order === 'activity' && L.actOrder[li] && L.actOrder[li].length === n) return L.actOrder[li];
    return null;
  }

  // One line per neuron over time, in the order the network above has them: a neuron that follows
  // a stimulus shows its rhythm here.
  function drawLayer(g, c, fr, a, b) {
    const { ctx } = g;
    const li = c.layer;
    const n = L.info.sizes[li];
    const valid = fr.filter((f) => f.L && f.L[li] && f.L[li].q.length === n);
    const pw = Math.max(1, Math.floor(g.x1 - g.x0));
    if (!valid.length) {
      ctx.fillStyle = css('--muted');
      ctx.font = '11px -apple-system, sans-serif';
      ctx.fillText(L.info.available ? 'no activations in this window' : (L.info.reason || 'no readable layers'), g.x0 + 8, (g.y0 + g.y1) / 2);
      return;
    }
    const rowScale = L.rowScale[li], scale = L[`scale${li}`] || 1; // updateScales: the network's own
    const cols = Math.min(pw, Math.max(1, Math.round((b - a) / L.dt)));
    const img = new ImageData(cols, n);
    const order = netOrder(li, n);
    for (let x = 0; x < cols; x++) {
      const t = a + (x + 0.5) / cols * (b - a);
      // nearest frame
      let idx = 0, lo = 0, hi = valid.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (valid[m].t < t) lo = m + 1; else hi = m; }
      idx = lo;
      if (idx > 0 && Math.abs(valid[idx - 1].t - t) < Math.abs(valid[idx].t - t)) idx--;
      const f = valid[idx];
      if (Math.abs(f.t - t) > Math.max(2 * L.dt, (b - a) / cols)) continue; // a gap: leave it blank
      const { q, s } = f.L[li];
      for (let r = 0; r < n; r++) {
        const j = order ? order[r] : r;
        const value = q[j] / 127 * s;
        const [R, G, B] = divergingRGB(rowScale ? value / rowScale[j] : value / scale);
        const p = (r * cols + x) * 4;
        img.data[p] = R; img.data[p + 1] = G; img.data[p + 2] = B; img.data[p + 3] = 255;
      }
    }
    const off = document.createElement('canvas');
    off.width = cols; off.height = n;
    off.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, g.x0 + 1, g.y0 + 1, g.x1 - g.x0 - 2, g.y1 - g.y0 - 2);
    // what the rows are, at the left edge: body parts, or the checkpoint's own groups of sensors
    if (byBody() && (li === 0 || li === L.info.sizes.length - 1)) drawBodyBands(ctx, li ? 'outs' : 'rows', n, g);
    else if (li === 0 && L.info.arch && L.info.arch.inputs && !order) drawTermBands(ctx, n, g);
    // colour legend (right margin)
    const lx = g.x1 + 6, ly0 = g.y0 + 4, ly1 = g.y1 - 4;
    for (let y = ly0; y < ly1; y++) { const v = 1 - 2 * (y - ly0) / (ly1 - ly0); const [R, G, B] = divergingRGB(v); ctx.fillStyle = `rgb(${R},${G},${B})`; ctx.fillRect(lx, y, 8, 1); }
    ctx.fillStyle = css('--muted');
    ctx.font = '10px -apple-system, sans-serif';
    const top = rowScale ? '+max' : `+${fmt(scale, 2)}`;
    const bot = rowScale ? '−max' : `−${fmt(scale, 2)}`;
    ctx.fillText(top, lx + 11, ly0 + 7);
    ctx.fillText('0', lx + 11, (ly0 + ly1) / 2 + 3);
    ctx.fillText(bot, lx + 11, ly1);
  }

  function drawTermBands(ctx, n, g) {
    const inputs = L.info.arch.inputs;
    ctx.font = '9px -apple-system, sans-serif';
    inputs.forEach((t, i) => {
      const y = g.y0 + t.offset / n * (g.y1 - g.y0);
      const h = t.total / n * (g.y1 - g.y0);
      ctx.fillStyle = i % 2 ? 'rgba(127,127,127,.35)' : 'rgba(127,127,127,.15)';
      ctx.fillRect(g.x0 - 6, y, 5, h);
      if (h > 9) { ctx.fillStyle = css('--muted'); ctx.textAlign = 'right'; ctx.fillText(t.name, g.x0 - 9, y + Math.min(h, 18) - 3); ctx.textAlign = 'start'; }
    });
  }

  function drawBodyBands(ctx, key, n, g) {
    const parts = [];
    for (const e of L.pup.list) {
      if (!e[key].length) continue;
      const last = parts[parts.length - 1];
      if (last && last.part === e.part) last.n += e[key].length; else parts.push({ part: e.part, at: e[`${key}At`], n: e[key].length });
    }
    ctx.font = '9px -apple-system, sans-serif'; ctx.textAlign = 'right';
    for (const q of parts) {
      const y = g.y0 + q.at / n * (g.y1 - g.y0), h = q.n / n * (g.y1 - g.y0);
      ctx.fillStyle = Puppet.COLORS[q.part]; ctx.fillRect(g.x0 - 6, y + 0.5, 5, Math.max(1, h - 1));
      if (h > 8) ctx.fillText(q.part.replace('_', ' '), g.x0 - 9, y + h / 2 + 3);
    }
    ctx.textAlign = 'start';
  }

  // The colour scales of the live network and the puppet, from the window on screen: one per row
  // for the sensors (each on its own range), one per layer for the rest.
  function updateScales(fr) {
    if (!L.info || !L.info.sizes) return;
    L.info.sizes.forEach((n, li) => {
      const valid = fr.filter((f) => f.L && f.L[li] && f.L[li].q.length === n);
      if (!valid.length) return;
      if (li === 0) {
        const mx = new Float32Array(n);
        for (const { L: ls } of valid) { const { q, s } = ls[li], k = s / 127; for (let j = 0; j < n; j++) mx[j] = Math.max(mx[j], Math.abs(q[j] * k)); }
        for (let j = 0; j < n; j++) mx[j] = mx[j] || 1;
        L.rowScale[li] = mx;
        return;
      }
      const ss = valid.map((f) => f.L[li].top).sort((x, y) => x - y);
      L[`scale${li}`] = ss[Math.floor(ss.length * 0.5)] || 1;
      L.rowScale[li] = null;
    });
  }

  // ---- cursor, zoom ----
  function tAtX(x) {
    const cv = L.strip[0].canvas.clientWidth ? L.strip[0].canvas : root.querySelector('#lab-wires');
    const [a, b] = stripWindow();
    const w = cv.clientWidth;
    return a + (x - ML) / (w - MR - ML) * (b - a);
  }

  function placeCursor() {
    const wrap = root.querySelector('#lab-strip-charts');
    const cur = wrap.querySelector('.lab-cursor');
    const read = root.querySelector('#lab-cursor-read');
    placeWireCursor();
    if (L.cursorT == null) { cur.hidden = true; read.textContent = 'Click the chart: cursor · drag across it: see that portion · double-click: reset · ✛ bottom right: drag down for height, sideways to zoom in time'; return; }
    const [a, b] = stripWindow();
    const w = L.strip[0].canvas.clientWidth;
    const x = ML + (L.cursorT - a) / (b - a) * (w - MR - ML);
    cur.hidden = x < ML || x > w - MR;
    cur.style.left = `${x}px`;
    const f = frameAt(L.cursorT);
    read.innerHTML = '';
    read.append(
      el('b', null, `t = ${fmt(L.cursorT, 2)} s`),
      document.createTextNode(`  ·  episode ${f ? fmt(f.ep, 2) : '—'} s`),
    );
  }

  function frameAt(t) {
    if (!L.frames.length) return null;
    let i = lowerBound(t);
    if (i >= L.frames.length) i = L.frames.length - 1;
    if (i > 0 && Math.abs(L.frames[i - 1].t - t) < Math.abs(L.frames[i].t - t)) i--;
    return L.frames[i];
  }

  // Once per wrapper: it stays while its charts, cursor and selection are rebuilt.
  function bindStripMouse(wrap) {
    if (wrap.dataset.mouse) return;
    wrap.dataset.mouse = '1';
    const part = (c) => wrap.querySelector(c);
    const xIn = (e) => e.clientX - wrap.getBoundingClientRect().left;
    wrap.addEventListener('mousedown', (e) => {
      if (e.target.closest('.lab-cursor')) { e.preventDefault(); L.drag = { kind: 'cursor', wrap }; return; }
      const x = xIn(e);
      if (x < ML) return;
      e.preventDefault();
      L.drag = { kind: 'maybe', x0: x, wrap };
    });
    window.addEventListener('mousemove', (e) => {
      if (!L.drag || !L.open || L.drag.wrap !== wrap) return;
      const x = xIn(e);
      if (L.drag.kind === 'cursor') { L.cursorT = tAtX(x); L.netDirty = true; placeCursor(); return; }
      if (Math.abs(x - L.drag.x0) > 5) {
        const sel = part('.lab-select');
        L.drag.kind = 'zoom';
        sel.hidden = false;
        sel.style.left = `${Math.min(x, L.drag.x0)}px`;
        sel.style.width = `${Math.abs(x - L.drag.x0)}px`;
      }
    });
    wrap.addEventListener('dblclick', (e) => { if (xIn(e) >= ML) resetZoom(); });
    window.addEventListener('mouseup', (e) => {
      if (!L.drag || L.drag.wrap !== wrap) return;
      const d = L.drag;
      L.drag = null;
      part('.lab-select').hidden = true;
      if (d.kind === 'maybe') { L.cursorT = tAtX(d.x0); L.netDirty = true; placeCursor(); }
      else if (d.kind === 'zoom') {
        const ta = tAtX(Math.min(d.x0, xIn(e))), tb = tAtX(Math.max(d.x0, xIn(e)));
        if (tb - ta > 4 * L.dt) { L.live = false; L.t0 = ta; L.t1 = tb; drawStrip(); }
      }
    });
  }

  // ---------- 3. live network ----------
  function netInstant() {
    const f = L.cursorT != null ? frameAt(L.cursorT) : L.frames[L.frames.length - 1];
    return f && f.L ? f : null;
  }

  function act(f, li) {
    const { q, s } = f.L[li];
    const out = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) out[i] = q[i] / 127 * s;
    return out;
  }

  // The strongest messages (weight x activation) of each pair of layers. With lines picked: from the
  // first layer only those that leave the picked sensors, into the last only those that make the
  // picked orders, and the rest stays as a faint background (off).
  function computeEdges(f) {
    const edges = [];
    if (!L.weights) return edges;
    const ents = L.pup ? L.pup.list : [], picked = (dir, rows) => new Set(ents.filter((e) => L.sel.has(`${e.id}:${dir}`)).flatMap((e) => e[rows]));
    const inRows = picked('in', 'rows'), outRows = picked('out', 'outs'), last = L.weights.length - 1;
    for (let l = 0; l < L.weights.length; l++) {
      const { out, in: nin, w } = L.weights[l];
      const a = act(f, l);
      if (a.length !== nin) continue;
      const from = l === 0 && inRows.size ? inRows : null, to = l === last && outRows.size ? outRows : null;
      const is = from ? [...from] : null, ni = is ? is.length : nin;
      const K = L.topK;
      const best = []; let minAbs = 0, minIdx = -1;
      for (let j = 0; j < out; j++) {
        if (to && !to.has(j)) continue;
        const row = j * nin;
        for (let n = 0; n < ni; n++) {
          const i = is ? is[n] : n;
          const v = w[row + i] * a[i];
          const av = v < 0 ? -v : v;
          if (best.length < K) {
            best.push({ l, i, j, v, av });
            if (best.length === K) { minIdx = 0; for (let k = 1; k < K; k++) if (best[k].av < best[minIdx].av) minIdx = k; minAbs = best[minIdx].av; }
          } else if (av > minAbs) {
            best[minIdx] = { l, i, j, v, av };
            minIdx = 0; for (let k = 1; k < K; k++) if (best[k].av < best[minIdx].av) minIdx = k;
            minAbs = best[minIdx].av;
          }
        }
      }
      const mx = Math.max(1e-9, ...best.map((e) => e.av)), off = L.sel.size > 0 && !from && !to;
      // Intensity is in time too: against the strongest of the last seconds, not of this instant.
      const ref = L.edgeRef[l] = Math.max(mx, (L.edgeRef[l] || 0) * 0.99), floor = best.length < K ? 0 : minAbs;
      for (const e of best) {
        e.rel = e.av / mx; e.lum = Math.max(0, (e.av - floor) / Math.max(1e-9, ref - floor)); e.off = off;
        e.key = `m:${l}:${e.i}:${e.j}`;
        if (!L.sel.has(e.key)) edges.push(e);
      }
    }
    for (const key of L.sel) { // a message picked is always drawn, strong or not
      const m = messageOf(key);
      if (!m) continue;
      const v = mainValue(key, f), rel = lightOf(key, f);
      edges.push({ ...m, v, av: Math.abs(v), rel, lum: rel, off: false, key, picked: true });
    }
    return edges;
  }

  // ---------- lines: what each wire carries ----------
  // Keys: Puppet's `${id}:in` / `${id}:out`, and `m:layer:from:to` for a message between neurons.
  function messageOf(key) {
    const m = /^m:(\d+):(\d+):(\d+)$/.exec(key);
    return m && { l: +m[1], i: +m[2], j: +m[3] };
  }
  const entityOf = (key) => (L.pup ? L.pup.list.find((e) => e.id === key.replace(/:(in|out)$/, '')) : null) || null;
  const valueAt = (f, li, j) => f.L[li].q[j] / 127 * f.L[li].s;
  const newest = (t) => t.rows[t.rows.length - 1]; // the history's last frame: now
  // The one quantity that stands for a line, its brightness and its lane: a joint's angle, a
  // sensor's pressure, an order (agonist minus antagonist), and for a sensor of several axes the
  // size of its first reading (an IMU: how fast it turns).
  function lineSpec(key) {
    if (!L.specs || L.specsOf !== L.pup) { L.specs = {}; L.specsOf = L.pup; }
    if (L.specs[key]) return L.specs[key];
    const m = messageOf(key), e = m ? null : entityOf(key), n = L.info.sizes.length;
    let s = null;
    if (m) {
      const w = L.weights && L.weights[m.l];
      if (!w) return null;
      const k = w.w[m.j * w.in + m.i];
      s = { color: k >= 0 ? '#ff7a3d' : '#4fd1c1', label: `${layerName(m.l, n)} ${m.i} → ${layerName(m.l + 1, n)} ${m.j}`, group: key, what: 'message', main: (f) => k * valueAt(f, m.l, m.i) };
      s.parts = [{ label: 'message (weight × activation)', group: key, get: s.main }, { label: 'the neuron it leaves', group: `${key}a`, get: (f) => valueAt(f, m.l, m.i) }];
    } else if (e && key.endsWith(':out')) {
      const two = e.outs.length === 2, get = (j) => (f) => valueAt(f, n - 1, j);
      s = { color: e.color, label: `${sided(e)} order`, group: 'out', what: two ? 'agonist − antagonist' : 'order',
        main: two ? (f) => valueAt(f, n - 1, e.outs[0]) - valueAt(f, n - 1, e.outs[1]) : get(e.outs[0]) };
      s.parts = e.outs.map((j, k) => ({ label: two ? `order now: ${k ? 'antagonist' : 'agonist'}` : `order ${j}`, group: 'out', get: get(j) }));
    } else if (e) {
      const first = e.terms.find((t) => /angle|pos/.test(t.name)) || e.terms[0], same = e.terms.filter((t) => t.name === first.name).map(newest);
      s = { color: e.color, label: sided(e), group: first.name, what: first.name.replace(/_/g, ' '),
        main: same.length === 1 ? (f) => valueAt(f, 0, same[0]) : (f) => Math.hypot(...same.map((r) => valueAt(f, 0, r))) };
      s.parts = e.terms.map((t) => ({ label: /actions/.test(t.name) ? `last order: ${/antagonist/.test(t.label) ? 'antagonist' : /agonist/.test(t.label) ? 'agonist' : t.label}` : same.length > 1 ? `${t.name.replace(/_/g, ' ')} ${t.label}` : t.name === 'joint_angles' ? 'joint angle (rad)' : t.name.replace(/_/g, ' '),
        group: t.name, get: (f) => valueAt(f, 0, newest(t)) }));
    }
    if (s) L.specs[key] = s;
    return s;
  }
  const sided = (e) => { const s = /^(left|right)_/.exec(e.part); return s && !e.label.startsWith(s[1]) ? `${s[1]} ${e.label}` : e.label; };
  const mainValue = (key, f) => { const s = lineSpec(key); return s && f && f.L ? s.main(f) : 0; };
  const allLines = () => (L.pup ? L.pup.list.flatMap(Puppet.keysOf) : []);
  // Full brightness of a line: its largest of the last 10 s, and never less than a quarter of the
  // largest of its kind, so that a joint standing still does not shine with its own noise.
  function refreshRefs() {
    const end = L.frames.length && L.frames[L.frames.length - 1].t, kind = {}, own = {}, swing = {};
    const fr = L.frames.slice(lowerBound(end - 10)).filter((f, i) => f.L && i % 2 === 0);
    if (!fr.length) return;
    for (const key of [...allLines(), ...[...L.sel].filter(messageOf)]) {
      const s = lineSpec(key);
      if (!s) continue;
      let m = 0, lo = Infinity, hi = 0;
      for (const f of fr) { const v = Math.abs(s.main(f)); m = Math.max(m, v); if (f.t > end - 3) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
      own[key] = m; kind[s.group] = Math.max(kind[s.group] || 0, m);
      L.sigSwing[key] = { lo, hi }; swing[s.group] = Math.max(swing[s.group] || 1e-6, hi - lo);
    }
    for (const key in own) { const q = L.sigSwing[key]; q.much = Math.min(1, (q.hi - q.lo) / (0.2 * swing[lineSpec(key).group])); }
    for (const key in own) L.sigRef[key] = Math.max(own[key], 0.25 * kind[lineSpec(key).group], 1e-6);
  }
  const refOf = (key) => L.sigRef[key] || Infinity;
  // 0..1: how large the value is, and within that where it is in its swing of the last 3 s: a finger
  // that oscillates around a bent position blinks too, instead of shining all the time.
  function lightOf(key, f) {
    const v = Math.abs(mainValue(key, f)), q = L.sigSwing[key], a = Math.min(1, v / refOf(key));
    if (!q || !(q.hi > q.lo)) return a;
    return a * (1 - 0.8 * q.much * (1 - Math.max(0, Math.min(1, (v - q.lo) / (q.hi - q.lo)))));
  }

  // ---------- picking lines ----------
  const validKey = (k) => { const e = entityOf(k); return !!e && Puppet.keysOf(e).includes(k); };
  function keepSelection() { // another policy: the same wires stay picked, its neurons are others
    L.sel = new Set([...L.sel].filter(validKey)); L.glow = {}; L.sigRef = {}; L.sigSwing = {}; L.edgeRef = {}; L.hover = null;
    if (!L.sel.size) L.selName = '';
  }
  // The lines lit now: the picked ones and what the mouse is on. null: none, all are equal.
  function litLines() {
    if (!L.sel.size && !L.hover) return null;
    return L.hover ? new Set([...L.sel, ...L.hover.keys]) : L.sel;
  }
  function pickLines(h, add) {
    const had = h.keys.every((k) => L.sel.has(k));
    if (add) { h.keys.forEach((k) => (had ? L.sel.delete(k) : L.sel.add(k))); L.selName = ''; }
    else { const same = had && L.sel.size === h.keys.length; L.sel = new Set(same ? [] : h.keys); L.selName = same ? '' : h.title; }
    afterPick();
  }
  function afterPick() {
    L.edgeRef = {}; L.netDirty = true; refreshRefs();
    const ents = new Set([...L.sel].map(entityOf)), e = ents.size === 1 ? [...ents][0] : null;
    const joint = e && e.joint != null ? e.joint : null;
    if (joint !== L.selJoint) setJoint(joint);
    drawStrip();
  }

  // The picked lines over time, one lane each, on the rewards' time axis. One wire alone opens into
  // everything it carries. Lanes of the same kind share the height of their scale (each around its
  // own middle), so a joint that moves more looks like it.
  const MAX_LANES = 24;
  function wireLanes() {
    const keys = [...L.sel].filter(lineSpec), ents = new Set(keys.map((k) => entityOf(k) || k));
    if (ents.size === 1) return keys.flatMap((k) => { const s = lineSpec(k); return s.parts.map((p) => ({ ...p, color: s.color })); });
    return keys.map((k) => { const s = lineSpec(k); return { label: s.label, group: s.group, get: s.main, color: s.color }; });
  }
  function drawWires(fr, a, b) {
    const cv = root.querySelector('#lab-wires'), sub = root.querySelector('#lab-wires-sub');
    const n = L.sel.size, all = n && L.info && L.info.available ? wireLanes() : [], lanes = all.slice(0, MAX_LANES);
    const one = n && new Set([...L.sel].map((k) => entityOf(k) || k)).size === 1 ? lineSpec([...L.sel][0]) : null;
    sub.textContent = !n ? '— none picked'
      : `— ${one ? one.label : `${L.selName ? `${L.selName}: ` : ''}${n} lines, ${[...new Set([...L.sel].map((k) => (lineSpec(k) || {}).what))].join(' / ')}`}${all.length > lanes.length ? ` (the first ${lanes.length} drawn)` : ''}`;
    root.querySelector('#lab-wires-clear').hidden = !n;
    if (!cv.clientWidth) return; // folded
    const g = chartGeom(cv), { ctx } = g;
    g.y1 = g.h - 24;
    drawFrameChrome(g, {}, a, b);
    L.wireLanes = lanes;
    ctx.font = '11px -apple-system, sans-serif'; ctx.fillStyle = css('--muted'); ctx.textAlign = 'center';
    for (const t of niceTicks(a, b)) ctx.fillText(`${+(t - (L.origin || 0)).toFixed(2)}`, xOf(g, a, b, t), g.h - 8);
    ctx.textAlign = 'start'; ctx.fillText('time (s)', 8, g.h - 8);
    const ok = fr.filter((f) => f.L && f.L.length === (L.info && L.info.sizes ? L.info.sizes.length : 0) && f.L[0].q.length === L.info.sizes[0]);
    if (!n || !ok.length) {
      ctx.font = '13px -apple-system, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(!n ? 'Click a line of the network, or a part of the robot, to see it here over time'
        : (curStatus() || {}).paused ? 'The robot is stopped: PLAY ROBOT to see its signals' : 'waiting for activations…', (g.x0 + g.x1) / 2, (g.y0 + g.y1) / 2);
      ctx.textAlign = 'start';
      return;
    }
    const H = (g.y1 - g.y0) / lanes.length, span = {};
    for (const l of lanes) {
      l.v = ok.map(l.get); l.lo = Math.min(...l.v); l.hi = Math.max(...l.v);
      span[l.group] = Math.max(span[l.group] || 1e-3, l.hi - l.lo);
    }
    lanes.forEach((l, i) => {
      const y0 = g.y0 + i * H, y1 = y0 + H, mid = (l.lo + l.hi) / 2, half = span[l.group] / 2 * 1.15;
      const y = (v) => (y0 + y1) / 2 - (v - mid) / half * (H / 2 - 1);
      if (i) { ctx.strokeStyle = css('--line'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(g.x0, y0); ctx.lineTo(g.x1, y0); ctx.stroke(); }
      if (Math.abs(mid) < half) { ctx.strokeStyle = css('--muted'); ctx.globalAlpha = 0.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(g.x0, y(0)); ctx.lineTo(g.x1, y(0)); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
      ctx.strokeStyle = l.color; ctx.lineWidth = H > 30 ? 1.8 : 1.3;
      ctx.save(); ctx.beginPath(); ctx.rect(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0); ctx.clip();
      ctx.beginPath(); ok.forEach((f, k) => { const x = xOf(g, a, b, f.t); if (k && !f.reset && f.t - ok[k - 1].t < 3 * L.dt) ctx.lineTo(x, y(l.v[k])); else ctx.moveTo(x, y(l.v[k])); });
      ctx.stroke(); ctx.restore();
      ctx.lineWidth = 1;
      const px = Math.max(8, Math.min(12, H - 1)), my = (y0 + y1) / 2 + px * 0.35;
      ctx.font = `${px}px -apple-system, sans-serif`; ctx.fillStyle = l.color;
      ctx.fillText(l.label, 8, my, ML - 14);
      ctx.fillStyle = css('--muted');
      if (H > 40) { ctx.font = '10px -apple-system, sans-serif'; ctx.fillText(fmt(mid + half / 1.15, 2), g.x1 + 6, y0 + 11); ctx.fillText(fmt(mid - half / 1.15, 2), g.x1 + 6, y1 - 4); }
      ctx.font = `600 ${Math.min(11, px)}px -apple-system, sans-serif`; ctx.fillStyle = css('--ink');
      ctx.fillText(fmt(l.v[l.v.length - 1], 2), g.x1 + 6, my);
    });
  }
  function placeWireCursor() {
    const cv = root.querySelector('#lab-wires'), cur = root.querySelector('#lab-wires-wrap .lab-cursor'), w = cv.clientWidth;
    if (L.cursorT == null || !w) { cur.hidden = true; return; }
    const [a, b] = stripWindow(), x = ML + (L.cursorT - a) / (b - a) * (w - MR - ML);
    cur.hidden = x < ML || x > w - MR; cur.style.left = `${x}px`;
  }
  function bindWires() {
    const wrap = root.querySelector('#lab-wires-wrap'), cv = root.querySelector('#lab-wires');
    bindStripMouse(wrap);
    cv.addEventListener('mousemove', (e) => {
      const [a, b] = stripWindow(), x = e.clientX - cv.getBoundingClientRect().left;
      const f = x < ML || x > cv.clientWidth - MR || !L.sel.size ? null : frameAt(a + (x - ML) / (cv.clientWidth - MR - ML) * (b - a));
      chartTip(e, f ? `${fmt(f.t - (L.origin || 0), 2)} s` : '', f && f.L && (L.wireLanes || []).map((l) => [l.label, l.get(f), l.color]));
    });
    cv.addEventListener('mouseleave', () => chartTip());
    root.querySelector('#lab-wires-clear').onclick = () => { L.sel = new Set(); L.selName = ''; afterPick(); };
    root.querySelectorAll('[data-netmode]').forEach((b) => { b.onclick = () => setNetMode(b.dataset.netmode); });
    setNetMode(lsGet(LS_MODE) === 'particles' ? 'particles' : 'intensity');
  }
  function setNetMode(m) {
    L.netMode = m; L.netDirty = true; lsSet(LS_MODE, m);
    root.querySelectorAll('[data-netmode]').forEach((b) => { b.classList.toggle('on', b.dataset.netmode === m); b.setAttribute('aria-pressed', String(b.dataset.netmode === m)); });
  }

  // The canvas: the puppet (its height is the reader's, by the grip), the wiring, the network.
  const NET_H = 680, PUP_MIN = 70, PUP_MAX = 620;
  const puppetOn = () => byBody() && L.pupH >= PUP_MIN && !L.netSmall;
  const NET_SMALL = 170;
  function sizeNet() {
    const cv = root.querySelector('#lab-net-canvas'), grip = root.querySelector('#lab-pup-grip');
    const on = L.order === 'body' && L.pup && L.pupH >= PUP_MIN && !L.netSmall;
    cv.style.height = `${(L.netSmall ? NET_SMALL : NET_H) + (on ? L.pupH + Puppet.room(L.pup).bus : 0)}px`;
    grip.hidden = L.netSmall || !(L.order === 'body' && L.pup);
    grip.style.top = `${on ? L.pupH : 0}px`;
    grip.textContent = on ? '· · · drag: size of the puppet · · ·' : '▾ show the puppet';
    L.netDirty = true;
  }
  function netLayout(cv) {
    const sizes = L.info.sizes;
    const w = cv.clientWidth, h = cv.clientHeight;
    const pup = puppetOn() ? L.pup : null, rm = pup ? Puppet.room(pup) : null;
    const top = 30 + (pup ? L.pupH + rm.bus : 0), bot = h - 16;
    const m = Math.min(170, Math.max(90, w * 0.16)); // room for the layer names
    const ml = rm ? rm.left + 7 : m, mr = rm ? rm.right + 7 : m;
    const colX = sizes.map((_, i) => ml + i * ((w - ml - mr) / Math.max(1, sizes.length - 1)));
    const gkey = `${w}|${h}|${L.pupH}`;
    if (pup && (L.pupLayKey !== gkey || L.pupLayOf !== pup)) {
      L.pupLayKey = gkey; L.pupLayOf = pup;
      L.pupLay = Puppet.layout(pup, { w, h: L.pupH, xIn: colX[0] - 8, xOut: colX[colX.length - 1] + 8, top, bot });
    }
    const inv = sizes.map((n, li) => {
      const order = netOrder(li, n);
      if (!order) return null;
      const r = new Int32Array(n);
      order.forEach((j, k) => { r[j] = k; });
      return r;
    });
    const pos = (li, j) => top + ((inv[li] ? inv[li][j] : j) + 0.5) / sizes[li] * (bot - top);
    return { w, h, top, bot, colX, pos, pup: pup ? L.pupLay : null };
  }

  // The network is drawn in two layers: a static picture (neurons, message lines, names)
  // re-rendered only when the instant, the order or the size changes, and the pulses on top,
  // animated every frame.
  function drawNet(now) {
    const cv = root.querySelector('#lab-net-canvas');
    if (!cv || !L.info || !cv.clientWidth) return; // folded: nothing to draw on
    if (!L.info.available) { // e.g. an ONNX-only policy: say so instead of leaving the last network drawn
      puppet();
      const { ctx, w } = chartGeom(cv);
      ctx.clearRect(0, 0, w, cv.clientHeight);
      ctx.fillStyle = css('--muted'); ctx.font = '13px -apple-system, sans-serif';
      ctx.fillText(`No neurons to show: ${L.info.reason || 'no readable layers'}`, 20, 40);
      L.lastNetKey = '';
      return;
    }
    if (!cv.clientWidth || !cv.clientHeight) return;
    const g = chartGeom(cv);
    const { ctx, w, h } = g;
    puppet();
    const f = netInstant();
    const lit = litLines(), paused = (curStatus() || {}).paused, still = paused || L.cursorT != null;
    const key = `${f ? f.k : 'none'}|${L.order}|${L.selJoint}|${L.topK}|${lit ? [...lit].join() : ''}|${L.netMode}|${L.pupH}|${w}x${h}|${!!L.weights}`;
    if (L.netDirty || key !== L.lastNetKey || !L.netStatic) {
      if (f && now - (L.refsAt || -1e9) > 500) { L.refsAt = now; refreshRefs(); }
      L.netEdges = f ? computeEdges(f) : [];
      renderNetStatic(cv, f, lit);
      L.lastNetKey = key;
      L.netDirty = false;
      const note = root.querySelector('#lab-net-instant');
      if (note) note.textContent = f ? (L.cursorT != null ? `instant under the cursor: t = ${fmt(f.t, 2)} s` : `now: t = ${fmt(f.t, 2)} s`) : '';
    }
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(L.netStatic, 0, 0, w, h);
    const lay = L.netLay, ends = (e) => [lay.colX[e.l] + 7, lay.pos(e.l, e.i), lay.colX[e.l + 1] - 7, lay.pos(e.l + 1, e.j)];
    if (L.netMode === 'particles') {
      for (const e of L.netEdges) {
        if (e.off) continue;
        const [x1, y1, x2, y2] = ends(e), ph = ((now / 900) + (e.i * 0.137 + e.j * 0.071)) % 1;
        ctx.fillStyle = e.v >= 0 ? '#ffb17a' : '#9be7ff';
        ctx.beginPath(); ctx.arc(x1 + (x2 - x1) * ph, y1 + (y2 - y1) * ph, 1.4 + 1.8 * e.rel, 0, 2 * Math.PI); ctx.fill();
      }
    } else {
      // Every line eases to its brightness: a sine is seen as a soft blink, not as steps.
      const k = still ? 1 : 1 - Math.exp(-Math.min(200, now - (L.glowAt || now)) / 90), m = L.glow;
      L.glowAt = now;
      for (const id in m) m[id].to = 0;
      for (const e of L.netEdges) { const q = m[e.key] = m[e.key] || { at: 0 }; q.e = e; q.to = e.off ? 0.12 * e.lum : e.lum; }
      for (const id in m) {
        const q = m[id];
        q.at += (q.to - q.at) * k;
        if (q.at < 0.01 && !q.to) { delete m[id]; continue; }
        const [x1, y1, x2, y2] = ends(q.e), floor = q.e.picked ? 0.25 : 0;
        ctx.strokeStyle = q.e.v >= 0 ? '#ff7a3d' : '#4fd1c1'; ctx.globalAlpha = floor + (1 - floor) * q.at; ctx.lineWidth = (q.e.picked ? 1.6 : 0.5) + 2.2 * q.at;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      if (lay.pup && f) {
        const c = L.wireGlow = L.wireGlow || {};
        Puppet.glow(ctx, lay.pup, lit, (id) => { const to = lightOf(id, f); return (c[id] = (c[id] || 0) + (to - (c[id] || 0)) * k); });
      }
    }
    ctx.drawImage(L.netTop, 0, 0, w, h);
    if (lay.pup && f && L.netMode === 'particles') Puppet.pulses(ctx, lay.pup, L.pupVals || {}, lit, now);
  }

  // How much each part of the body is saying (0..1 of its range lately) and being told (-1..1:
  // with two muscles per joint, agonist minus antagonist).
  function puppetValues(f) {
    const out = {};
    if (!f || !L.pup) return out;
    const last = L.info.sizes.length - 1, x = act(f, 0), y = act(f, last), rs = L.rowScale[0];
    const ys = Math.max(1e-6, L[`scale${last}`] || f.L[last].top || 1);
    for (const e of L.pup.list) {
      let a = 0;
      for (const t of e.terms) { const r0 = t.rows[t.rows.length - 1]; a = Math.max(a, Math.abs(x[r0]) / ((rs && rs[r0]) || 1)); }
      const o = e.outs.length === 2 ? y[e.outs[0]] - y[e.outs[1]] : e.outs.length ? y[e.outs[0]] : null;
      out[e.id] = { in: Math.min(1, a), out: o == null ? null : Math.max(-1, Math.min(1, o / ys)) };
    }
    return out;
  }

  // Two pictures, what goes under the moving lines and what goes over them.
  function netSheet(name, w, h) {
    const dpr = window.devicePixelRatio || 1, W = Math.round(w * dpr), H = Math.round(h * dpr);
    const c = L[name] = L[name] || document.createElement('canvas');
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    return ctx;
  }
  function renderNetStatic(cv, f, lit) {
    const w = cv.clientWidth, h = cv.clientHeight;
    let ctx = netSheet('netStatic', w, h);
    const top = netSheet('netTop', w, h);
    const lay = L.netLay = netLayout(cv);
    const sizes = L.info.sizes;
    if (lay.pup) {
      const ink = { bg: css('--bg'), body: css('--bg-raised'), ink: css('--ink'), muted: css('--muted') };
      L.pupVals = puppetValues(f);
      Puppet.under(ctx, lay.pup, lit, L.netMode === 'intensity', ink);
      Puppet.over(top, lay.pup, L.pupVals, lit, ink);
    }
    ctx.font = '600 12px -apple-system, sans-serif';
    ctx.fillStyle = css('--ink');
    ctx.textAlign = 'center';
    sizes.forEach((n, li) => ctx.fillText(`${layerName(li, sizes.length)} · ${n}`, lay.colX[li], lay.top - 12));
    ctx.textAlign = 'start';
    if (L.netMode === 'particles') for (const e of L.netEdges) {
      const x1 = lay.colX[e.l] + 7, y1 = lay.pos(e.l, e.i), x2 = lay.colX[e.l + 1] - 7, y2 = lay.pos(e.l + 1, e.j);
      ctx.strokeStyle = e.v >= 0 ? `rgba(255,122,61,${e.off ? 0.06 : 0.25 + 0.65 * e.rel})` : `rgba(79,209,193,${e.off ? 0.06 : 0.25 + 0.65 * e.rel})`;
      ctx.lineWidth = 0.4 + 2.6 * e.rel;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
    if (!f) {
      ctx.fillStyle = css('--muted');
      ctx.font = '12px -apple-system, sans-serif';
      ctx.fillText((curStatus() || {}).paused ? 'The robot is stopped: PLAY ROBOT to see its neurons' : 'waiting for activations… (the lab records while this page is open)', lay.colX[0] + 20, (lay.top + lay.bot) / 2);
      return;
    }
    ctx = top;
    sizes.forEach((n, li) => {
      const a = act(f, li);
      const rs = li === 0 ? L.rowScale[0] : null;
      const sc = li === 0 ? 1 : (L[`scale${li}`] || f.L[li].top || 1);
      const hh = Math.max(1, (lay.bot - lay.top) / n);
      for (let j = 0; j < n; j++) {
        const v = rs ? a[j] / (rs[j] || 1) : a[j] / sc;
        const [R, G, B] = divergingRGB(v);
        ctx.fillStyle = `rgb(${R},${G},${B})`;
        ctx.fillRect(lay.colX[li] - 7, lay.pos(li, j) - hh / 2, 14, Math.max(1, hh - (hh > 3 ? 1 : 0)));
      }
      ctx.strokeStyle = css('--line');
      ctx.strokeRect(lay.colX[li] - 7.5, lay.top - 0.5, 15, lay.bot - lay.top + 1);
    });
    if (L.selJoint != null && !lay.pup) {
      // the picked joint: its output neuron(s) ringed, its name beside the output column
      const last = sizes.length - 1, n = sizes[last];
      const js = L.info.antagonist ? [2 * L.selJoint, 2 * L.selJoint + 1] : [L.selJoint];
      const hh = Math.max(3, (lay.bot - lay.top) / n);
      ctx.strokeStyle = css('--accent'); ctx.lineWidth = 2;
      const y0 = lay.pos(last, js[0]) - hh / 2, y1 = lay.pos(last, js[js.length - 1]) + hh / 2;
      ctx.strokeRect(lay.colX[last] - 10, y0 - 1, 20, y1 - y0 + 2);
      ctx.fillStyle = css('--accent'); ctx.font = '600 11px -apple-system, sans-serif';
      const nm = (L.info.joints || [])[L.selJoint] || `joint ${L.selJoint}`;
      ctx.fillText(nm.replace(/_joint$/, ''), lay.colX[last] + 14, (y0 + y1) / 2 + 4);
      if (L.info.antagonist) { ctx.font = '10px -apple-system, sans-serif'; ctx.fillText('agonist ▲ · antagonist ▼', lay.colX[last] + 14, (y0 + y1) / 2 + 17); }
      ctx.lineWidth = 1;
    }
    if (L.info.arch && L.info.arch.inputs && !netOrder(0, sizes[0])) {
      ctx.font = '10px -apple-system, sans-serif';
      ctx.fillStyle = css('--muted');
      ctx.textAlign = 'right';
      for (const t of L.info.arch.inputs) {
        const y = lay.top + (t.offset + t.total / 2) / sizes[0] * (lay.bot - lay.top);
        if (t.total / sizes[0] * (lay.bot - lay.top) > 9) ctx.fillText(`${t.name} (${t.per_frame}×${t.history})`, lay.colX[0] - 12, y + 3);
      }
      ctx.textAlign = 'start';
    }
  }

  function animate(now) {
    if (!L.open) { L.anim = null; return; }
    const t0perf = performance.now();
    if (!(curStatus() || {}).paused || L.netDirty) try { drawNet(now); } catch (e) { if (!L.netErr) { L.netErr = true; console.warn('lab network draw:', e); } }
    L.perf.net = performance.now() - t0perf;
    L.anim = requestAnimationFrame(animate);
  }

  function bindNetHover() {
    const cv = root.querySelector('#lab-net-canvas');
    const tip = root.querySelector('#lab-net-tip');
    cv.addEventListener('mousemove', (e) => {
      if (!L.info || !L.info.available) return;
      const r = cv.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const lay = netLayout(cv);
      const h0 = lineAt(lay, x, y);
      if ((L.hover && L.hover.keys.join()) !== (h0 ? h0.keys.join() : null)) { L.hover = h0; L.netDirty = true; }
      cv.style.cursor = h0 || neuronAt(lay, x, y) ? 'pointer' : 'default';
      if (h0) {
        tip.textContent = h0.e ? entityText(h0) : h0.message ? `${h0.title}\nClick: this message over time, below`
          : `${h0.title} · ${h0.keys.length} input lines\nClick: pick them all · Shift+click: add to the picked ones`;
        tip.hidden = false;
        tip.style.left = `${Math.max(0, Math.min(x + 14, r.width - tip.offsetWidth - 4))}px`;
        tip.style.top = `${y + 14}px`;
        return;
      }
      const li = lay.colX.findIndex((cx) => Math.abs(cx - x) < 12);
      if (li < 0 || y < lay.top || y > lay.bot) { tip.hidden = true; return; }
      const n = L.info.sizes[li];
      const rr = Math.min(n - 1, Math.max(0, Math.floor((y - lay.top) / (lay.bot - lay.top) * n)));
      const order = netOrder(li, n);
      const j = order ? order[rr] : rr;
      const f = netInstant();
      const a = f ? act(f, li)[j] : null;
      let what = `${layerName(li, L.info.sizes.length)} · neuron ${j}`;
      const arch = L.info.arch || {};
      if (li === 0 && arch.inputs) {
        const t = arch.inputs.find((t) => j >= t.offset && j < t.offset + t.total);
        if (t) { const k = (j - t.offset) % t.per_frame; const fr = Math.floor((j - t.offset) / t.per_frame); what = `${t.name}${t.labels && t.labels[k] ? ' · ' + t.labels[k] : ` [${k}]`}${t.history > 1 ? ` · frame −${t.history - 1 - fr}` : ''}`; }
      }
      if (li === L.info.sizes.length - 1 && arch.outputs && arch.outputs[j]) what = `output · ${arch.outputs[j]}`;
      tip.textContent = `${what} · a = ${a == null ? '—' : a.toFixed(3)}`;
      tip.hidden = false;
      tip.style.left = `${Math.min(x + 14, r.width - 260)}px`;
      tip.style.top = `${y + 10}px`;
    });
    cv.addEventListener('mouseleave', () => { tip.hidden = true; if (L.hover) { L.hover = null; L.netDirty = true; } });
  }
  // A part of the body in words: what it senses now and what it is ordered.
  function entityText({ e, keys }) {
    const f = netInstant(), dir = keys.length > 1 ? '' : keys[0].endsWith(':in') ? ', its input line' : ', its orders line', side = /^(left|right)_/.exec(e.part), lines = [`${side && !e.label.startsWith(side[1]) ? `${side[1]} ` : ''}${e.label}${dir} · ${e.rows.length} input neurons${e.outs.length ? `, ${e.outs.length} output` : ''}`];
    if (!f) return lines[0];
    const x = act(f, 0), y = act(f, L.info.sizes.length - 1), by = {};
    for (const t of e.terms) (by[t.name] = by[t.name] || []).push(x[t.rows[t.rows.length - 1]].toFixed(2));
    for (const k in by) lines.push(`${k.replace(/_/g, ' ')}: ${by[k].join(', ')}${/actions/.test(k) ? ' (what it was ordered before)' : ''}`);
    if (e.outs.length === 2) lines.push(`order now: agonist ${y[e.outs[0]].toFixed(2)}, antagonist ${y[e.outs[1]].toFixed(2)}`);
    else if (e.outs.length) lines.push(`order now: ${e.outs.map((j) => y[j].toFixed(2)).join(', ')}`);
    lines.push('Click: this line over time, below · Shift+click: add it');
    return lines.join('\n');
  }

  // What can be picked under the mouse: a part of the robot, a wire, or a message between neurons.
  function lineAt(lay, x, y) {
    const h = lay.pup && Puppet.hit(lay.pup, x, y);
    if (h) return h;
    if (y < lay.top || y > lay.bot || lay.colX.some((c) => Math.abs(c - x) < 14)) return null;
    let best = null, d = 4;
    for (const e of L.netEdges) {
      const x1 = lay.colX[e.l] + 7, x2 = lay.colX[e.l + 1] - 7;
      if (e.off || x < x1 || x > x2) continue;
      const y1 = lay.pos(e.l, e.i), y2 = lay.pos(e.l + 1, e.j), slope = (y2 - y1) / (x2 - x1);
      const q = Math.abs(y1 + (x - x1) * slope - y) / Math.hypot(1, slope);
      if (q < d) { d = q; best = e; }
    }
    const n = L.info.sizes.length;
    return best && { e: null, message: true, keys: [best.key], title: `${layerName(best.l, n)} ${best.i} → ${layerName(best.l + 1, n)} ${best.j}` };
  }
  // A neuron of the two ends, as {li, j}: they belong to a wire.
  function neuronAt(lay, x, y) {
    const last = L.info.sizes.length - 1;
    const li = [0, last].find((i) => Math.abs(lay.colX[i] - x) <= 14);
    if (li == null || y < lay.top || y > lay.bot) return null;
    const n = L.info.sizes[li], rr = Math.min(n - 1, Math.max(0, Math.floor((y - lay.top) / (lay.bot - lay.top) * n)));
    const order = netOrder(li, n);
    return { li, j: order ? order[rr] : rr };
  }
  // A click picks: the lines it lights and draws below. On an output neuron, its joint; with two
  // muscles per joint both neurons light up and the server draws the can on the robot.
  function bindNetClick() {
    const cv = root.querySelector('#lab-net-canvas');
    cv.addEventListener('click', (e) => {
      if (!L.info || !L.info.available) return;
      const r = cv.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const lay = netLayout(cv), h = lineAt(lay, x, y);
      if (h) { root.querySelector('#lab-net-tip').hidden = true; pickLines(h, e.shiftKey); return; }
      const at = neuronAt(lay, x, y);
      if (!at) return;
      const ent = L.pup && L.pup.list.find((p) => (at.li ? p.outs : p.rows).includes(at.j));
      if (ent) pickLines({ keys: [`${ent.id}:${at.li ? 'out' : 'in'}`], title: sided(ent) }, e.shiftKey);
      else if (at.li) { const j = L.info.antagonist ? Math.floor(at.j / 2) : at.j; selectJoint(j === L.selJoint ? null : j); }
    });
  }
  function bindPuppetGrip() {
    const grip = root.querySelector('#lab-pup-grip'), saved = parseFloat(lsGet(LS_PUPPET));
    if (isFinite(saved)) L.pupH = saved;
    const set = (h) => { L.pupH = h < PUP_MIN ? 0 : Math.min(PUP_MAX, Math.round(h)); lsSet(LS_PUPPET, L.pupH); sizeNet(); };
    let from = null;
    grip.addEventListener('pointerdown', (e) => { grip.setPointerCapture(e.pointerId); from = { y: e.clientY, h: L.pupH, moved: false }; e.preventDefault(); });
    grip.addEventListener('pointermove', (e) => { if (from && Math.abs(e.clientY - from.y) > 3) { from.moved = true; set(from.h + e.clientY - from.y); } });
    grip.addEventListener('pointerup', () => { if (from && !from.moved && L.pupH < PUP_MIN) set(300); from = null; });
    grip.addEventListener('dblclick', () => set(L.pupH < PUP_MIN ? 300 : 0));
    grip.addEventListener('keydown', (e) => {
      const d = { ArrowUp: -20, ArrowDown: 20 }[e.key];
      if (d) { e.preventDefault(); e.stopPropagation(); set(L.pupH < PUP_MIN && d > 0 ? PUP_MIN : L.pupH + d); }
    });
  }

  // ---------- 4. the experiment: a fixed protocol, shown, run as a whole ----------

  // ---------- WATCH: play the selected training's scene, or the experiment's protocol ----------
  function watchSpec() {
    const t = curTraining();
    if (!t) return null;
    return t.watch || null;
  }
  // One WATCH, one meaning (José, 2026-12-15): see what is being trained. While a run goes on it
  // is played by the run's newest live cut. Free tests of a policy belong to Operation.
  // A lesson is for the networks of one family: why it cannot play or train on this robot, or "".
  function alienTo(t) {
    const now = (curStatus() || {}).current_task;
    return t && t.family && now && t.family !== now ? `This training is for ${familyName(t.family)}; the robot runs ${familyName(now)}` : '';
  }
  function renderWatch() {
    const b = root.querySelector('#lab-watch');
    const spec = watchSpec(), sc = curScene();
    const on = !!(spec && sc && sc.id === (curTraining() || {}).id);
    const alien = alienTo(curTraining());
    b.disabled = !spec || (alien && !on);
    b.classList.toggle('on', on);
    b.textContent = on ? '■ STOP' : '▶ WATCH';
    b.title = !spec ? 'This training has no scene yet: drive the robot from Operation, panel Command'
      : alien ? alien
      : (spec.note || 'Play this training\'s scene');
    if (on) b.title = 'End the scene: the robot stays still';
  }
  const stopAll = () => call('stop_scene').catch(() => {});
  // STOP of WATCH: the scene ends and the robot stays still, nothing computed. WATCH wakes it.
  const stopStill = () => call('stop_scene').then(() => call('pause'));
  function toggleWatch() {
    const t = curTraining();
    if (!watchSpec() || !t) return;
    const sc = curScene();
    const on = sc && sc.id === t.id;
    const req = on ? stopStill() : call('start_scene', { experiment_id: t.id }).then(() => watchNewestCut(true));
    req.catch((e) => note(`WATCH: ${e.message}`));
  }
  // The run being made in this training: its newest cut drives, and the next ones as they come
  // (unless another policy was picked meanwhile).
  function watchNewestCut(first) {
    const t = curTraining(), st = curStatus(), sc = curScene();
    if (!t || !st || (!first && !(sc && sc.id === t.id))) return;
    const run = (L.tree || []).find((n) => n.running && (t.stages || []).includes(n.stage));
    if (!run) return;
    const loaded = run.cuts.map((c) => c.name).filter((n) => (st.policies || []).includes(n));
    const newest = loaded[loaded.length - 1];
    if (!newest) { if (first) note('This run has no live cut yet: you are watching the policy selected below.'); return; }
    if (st.active !== newest && (first || loaded.includes(st.active))) pick(newest);
  }

  const note = (text) => { root.querySelector('#lab-active-note').textContent = text; };
  function pick(name) {
    const st = curStatus();
    note('');
    if (st && shownTask() !== ownTask() && (L.shownTree || []).some((n) => n.name === name)) {
      note(`${Lineage.title(name)} belongs to ${familyName(shownTask())}: put that family on the robot first`); return;
    }
    if (st && !(st.policies || []).includes(name)) { note(`${name} is not loaded in this server yet`); return; }
    call('request_switch', { name }).catch((e) => note(`select: ${e.message}`));
  }

  // ---------- TRAIN: this training applied to the selected policy, in the background ----------
  function renderTrain() {
    const t = curTraining(), b = root.querySelector('#lab-train'), st = curStatus() || {};
    const can = !!(t && t.train);
    const on = can && !!((L.trainSt || {})[t.id] || {}).running;
    const other = !on && runsNow(st)[0], alien = can && alienTo(t);
    const waiting = can && !on && !(L.rewFor && L.rewFor.experiment === t.id); // never train without the weights on screen
    const name = Lineage.title(st.active);
    b.hidden = !can;
    b.disabled = !!other || !!alien || waiting;
    b.classList.toggle('on', on);
    b.textContent = on ? '■ STOP TRAINING' : '⚙ TRAIN';
    b.title = !can ? '' : on ? 'Stop this training: what it learned so far stays in its live cuts'
      : alien ? alien : waiting ? 'Reading its reward weights…'
      : other ? `One training at a time: ${other.name} is running` : `Train ${name} in the background: ${t.train.note || ''}`;
    const w = root.querySelector('#lab-act-watch');
    w.innerHTML = '';
    if (t && t.watch && t.watch.note) { w.appendChild(el('span', 'lab-act-k', 'Watch')); w.appendChild(document.createTextNode(t.watch.note)); }
    root.querySelector('#lab-act-train').hidden = !can;
    const each = root.querySelector('#lab-act-each');
    each.innerHTML = '';
    if (alien) each.append(el('b', null, `Only for ${familyName(t.family)} networks. `), document.createTextNode(`The robot runs ${familyName(st.current_task)}: put ${familyName(t.family)} on it first (under the selected policy).`));
    else if (can) each.append(el('b', null, on ? '' : `${name} → a new policy, its child. `), document.createTextNode(`${t.train.each || t.train.note || ''}${!on && Object.keys(changedRewards()).length ? ` With ${Object.keys(changedRewards()).length} reward weight(s) of yours.` : ''}`));
    const dur = root.querySelector('#lab-act-dur');
    dur.hidden = !(can && t.train.duration);
    dur.textContent = can && t.train.duration ? `⏱ ${t.train.duration}` : '';
  }
  function pollTrain() {
    call('experiment_training_status').then((all) => {
      L.trainSt = all || {};
      renderTrain();
      const st = curStatus();
      if (st) renderRunNow(st);
    }).catch(() => {});
    L.trainTicks = (L.trainTicks || 0) + 1;
    if (L.trainTicks % 5 === 0) { loadLineage(); if (!L.rewFor) loadRewardTerms(); }
  }
  function toggleTrain() {
    const t = curTraining(), st = curStatus();
    if (!t || !t.train || !st) return;
    const on = ((L.trainSt || {})[t.id] || {}).running;
    const req = on ? call('stop_experiment_training', { experiment_id: t.id })
      : call('start_experiment_training', { experiment_id: t.id, base: st.active, rewards: changedRewards() });
    req.then(() => { pollTrain(); setTimeout(loadLineage, 1500); }).catch((e) => note(`TRAIN: ${e.message}`));
  }

  // ---------- what is training right now: the first line of the tab ----------
  // Every run, whoever launched it: the web's own jobs, Kaggle, a ladder announced by its launcher
  // (status.training_jobs), and a chapter's TRAIN that does not announce itself.
  function runsNow(st) {
    const runs = (st.training_jobs || []).filter((j) => /run|queue|start|launch/i.test(String(j.status || '')))
      .map((j) => ({ name: j.policy_name, base: j.base_policy, phase: j.phase, pid: j.pid, done: j.iterations_done,
        total: j.iterations_planned || j.max_iterations, cap: j.max_iterations, min: j.max_minutes, elapsed: j.elapsed_s, where: j.backend, queued: /queue/i.test(j.status) }));
    for (const [id, e] of Object.entries(L.trainSt || {})) {
      if (!e.running || runs.some((r) => r.pid === e.pid)) continue;
      const t = (L.trainings || []).find((x) => x.id === id);
      const m = /--minutes (\d+)/.exec((e.argv || []).join(' '));
      runs.push({ id, name: t ? t.title : id, base: e.base, min: m ? +m[1] : null, elapsed: Date.now() / 1000 - e.started });
    }
    return runs;
  }
  const mins = (s) => (s < 90 ? `${Math.max(0, Math.round(s))} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
  function renderRunNow(st) {
    const box = root.querySelector('#lab-run-now'), runs = runsNow(st), r = runs[0];
    const see = root.querySelector('#lab-run-see'), halt = root.querySelector('#lab-run-stop');
    // Stopped from here whatever lesson is on screen.
    const mine = r && (r.id || (Object.entries(L.trainSt || {}).find(([, e]) => e.running && e.pid === r.pid) || [])[0]);
    halt.hidden = !mine;
    halt.onclick = mine ? () => { halt.disabled = true; call('stop_experiment_training', { experiment_id: mine }).then(() => { pollTrain(); setTimeout(pollTrain, 1500); }).catch((e) => note(`STOP: ${e.message}`)).finally(() => { halt.disabled = false; }); } : null;
    box.classList.toggle('on', !!r);
    let title = 'Nothing is training', detail = '', frac = 0;
    if (r) {
      title = `TRAINING · ${r.name}`;
      const exam = /exam/i.test(r.phase || '');
      // The critic warms up first, with a short plan of its own in the log: no estimate from it.
      const warm = !!(r.cap && r.total && r.total < r.cap);
      const left = exam || warm ? null : r.total && r.done > 5 ? r.elapsed * (r.total - r.done) / r.done : r.min ? r.min * 60 - r.elapsed : null;
      frac = exam ? 1 : warm ? 0 : r.total && r.done ? r.done / r.total : r.min ? r.elapsed / 60 / r.min : 0;
      detail = [r.base ? `from ${Lineage.title(r.base)}` : '', r.queued ? 'waiting in the queue' : exam ? 'taking its exam' : warm ? `warming up, ${r.done} of ${r.total}` : r.done ? `iteration ${r.done}${r.total ? ` of ${r.total}` : ''}` : 'starting',
        `${mins(r.elapsed || 0)} so far`, left > 0 ? `about ${mins(left)} of training left` : '', r.where && r.where !== 'local' ? `on ${r.where}` : '',
        runs.length > 1 ? `and ${runs.length - 1} more` : ''].filter(Boolean).join(' · ');
    } else {
      const last = (L.tree || []).filter((n) => n.kind === 'train' || n.kind === 'run').slice(-1)[0];
      if (last) detail = `last one: ${last.parents[0] ? Lineage.title(last.parents[0].name) : '?'} → ${last.kind === 'run' ? `${last.name}, no new policy` : Lineage.title(last.name)} · ${new Date(last.created * 1000).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}`;
    }
    root.querySelector('#lab-run-title').textContent = title;
    root.querySelector('#lab-run-detail').textContent = detail;
    root.querySelector('#lab-run-fill').style.width = `${Math.min(100, 100 * Math.max(0, frac)).toFixed(1)}%`;
    const node = r && (L.tree || []).find((n) => n.running && n.cuts.length);
    see.hidden = !node;
    see.title = node ? `Select its newest live cut (${node.cuts[node.cuts.length - 1].name})` : '';
    see.onclick = node ? () => pick(node.cuts[node.cuts.length - 1].name) : null;
  }

  // ---------- the selected policy: its name, its facts, its place in the family tree ----------
  // One tree per family: the networks of a family share sensors and outputs, so any training of
  // the family applies to any of them. The tree shown is the chapter's family, or the one picked.
  const ownTask = () => (curStatus() || {}).current_task || null;
  const shownTask = () => L.treeTask || ((curTraining() || {}).family) || ownTask();
  const familyName = (t) => (t || '').replace(/^Rugiar-/, '').replace(/^G1Edu-/, '');
  function loadLineage() {
    const own = ownTask(), shown = shownTask();
    if (!own) return;
    Promise.all([call('policy_lineage'), shown === own ? null : call('policy_lineage', { task: shown }),
      L.families ? null : call('list_families').then((f) => { L.families = f; }).catch(() => {})]).then(([mine, other]) => {
      L.tree = mine;
      if (shown === shownTask()) L.shownTree = other || mine;
      const st = curStatus();
      if (!st) return;
      renderBrain(st, true);
      renderRunNow(st);
      watchNewestCut(false);
    }).catch((e) => { root.querySelector('#lab-tree').textContent = `family tree not loaded: ${e.message}`; L.treeText = null; });
  }
  function renderFamilies() {
    const box = root.querySelector('#lab-families'), own = ownTask(), shown = shownTask();
    const per = { ...((L.families || {}).policies_per_task || {}) };
    const key = `${own}|${shown}|${Object.keys(per).length}`;
    if (key === L.famKey) return;
    L.famKey = key;
    box.innerHTML = '';
    const names = Object.keys(per).filter((t) => per[t].length || t === own).sort((a, b) => (b === own) - (a === own) || per[b].length - per[a].length);
    box.appendChild(el('span', 'lab-muted', 'Family'));
    for (const t of names) {
      const b = el('button', `lab-fam${t === shown ? ' on' : ''}`, familyName(t));
      b.type = 'button';
      b.title = `${t}${t === own ? ' · the robot runs this family' : ''}`;
      b.setAttribute('aria-pressed', String(t === shown));
      if (t === own) b.appendChild(el('span', 'lab-fam-live', ' ● on the robot'));
      b.onclick = () => { L.treeTask = t; L.shownTree = null; renderBrain(curStatus(), true); loadLineage(); };
      box.appendChild(b);
    }
    if (shown !== own) {
      const b = el('button', 'lab-btn', `Put ${familyName(shown)} on the robot`);
      b.type = 'button';
      b.title = 'Another family is another robot setup (sensors and outputs): the simulation starts again with it';
      b.onclick = () => {
        stopAll();
        call('switch_family', { task: shown }).then(() => {
          // the trainings on top are now that family's, when it has any
          const t = (L.trainings || []).filter((x) => x.family === shown).sort((x, y) => (x.order || 99) - (y.order || 99))[0];
          if (t) { L.trId = t.id; lsSet(LS_TRAINING, t.id); renderTraining(); }
          note(`Starting the robot with ${familyName(shown)}…`);
        }).catch((e) => note(`family: ${e.message}`));
      };
      box.append(b, el('span', 'lab-muted', `its networks are not compatible with ${familyName(own)}: no shared training, no mixing`));
    }
  }
  function treeCourses() {
    return (L.trainings || []).filter((t) => t.family === shownTask())
      .sort((a, b) => (a.order || 99) - (b.order || 99))
      .reduce((out, t) => { // chapters that share a stage are one course: the first one names it
        const stages = (t.stages || []).filter((s) => !out.some((c) => c.stages.includes(s)));
        if (stages.length) out.push({ title: t.title.replace(/\s*[(:].*$/, ''), stages });
        return out;
      }, []);
  }
  function renderBrain(st, force) {
    renderFamilies();
    const key = `${st.active}|${L.treeFolded}|${shownTask()}|${(L.trainings || []).length}|${L.trId}`;
    if (key === L.brainKey && !force) return;
    const shownTree = L.shownTree || [], treeText = JSON.stringify(shownTree);
    const sameTree = key === L.brainKey && L.treeText === treeText;
    L.brainKey = key;
    const tree = L.tree || [], n = Lineage.nodeOf(tree, st.active);
    const cutNow = n && (n.cuts || []).find((c) => c.name === st.active);
    root.querySelector('#lab-brain-name').textContent = Lineage.title(st.active) || '—';
    root.querySelector('#lab-brain-name').title = st.active || '';
    const f = (n && !cutNow && n.fitness) || {};
    const facts = !n ? [] : [
      cutNow ? `live cut at iteration ${cutNow.it}` : { merge: 'mix', distill: 'copied from its teachers' }[n.kind] || '',
      n.parents.length ? `${n.kind === 'merge' ? 'of' : 'from'} ${n.parents.map((p) => Lineage.title(p.name)).join(' + ')}` : '',
      cutNow ? 'no exam' : f.score != null ? `exam ${f.score.toFixed(2)} (lower is better)` : 'no exam on record',
      f.hand_m != null ? `hand ${Math.round(f.hand_m * 100)} cm from the ball` : '', f.fall_rate != null ? `falls ${(f.fall_rate * 100).toFixed(1)}%` : ''];
    root.querySelector('#lab-brain-facts').textContent = facts.filter(Boolean).join(' · ');
    const b = root.querySelector('#lab-tier'), tier = n && n.policy && !cutNow ? n.tier : null;
    b.hidden = !tier;
    b.className = `lab-tier ${tier || ''}`;
    b.textContent = tier === 'published' ? '✓ published' : 'local · publish';
    b.title = tier === 'published' ? 'In the repository: click to take it back to local work'
      : 'Local work: click to publish it to the repository (staged in git, committed with the next commit)';
    b.onclick = () => call('publish_policy', { name: st.active, on: tier !== 'published' }).then(loadLineage).catch((e) => note(`publish: ${e.message}`));
    const cuts = root.querySelector('#lab-cuts');
    cuts.innerHTML = '';
    if (n && (n.cuts || []).length) {
      cuts.appendChild(el('span', 'lab-muted', 'Along that training: '));
      for (const c of n.cuts) {
        const x = el('button', `lab-btn-small${c.name === st.active ? ' on' : ''}`, `iteration ${c.it}`);
        x.type = 'button'; x.title = c.name; x.onclick = () => pick(c.name);
        cuts.appendChild(x);
      }
      if (n.policy) {
        const x = el('button', `lab-btn-small${cutNow ? '' : ' on'}`, Lineage.title(n.name));
        x.type = 'button'; x.onclick = () => pick(n.name);
        cuts.appendChild(x);
      }
    }
    if (sameTree) return;
    L.treeText = treeText;
    if (!shownTree.length) { root.querySelector('#lab-tree').textContent = 'Loading the family tree…'; return; }
    const fold = root.querySelector('#lab-tree-fold');
    fold.textContent = L.treeFolded ? '▸ Family tree' : '▾ Family tree';
    fold.setAttribute('aria-expanded', String(!L.treeFolded));
    fold.title = L.treeFolded ? 'Open the whole family tree' : 'Fold: only the branch of the selected policy';
    Lineage[L.treeFolded ? 'drawBranch' : 'drawTree'](root.querySelector('#lab-tree'), shownTree, { courses: treeCourses(), active: st.active, onPick: pick });
  }

  // ---------- the training picker (top of the Training tab) ----------
  // Every curriculum stage is an experiment of kind "training" (experiments/<id>/experiment.json:
  // explanation, rules, the stages whose policies it owns); limb shaking is one of kind
  // "investigation". Picking one never moves a chart: its explanation floats over the page.
  const curTraining = () => (L.trainings || []).find((t) => t.id === L.trId) || null;
  const runningTask = () => (L.info && L.info.arch && L.info.arch.task) || (curStatus() || {}).task || null;

  function loadExperiments(given) {
    return (given ? Promise.resolve(given) : call('lab_experiments')).then((list) => {
      // Lessons only. The investigations (limb shaking, pinch) are to be redone (José, 2026-12-15).
      L.trainings = (list || []).filter((t) => t.kind === 'training');
      const sel = root.querySelector('#lab-training');
      sel.innerHTML = '';
      const groups = {};
      for (const t of L.trainings) {
        const g = `Curriculum · ${familyName(t.family)}`;
        (groups[g] = groups[g] || []).push(t);
      }
      const names = Object.keys(groups).sort();
      for (const g of names) {
        const og = el('optgroup'); og.label = g;
        groups[g].sort((a, b) => (a.order || 99) - (b.order || 99));
        for (const t of groups[g]) {
          const o = el('option', null, `${t.order}. ${t.title}`);
          o.value = t.id;
          og.appendChild(o);
        }
        sel.appendChild(og);
      }
      const st = curStatus();
      const sc = curScene();
      if (!L.trId && sc && L.trainings.some((t) => t.id === sc.id)) L.trId = sc.id;
      const saved = lsGet(LS_TRAINING);
      if (!L.trId && L.trainings.some((t) => t.id === saved)) L.trId = saved;
      if (!L.trId && st) selectTrainingForStage((st.policy_stage || {})[st.active]);
      if (!L.trId && L.trainings.length) L.trId = L.trainings[0].id;
      renderTraining();
    }).catch((e) => {
      const sel = root.querySelector('#lab-training');
      sel.innerHTML = '';
      sel.appendChild(el('option', null, `trainings not loaded: ${e.message}`));
    });
  }

  function selectTrainingForStage(stage) {
    if (!L.trainings) return;
    const task = runningTask();
    const t = L.trainings.find((x) => (!task || x.family === task) && (x.stages || []).includes(stage || ''));
    if (t && t.id !== L.trId) { L.trId = t.id; renderTraining(); }
  }

  function renderTraining() {
    const t = curTraining();
    if (!t) return;
    root.querySelector('#lab-training').value = t.id;
    // A chapter explains itself in free HTML (experiments/<id>/card.html) when it has one.
    const card = root.querySelector('#lab-tr-card');
    card.hidden = !t.card_html;
    card.innerHTML = t.card_html || '';
    for (const id of ['#lab-tr-title', '#lab-tr-summary', '#lab-tr-rules']) root.querySelector(id).hidden = !!t.card_html;
    root.querySelector('#lab-tr-title').textContent = `${t.order}. ${t.title}`;
    root.querySelector('#lab-tr-summary').textContent = t.question || '';
    const ul = root.querySelector('#lab-tr-rules');
    ul.innerHTML = '';
    for (const r of t.rules || []) ul.appendChild(el('li', null, r));
    root.querySelector('#lab-tr-status').textContent = t.status || '';
    loadRewardTerms();
    renderWatch();
    renderTrain();
    loadLineage();
    pollTrain();
    if (!root.querySelector('#lab-explain-pop').hidden) renderExplanation();
  }

  function renderExplanation() {
    const pop = root.querySelector('#lab-explain-pop');
    const t = curTraining();
    pop.innerHTML = '';
    if (!t) return;
    const close = el('button', 'lab-btn-small', '× close');
    close.style.float = 'right';
    close.onclick = () => { pop.hidden = true; };
    pop.appendChild(close);
    pop.appendChild(el('h3', null, t.title));
    pop.appendChild(el('div', 'lab-muted', `${t.family || ''}${t.stages && t.stages[0] ? ' · stage ' + t.stages.join(', ') : ''}`));
    pop.appendChild(el('p', null, t.question || ''));
    if (t.rules && t.rules.length) {
      pop.appendChild(el('h4', null, 'Rules'));
      const ul = el('ul', 'lab-rules');
      for (const r of t.rules) ul.appendChild(el('li', null, r));
      pop.appendChild(ul);
    }
    if (t.status) pop.appendChild(el('p', 'lab-tr-status', t.status));
  }

  // ---------- the rewards of the next training: which ones count, and how much ----------
  // The terms and weights are those of the stage the chapter trains, whatever the robot runs now.
  // What the reader changes stays with the chapter (this browser) and goes with TRAIN.
  function loadRewardTerms() {
    const t = curTraining();
    L.allTerms = new Set(trainTerms());
    if (!t) { L.rewardTerms = []; L.rewFor = null; renderRewardTable(); return; }
    call('training_rewards', { experiment_id: t.id }).then((r) => {
      if ((curTraining() || {}).id !== t.id) return;
      L.rewardTerms = r.terms || []; L.rewFor = r;
      renderRewardTable(); renderTrain(); renderControl(curStatus());
    }).catch((e) => { L.rewardTerms = []; L.rewFor = null; renderRewardTable(e.message); });
  }
  const rewStore = () => { try { return JSON.parse(lsGet(LS_REWARDS)) || {}; } catch (e) { return {}; } };
  function changedRewards() {
    const t = curTraining(), r = L.rewFor;
    if (!t || !r || !r.editable || r.experiment !== t.id) return {};
    const mine = rewStore()[t.id] || {}, out = {};
    for (const x of r.terms) if (x.name in mine && mine[x.name] !== x.weight) out[x.name] = mine[x.name];
    return out;
  }
  function setReward(name, weight) {
    const t = curTraining(), all = rewStore(), mine = all[t.id] = all[t.id] || {};
    if (weight == null) delete mine[name]; else mine[name] = weight;
    lsSet(LS_REWARDS, JSON.stringify(all));
    renderRewardTable(); renderTrain();
  }
  // Every reward there is, in one list: the stage's, and any other the two charts draw (the robot
  // may be running another stage, and the selected policy may come from one).
  function noteTerms(terms) {
    const known = L.allTerms = L.allTerms || new Set();
    const n = known.size;
    for (const t of terms) known.add(t);
    if (known.size !== n) renderRewardTable();
  }
  function showTerms(act) {
    act();
    root.querySelectorAll('#lab-rew-table tr[data-t]').forEach((tr) => {
      const hid = L.hiddenTerms.has(tr.dataset.t);
      tr.classList.toggle('hid', hid);
      tr.querySelector('.pick').setAttribute('aria-pressed', String(!hid));
    });
    drawStrip(); drawRewTrain();
  }
  const listed = () => [...root.querySelectorAll('#lab-rew-table tr[data-t]')].map((tr) => tr.dataset.t);
  const toggleTerm = (t) => showTerms(() => { if (!L.hiddenTerms.delete(t)) L.hiddenTerms.add(t); });
  const onlyTerm = (t) => showTerms(() => { L.hiddenTerms = new Set(listed().filter((x) => x !== t)); });
  root.querySelector('#lab-rew-all').onclick = () => showTerms(() => L.hiddenTerms.clear());
  root.querySelector('#lab-rew-none').onclick = () => showTerms(() => { L.hiddenTerms = new Set(listed()); });

  function renderRewardTable(err) {
    const box = root.querySelector('#lab-rew-table'), reset = root.querySelector('#lab-rew-reset'), say = root.querySelector('#lab-rew-note');
    const r = L.rewFor, terms = L.rewardTerms || [], mine = changedRewards(), n = Object.keys(mine).length;
    if (box.contains(document.activeElement) && document.activeElement.type === 'number' && !err && L.rewDrawn === r) { L.rewStale = true; return; } // not under the fingers
    L.rewDrawn = r; L.rewStale = false;
    box.innerHTML = '';
    reset.hidden = !n;
    say.textContent = err ? `rewards not loaded: ${err}` : !r ? '' : r.editable
      ? (n ? `${n} changed for the next TRAIN. The robot above still runs with the stage's weights.` : "Weights for the next TRAIN: the stage's own. Change any of them here.")
      : r.recipe ? "This training copies the tutor, it does not train on rewards: the weights are the stage's, for reference."
        : "This training has no TRAIN in the web yet: the weights are the stage's, for reference.";
    const tb = el('table'), hd = el('tr');
    for (const h of ['in the charts', 'train with it', 'weight', 'now', 'share now', 'what it is for']) hd.appendChild(el('th', null, h));
    tb.appendChild(hd);
    const row = (name, x) => {
      const w = x ? (name in mine ? mine[name] : x.weight) : null;
      const tr = el('tr', `${w === 0 ? 'off' : ''}${name in mine ? ' changed' : ''}${L.hiddenTerms.has(name) ? ' hid' : ''}`);
      tr.dataset.t = name;
      const td = el('td'), b = el('button', 'pick'), sw = el('span', 'lab-swatch');
      b.type = 'button'; b.setAttribute('aria-pressed', String(!L.hiddenTerms.has(name)));
      b.style.setProperty('--c', lineColor(name));
      b.append(sw, document.createTextNode(name)); td.appendChild(b); tr.appendChild(td);
      tr.onclick = (e) => { if (!e.target.closest('input')) toggleTerm(name); };
      tr.ondblclick = (e) => { if (!e.target.closest('input')) onlyTerm(name); };
      const on = el('td'), wt = el('td', 'num');
      if (x) {
        const chk = el('input'), num = el('input');
        chk.type = 'checkbox'; chk.checked = w !== 0; chk.disabled = !r.editable || x.weight === 0;
        chk.setAttribute('aria-label', `train with ${name}`);
        chk.onchange = () => { // ticked again, it comes back with the weight it had
          const was = L.rewWas = L.rewWas || {}, key = `${r.experiment}|${name}`;
          if (!chk.checked) was[key] = name in mine ? mine[name] : null;
          setReward(name, chk.checked ? (was[key] ?? null) : 0);
        };
        on.appendChild(chk);
        num.type = 'number'; num.value = w; num.disabled = !r.editable; num.setAttribute('aria-label', `weight of ${name}`);
        num.step = x.weight ? Number((Math.abs(x.weight) / 10).toPrecision(1)) : 0.1;
        num.title = `The stage's: ${x.weight}`;
        num.onchange = () => { // a prize stays a prize and a penalty a penalty
          const v = Math.abs(parseFloat(num.value));
          num.blur();
          setReward(name, isFinite(v) ? (x.weight < 0 ? -v || 0 : v) : null);
        };
        num.onblur = () => { if (L.rewStale) renderRewardTable(); };
        wt.appendChild(num);
      }
      tr.append(on, wt);
      const now = el('td', 'num', '—'); now.dataset.term = name; tr.appendChild(now);
      const sh = el('td');
      if (name !== 'total') {
        const bar = el('span', 'lab-rew-share'), fill = el('i');
        fill.dataset.share = name; fill.style.background = termColor(name); bar.appendChild(fill); sh.appendChild(bar);
      }
      tr.appendChild(sh);
      const params = Object.entries((x && x.params) || {}).map(([k, v]) => `${k}=${v}`).join(', ');
      const doc = el('td', 'doc', name === 'total' ? 'Everything added up' : x ? x.doc || '—' : 'Not part of this training');
      if (x) doc.title = `${x.doc || ''}${params ? ` [${params}]` : ''}`;
      tr.appendChild(doc);
      return tr;
    };
    const group = (title, rows) => {
      if (!rows.length) return;
      const g = el('tr', 'grp'), td = el('td', null, title); td.colSpan = 6; g.appendChild(td); tb.append(g, ...rows);
    };
    const by = (f) => terms.filter(f).sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).map((x) => row(x.name, x));
    tb.appendChild(row('total', null));
    group('Prizes: what it earns', by((x) => x.weight >= 0));
    group('Penalties: what it pays', by((x) => x.weight < 0));
    const own = new Set(terms.map((x) => x.name));
    group('In the charts, not in this training', [...(L.allTerms || [])].filter((t) => !own.has(t)).sort().map((t) => row(t, null)));
    box.appendChild(tb);
    L.rewAvg = {};
  }
  function updateRewardValues() {
    const f = L.frames[L.frames.length - 1];
    if (!f || !f.rew) return;
    root.querySelectorAll('#lab-rew-table td[data-term]').forEach((td) => { const t = td.dataset.term, v = t === 'total' ? Object.values(f.rew).reduce((s, x) => s + x, 0) : f.rew[t]; td.textContent = v == null ? '—' : fmt(v, 3); });
    const avg = L.rewAvg = L.rewAvg || {};
    let sum = 0;
    for (const k in f.rew) if (k !== 'total') { avg[k] = 0.9 * (avg[k] ?? Math.abs(f.rew[k])) + 0.1 * Math.abs(f.rew[k]); sum += avg[k]; }
    root.querySelectorAll('#lab-rew-table i[data-share]').forEach((i) => { const p = sum ? 100 * (avg[i.dataset.share] || 0) / sum : 0; i.style.width = `${p.toFixed(1)}%`; i.parentNode.title = `${p.toFixed(1)} % of everything earned and paid now`; });
  }

  // ---------- the control: what a joystick lesson feeds the robot ----------
  // What the lesson asks, while WATCH plays it: the sticks of the walking lessons, the points on the
  // figure around the robot. Stopped, only the lesson's rules stay.
  function renderControl(st) {
    const t = curTraining(), sec = root.querySelector('#lab-sec-ctl'), sc = curScene();
    const sticks = !!t && t.orchestration === 'control', playing = !!(t && sc && sc.id === t.id);
    const wt = st && st.walk_target, map = playing && !!(wt && wt.hands);
    sec.hidden = !(sticks || playing);
    root.querySelector('#lab-ctl-live').hidden = !playing;
    root.querySelector('#lab-ctl-map').hidden = !map;
    placeMap(map);
    if (sec.hidden) return;
    const rules = (sticks && L.rewFor && L.rewFor.experiment === t.id && L.rewFor.orders) || [], ul = root.querySelector('#lab-ctl-rules');
    root.querySelector('#lab-ctl-asks').hidden = !rules.length;
    if (ul.dataset.key !== rules.join('|')) { ul.dataset.key = rules.join('|'); ul.replaceChildren(...rules.map((x) => el('li', null, x))); }
    root.querySelector('#lab-ctl-sub').textContent = playing ? '— now' : '— WATCH shows it here, live';
    if (!playing) return;
    const c = st.controls, o = c && c.orders, rnd = wt && wt.random;
    root.querySelector('#lab-ctl-pad').style.display = sticks ? '' : 'none';
    if (sticks && c) drawPad(c.sticks, c.labels, o);
    const say = ([x, y]) => {
      if (Math.hypot(x, y) < 0.05) return 'released';
      const w = [], big = Math.max(Math.abs(x), Math.abs(y));
      if (Math.abs(x) > 0.35 * big) w.push(x > 0 ? 'forward' : 'back');
      if (Math.abs(y) > 0.35 * big) w.push(y > 0 ? 'left' : 'right');
      return `${w.join(' and ')} ${Math.round(100 * Math.min(1, Math.hypot(x, y)))} %`;
    };
    const now = root.querySelector('#lab-ctl-now'), lines = [];
    if (sticks && c) {
      c.sticks.forEach((v, i) => lines.push(`${c.labels[i]}: ${say(v)}`));
      if (c.height != null) lines.push(`height: ${fmt(c.height, 2)} m`);
      if (c.grip) lines.push(`hands closed: ${c.grip.map((g) => `${Math.round(100 * g)} %`).join(' / ')}`);
    } else if (wt && wt.hands) {
      wt.hands.forEach((p, h) => lines.push(`${h ? 'right' : 'left'} hand: ${p ? `${fmt(Math.hypot(p.x, p.y), 2)} m away, ${Math.round(100 * (p.z || 0))} cm high` : 'no point'}`));
    }
    now.replaceChildren(...lines.map((x) => el('div', null, x)));
    const at = o ? [o.elapsed_s, o.order_s] : rnd ? [rnd.elapsed_s, rnd.order_s] : null;
    root.querySelector('#lab-ctl-fill').style.width = at && at[1] ? `${Math.min(100, 100 * at[0] / at[1])}%` : '0';
    root.querySelector('#lab-ctl-order').textContent = o
      ? `Order ${o.n}: ${fmt(o.elapsed_s, 1)} of ${fmt(o.order_s, 1)} s${o.pushes ? ` · ${o.pushes} push${o.pushes > 1 ? 'es' : ''}, the last ${fmt(Math.hypot(...o.push_xy), 2)} m/s, ${fmt(o.push_s, 1)} s ago` : ''}`
      : rnd ? document.getElementById('random-info').textContent : '';
  }
  // One pair of drawings (app.js draws them): here while watching, otherwise in Operation's Command.
  const mapEl = document.getElementById('sticks-view'), mapHome = mapEl && mapEl.parentElement;
  function placeMap(here) {
    if (!mapEl) return;
    const to = here ? root.querySelector('#lab-ctl-map') : mapHome;
    if (mapEl.parentElement !== to) to.prepend(mapEl);
  }
  const SVGNS = 'http://www.w3.org/2000/svg';
  function drawPad(sticks, labels, o) {
    const svg = root.querySelector('#lab-ctl-pad'), R = 42, at = [[95, 82], [245, 82]];
    const mk = (tag, attrs, text) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; return e; };
    const ink = css('--ink'), mut = css('--muted'), acc = css('--accent'), out = [];
    out.push(mk('path', { d: 'M70 14 H270 C318 14 334 60 334 112 C334 150 306 164 284 144 L262 132 H78 L56 144 C34 164 6 150 6 112 C6 60 22 14 70 14 Z', fill: css('--bg'), stroke: css('--line'), 'stroke-width': 2 }));
    sticks.forEach(([x, y], i) => {
      const [cx, cy] = at[i], px = cx - y * R * 0.62, py = cy - x * R * 0.62, live = Math.hypot(x, y) >= 0.05;
      out.push(mk('circle', { cx, cy, r: R, fill: 'none', stroke: mut, 'stroke-width': 1.5 }));
      for (const [dx, dy, hit] of [[0, -1, x > 0.15], [0, 1, x < -0.15], [-1, 0, y > 0.15], [1, 0, y < -0.15]]) { // an arrow lights up on the side it is pushed to
        const ax = cx + dx * (R - 7), ay = cy + dy * (R - 7);
        out.push(mk('path', { d: `M${ax + dx * 5} ${ay + dy * 5} L${ax - dy * 5 - dx * 3} ${ay - dx * 5 - dy * 3} L${ax + dy * 5 - dx * 3} ${ay + dx * 5 - dy * 3} Z`, fill: hit ? acc : mut, opacity: hit ? 1 : 0.35 }));
      }
      if (live) out.push(mk('line', { x1: cx, y1: cy, x2: px, y2: py, stroke: acc, 'stroke-width': 5, 'stroke-linecap': 'round' }));
      out.push(mk('circle', { cx: px, cy: py, r: 15, fill: live ? acc : css('--panel') || css('--bg'), stroke: ink, 'stroke-width': 1.5 }));
      out.push(mk('text', { x: cx, y: cy + R + 13, 'text-anchor': 'middle', 'font-size': 11, fill: mut }, labels[i]));
    });
    if (o && o.push_xy && o.push_s != null && o.push_s < 1) { // a push: where it sends the robot
      const [vx, vy] = o.push_xy, n = Math.hypot(vx, vy) || 1, dx = -vy / n, dy = -vx / n, cx = 170, cy = 82;
      out.push(mk('path', { d: `M${cx - dx * 18} ${cy - dy * 18} L${cx + dx * 12} ${cy + dy * 12} M${cx + dx * 18} ${cy + dy * 18} l${-dx * 9 - dy * 6} ${-dy * 9 + dx * 6} M${cx + dx * 18} ${cy + dy * 18} l${-dx * 9 + dy * 6} ${-dy * 9 - dx * 6}`, stroke: '#ff5a5a', 'stroke-width': 4, 'stroke-linecap': 'round', fill: 'none', opacity: 1 - o.push_s }));
      out.push(mk('text', { x: cx, y: 46, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: '#ff5a5a' }, 'push'));
    }
    svg.replaceChildren(...out);
  }

  // ---------- neuron order: by the body, as stored, or by live activity ----------
  function computeActivityOrder() {
    L.actOrder = {};
    if (!L.info) return;
    const sizes = L.info.sizes;
    const [a, b] = stripWindow();
    const fr = L.frames.filter((f) => f.t >= a && f.t <= b && f.L);
    for (let li = 0; li < sizes.length - 1; li++) {
      const n = sizes[li];
      const valid = fr.filter((f) => f.L[li] && f.L[li].q.length === n);
      if (valid.length < 5) continue;
      const s1 = new Float64Array(n), s2 = new Float64Array(n);
      for (const f of valid) { const { q, s } = f.L[li]; const k = s / 127; for (let j = 0; j < n; j++) { const v = q[j] * k; s1[j] += v; s2[j] += v * v; } }
      const sd = Array.from({ length: n }, (_, j) => Math.sqrt(Math.max(0, s2[j] / valid.length - (s1[j] / valid.length) ** 2)));
      L.actOrder[li] = Array.from({ length: n }, (_, j) => j).sort((x, y) => sd[y] - sd[x]);
    }
  }
  function setOrder(mode, byUser) {
    L.order = mode;
    root.querySelector('#lab-order').value = mode;
    if (mode === 'activity') computeActivityOrder();
    sizeNet();
    drawStrip();
  }

  // ---------- one joint, picked in the network ----------
  function selectJoint(j) {
    const e = j != null && L.pup && L.pup.list.find((p) => p.joint === j);
    L.sel = new Set(e ? Puppet.keysOf(e) : []); L.selName = e ? sided(e) : ''; L.edgeRef = {};
    setJoint(j); drawStrip();
  }
  function setJoint(j) {
    L.selJoint = j;
    L.netDirty = true;
    call('lab_select_joint', { joint: j }).then((r) => { L.jointState = j == null ? null : r; drawJointCan(); }).catch(() => {});
    drawJointCan();
  }
  // The joint picked here, told again to a server that may not know it (a new one, or the tab reopened).
  function pushJoint() {
    if (typeof ws === 'undefined' || !ws || ws.readyState !== WebSocket.OPEN) return;
    call('lab_select_joint', { joint: L.selJoint }).then((r) => { L.jointState = L.selJoint == null ? null : r; drawJointCan(); }).catch(() => {});
  }
  function drawJointCan() {
    root.querySelector('#lab-sec-joint').hidden = L.selJoint == null;
    const cv = root.querySelector('#lab-joint-can');
    const c = cv.getContext('2d');
    c.clearRect(0, 0, cv.width, cv.height);
    const st = L.jointState;
    const nameEl = root.querySelector('#lab-joint-name'), vals = root.querySelector('#lab-joint-vals');
    if (L.selJoint == null || !st || st.name == null) {
      if (L.selJoint == null) { nameEl.textContent = 'No joint selected'; }
      c.strokeStyle = css('--line'); c.strokeRect(25, 20, 40, 80);
      return;
    }
    const anta = st.antagonist && st.agonist != null;
    const green = anta ? st.agonist / Math.max(1e-6, st.agonist + st.antagonist_act) : Math.min(1, Math.max(0, st.pos_frac ?? 0.5));
    // an extruded pie seen from slightly above: green wedge = agonist share, red = antagonist,
    // a white ribbon on the two cuts (same geometry as the can on the robot)
    const cx = 45, rx = 34, ry = 12, top = 26, bot = 92, ga = 2 * Math.PI * green, a0 = Math.PI / 2;
    const col = (t) => {
      const u = ((t - a0) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
      return u < ga ? '#3cc85a' : '#e1403a';
    };
    const shade = (hex, k) => {
      const n = parseInt(hex.slice(1), 16);
      const f = (v) => Math.round(v * k);
      return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`;
    };
    const N = 72;
    for (let i = 0; i < N; i++) {  // front half of the wall, darker toward the edges
      const t0 = (i / N) * Math.PI, t1 = ((i + 1) / N) * Math.PI, tm = (t0 + t1) / 2;
      const xa = cx + rx * Math.cos(t0), xb = cx + rx * Math.cos(t1);
      c.fillStyle = shade(col(tm), 0.55 + 0.35 * Math.sin(tm));
      c.beginPath();
      c.moveTo(xa, top + ry * Math.sin(t0)); c.lineTo(xb, top + ry * Math.sin(t1));
      c.lineTo(xb, bot + ry * Math.sin(t1)); c.lineTo(xa, bot + ry * Math.sin(t0));
      c.closePath(); c.fill();
    }
    const wedge = (s0, s1, color) => {
      c.fillStyle = color; c.beginPath(); c.moveTo(cx, top);
      c.ellipse(cx, top, rx, ry, 0, s0, s1); c.closePath(); c.fill();
    };
    if (green > 0.001) wedge(a0, a0 + ga, '#3cc85a');
    if (green < 0.999) wedge(a0 + ga, a0 + 2 * Math.PI, '#e1403a');
    c.strokeStyle = '#f5f5f5'; c.lineWidth = 2.5;
    if (green > 0.001 && green < 0.999) {
      for (const t of [a0, a0 + ga]) {
        const ex = cx + rx * Math.cos(t), ey = top + ry * Math.sin(t);
        c.beginPath(); c.moveTo(cx, top); c.lineTo(ex, ey);
        if (Math.sin(t) > 0) c.lineTo(ex, bot + ry * Math.sin(t));  // the ribbon shows on the wall
        c.stroke();
      }
    }
    c.strokeStyle = css('--ink'); c.lineWidth = 1.2;
    c.beginPath(); c.ellipse(cx, top, rx, ry, 0, 0, 2 * Math.PI); c.stroke();
    c.beginPath(); c.ellipse(cx, bot, rx, ry, 0, 0, Math.PI); c.stroke();
    c.beginPath(); c.moveTo(cx - rx, top); c.lineTo(cx - rx, bot); c.moveTo(cx + rx, top); c.lineTo(cx + rx, bot); c.stroke();
    c.fillStyle = css('--ink'); c.font = '600 12px -apple-system, sans-serif'; c.textAlign = 'center';
    c.fillText(`${Math.round(100 * green)}% green`, cx, bot + ry + 14);
    c.textAlign = 'start';
    nameEl.textContent = `${st.name}  ·  joint ${st.index}`;
    const pos = st.pos != null ? `position ${fmt(st.pos, 3)} rad = ${Math.round(100 * st.pos_frac)} % of its range [${fmt(st.lower, 2)}, ${fmt(st.upper, 2)}]` : '';
    vals.textContent = anta
      ? `agonist ${fmt(st.agonist, 2)} (green, toward the upper limit) · antagonist ${fmt(st.antagonist_act, 2)} (red, toward the lower) · co-contraction ${fmt(st.agonist + st.antagonist_act, 2)} · ${pos}`
      : `one motor: the can shows where the joint sits in its range (green = toward the upper limit) · ${pos}`;
  }

  // ---------- 5. training ----------
  function loadTraining() {
    const name = L.name;
    call('policy_info', { name }).catch(() => null).then((info) => {
      if (name !== L.name) return;
      L.rewSeries = ((info && info.metrics && info.metrics.series) || []).filter((p) => Object.keys(p).some((k) => k.startsWith('rew_')));
      drawRewTrain(); noteTerms(trainTerms());
    });
  }

  // The same terms, colours and chooser as the live chart, over the iterations of the run that made
  // the selected policy.
  const trainTerms = () => (L.rewSeries && L.rewSeries.length ? Object.keys(L.rewSeries[L.rewSeries.length - 1]).filter((k) => k.startsWith('rew_')).map((k) => k.slice(4)) : []);
  function drawRewTrain(at) {
    const cv = root.querySelector('#lab-rewtrain'), sub = root.querySelector('#lab-rt-sub'), read = root.querySelector('#lab-rt-read');
    if (!L.open || !cv.clientWidth) return;
    read.hidden = (L.rewSeries || []).length >= 2;
    const ser = L.rewSeries || [], g = chartGeom(cv), { ctx } = g;
    ctx.clearRect(0, 0, g.w, g.h);
    sub.textContent = ser.length ? `— how each term evolved in the run that made ${Lineage.title(L.name)}, average of all its robots` : '';
    if (ser.length < 2) { read.textContent = `No reward curves on record for ${Lineage.title(L.name)} (a copy of a tutor and a mix have none).`; return; }
    const terms = trainTerms(), tot = (p) => terms.reduce((a, t) => a + (p[`rew_${t}`] || 0), 0);
    const lines = terms.filter((t) => !L.hiddenTerms.has(t)).map((t) => ({ t, get: (p) => p[`rew_${t}`] || 0, color: termColor(t), w: 1.2 }));
    if (!L.hiddenTerms.has('total')) lines.push({ t: 'total', get: tot, color: css('--ink'), w: 2.2 });
    let lo = 0, hi = 0;
    for (const p of ser) for (const l of lines) { const v = l.get(p); lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (hi - lo < 1e-9) hi = lo + 1;
    const ga = { ...g, y1: g.y1 - 18 }, ys = yScale(ga, lo, hi);
    const i0 = ser[0].iteration, i1 = ser[ser.length - 1].iteration, X = (i) => ga.x0 + (i - i0) / Math.max(1, i1 - i0) * (ga.x1 - ga.x0);
    ctx.strokeStyle = css('--line'); ctx.lineWidth = 1; ctx.strokeRect(ga.x0, ga.y0, ga.x1 - ga.x0, ga.y1 - ga.y0);
    ctx.strokeStyle = css('--muted'); ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(ga.x0, ys.y(0)); ctx.lineTo(ga.x1, ys.y(0)); ctx.stroke(); ctx.setLineDash([]);
    for (const l of lines) {
      ctx.strokeStyle = l.color; ctx.lineWidth = l.w; ctx.beginPath();
      ser.forEach((p, i) => (i ? ctx.lineTo(X(p.iteration), ys.y(l.get(p))) : ctx.moveTo(X(p.iteration), ys.y(l.get(p)))));
      ctx.stroke();
    }
    drawYTicks(ga, ys, 2);
    ctx.fillStyle = css('--muted'); ctx.font = '10px -apple-system, sans-serif';
    ctx.fillText('Training', 8, ga.y0 + 12); ctx.fillText('average per term', 8, ga.y0 + 25);
    ctx.textAlign = 'center';
    for (let k = 0; k <= 4; k++) { const i = Math.round(i0 + k / 4 * (i1 - i0)); ctx.fillText(k === 4 ? `iteration ${i}` : i, X(i) - (k === 4 ? 22 : 0), ga.y1 + 13); }
    ctx.textAlign = 'start';
    const p = at == null ? ser[ser.length - 1] : ser.reduce((b, q) => (Math.abs(X(q.iteration) - at) < Math.abs(X(b.iteration) - at) ? q : b));
    if (at != null) { ctx.strokeStyle = css('--accent2'); ctx.beginPath(); ctx.moveTo(X(p.iteration), ga.y0); ctx.lineTo(X(p.iteration), ga.y1); ctx.stroke(); }
    else endLabels(ga, lines.map((l) => ({ t: l.t, v: l.get(p) })), ys, ga.x1);
    read.textContent = '';
    return [p.iteration, lines.map((l) => [l.t, l.get(p)])];
  }
  {
    const cv = root.querySelector('#lab-rewtrain');
    cv.addEventListener('mousemove', (e) => { const at = drawRewTrain(e.clientX - cv.getBoundingClientRect().left); chartTip(e, at ? `iteration ${at[0]}` : '', at && at[1]); });
    cv.addEventListener('mouseleave', () => { drawRewTrain(); chartTip(); });
  }

  // ---------- wiring ----------
  tabs.forEach((b) => b.addEventListener('click', () => {
    if (b.dataset.tab !== 'train' && L.open) stopAll(); // leaving the trainings: their scene does not follow
    showTab(b.dataset.tab);
  }));
  root.querySelector('#lab-toggle-info').onclick = () => setInfo(!infoShown());
  document.getElementById('policy-info-close')?.addEventListener('click', () => setTimeout(syncInfoBtn, 0));
  root.querySelector('#lab-training').onchange = (e) => {
    L.trId = e.target.value; L.treeTask = null;
    lsSet(LS_TRAINING, L.trId);
    if (curScene()) stopStill().catch(() => {}); else stopAll(); // what was playing stops, and the robot with it
    renderTraining();
  };
  root.querySelector('#lab-explain').onclick = () => {
    const pop = root.querySelector('#lab-explain-pop');
    pop.hidden = !pop.hidden;
    if (!pop.hidden) renderExplanation();
  };
  document.addEventListener('mousedown', (e) => {
    const pop = root.querySelector('#lab-explain-pop');
    if (!pop.hidden && !pop.contains(e.target) && e.target.id !== 'lab-explain') pop.hidden = true;
  });
  L.treeFolded = lsGet(LS_TREE) === 'folded';
  root.querySelector('#lab-tree-fold').onclick = () => {
    L.treeFolded = !L.treeFolded;
    lsSet(LS_TREE, L.treeFolded ? 'folded' : 'open');
    if (curStatus()) renderBrain(curStatus());
  };
  root.querySelector('#lab-order').onchange = (e) => setOrder(e.target.value, true);
  root.querySelector('#lab-resort').onclick = () => setOrder('activity', true);
  root.querySelector('#lab-joint-clear').onclick = () => selectJoint(null);
  bindSplit();
  // The lab's width changes with the splitter and the dock: redraw what is sized in pixels.
  if (window.ResizeObserver) {
    let lastW = 0;
    new ResizeObserver(() => {
      if (!L.open || Math.abs(root.clientWidth - lastW) < 4) return;
      lastW = root.clientWidth;
      drawStrip(); drawRewTrain(); L.netDirty = true;
    }).observe(root);
  }
  root.querySelector('#lab-live').onclick = () => {
    if (L.live) { const [a, b] = stripWindow(); L.live = false; L.t0 = a; L.t1 = b; } else { L.live = true; }
    drawStrip();
  };
  root.querySelector('#lab-reset').onclick = () => { L.live = true; drawStrip(); };
  root.querySelector('#lab-clear-cursor').onclick = () => { L.cursorT = null; L.netDirty = true; placeCursor(); };
  root.querySelectorAll('[data-span]').forEach((b) => b.addEventListener('click', () => {
    L.span = +b.dataset.span;
    root.querySelectorAll('[data-span]').forEach((x) => x.classList.toggle('on', x === b));
    if (!L.live) { const c = (L.t0 + L.t1) / 2; L.t0 = c - L.span / 2; L.t1 = c + L.span / 2; }
    drawStrip();
  }));
  root.querySelector('#lab-topk').oninput = (e) => { L.topK = +e.target.value; root.querySelector('#lab-topk-v').textContent = L.topK; L.netDirty = true; };
  root.querySelector('#lab-watch').onclick = toggleWatch;
  root.querySelector('#lab-train').onclick = toggleTrain;
  L.xmode = 'pulse';
  root.querySelectorAll('[data-xmode]').forEach((b) => {
    b.onclick = () => {
      L.xmode = b.dataset.xmode;
      root.querySelectorAll('[data-xmode]').forEach((x) => x.classList.toggle('on', x === b));
      drawStrip();
    };
  });
  window.addEventListener('resize', () => { if (L.open) { placeGrips(); drawStrip(); drawRewTrain(); L.netDirty = true; } });
  bindNetHover();
  bindNetClick();
  bindWires();
  bindPuppetGrip();
  {
    // Two folds, remembered: the network small (its layers only), and every neuron over time.
    const net = root.querySelector('#lab-net-fold'), lay = root.querySelector('#lab-layers');
    const say = () => {
      net.textContent = L.netSmall ? 'full size' : 'small'; net.setAttribute('aria-expanded', String(!L.netSmall));
      lay.textContent = `${L.layersOn ? '▾ Hide' : '▸ Show'} every neuron over time`; lay.setAttribute('aria-expanded', String(!!L.layersOn));
      root.querySelector('#lab-sec-net').classList.toggle('small', !!L.netSmall);
    };
    L.netSmall = lsGet(LS_NET) === 'small'; L.layersOn = lsGet(LS_LAYERS) === '1';
    say(); sizeNet();
    net.onclick = () => { L.netSmall = !L.netSmall; lsSet(LS_NET, L.netSmall ? 'small' : 'full'); say(); sizeNet(); };
    lay.onclick = () => { L.layersOn = !L.layersOn; lsSet(LS_LAYERS, L.layersOn ? '1' : '0'); say(); buildStrip(); };
  }
  root.querySelector('#lab-rew-reset').onclick = () => { const all = rewStore(); delete all[(curTraining() || {}).id]; lsSet(LS_REWARDS, JSON.stringify(all)); renderRewardTable(); renderTrain(); };
  {
    const w = lsGet(LS_SPLIT);
    if (w) document.body.style.setProperty('--side-w', `${w}%`);
    showTab(lsGet(LS_TAB) === 'train' ? 'train' : 'op');
  }
})();
