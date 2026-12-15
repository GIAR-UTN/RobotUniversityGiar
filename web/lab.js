// Neuro lab — the policy's neurons, live (docs/neuro_lab_plan.md).
//
// The Training tab of the side panel (the robot stays on the left, always visible). A
// policy's ⚙ opens it on that policy. It follows the policy that drives the robot.
// The panel's rules (José, 2026-12-12):
//   1. charts never move: fixed places, fixed heights;
//   2. clear scales: units, ticks, colour legends with numbers;
//   3. same start: every time chart shares the left margin and the window;
//   4. zoom by dragging across a chart, "Reset" goes back to live;
//   5. one cursor bar crossing every time chart, with its readout.
// Talks to ControlService only through call() (app.js): lab_poll, lab_info,
// lab_weights, lab_experiment_* (definition, start, stop), lab_robot_image. No hand-made
// stimuli: every force comes from the experiment's protocol, the page only shows it.

(() => {
  const ML = 150;   // left margin of every time chart (px): the same start for all
  const MR = 64;    // right margin (colour legend / scale)
  const KEEP_S = 60; // seconds of frames kept in the page
  const PART_COLORS = {
    left_hand: '#4f9dff', right_hand: '#ff7a3d', left_foot: '#7fcf4a', right_foot: '#c77dff',
    pelvis: '#e8c23a', integration: '#8e9aa6', quiet: '#3b4752', manual: '#bbbbbb',
  };
  const REWARD_PALETTE = ['#4fd1c1', '#ff7a3d', '#4f9dff', '#e8c23a', '#c77dff', '#7fcf4a', '#ff5d8f',
    '#9be7ff', '#ffb17a', '#a0a8ff', '#d7f37b', '#ff9de2', '#6fe3a1', '#f0c987', '#8fb8ff', '#ffd1dc'];

  const L = {
    open: false, name: null, info: null, weights: null, frames: [], since: 0, dt: 0.02,
    live: true, span: 20, t0: null, t1: null, cursorT: null, pollTimer: null, polling: false,
    result: null, resultMeta: null, byModules: false, hiddenTerms: new Set(['__none__']), termColors: {},
    rowScale: {}, check: null, experiment: null, topK: 40, anim: null, netDirty: true, lastNetKey: '',
    netEdges: [], strip: null, drag: null, perf: {}, def: null,
    trainings: null, trId: null, pupH: 300, focus: null, runs: null, order: 'body', orderUser: false,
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
  function layerHeight(i, n) { return i === 0 ? 130 : (i === n - 1 ? 100 : 110); }

  // ---------- side panel: Operation | Training tabs ----------
  // José, 2026-12-12: the robot is always visible on the left; on the right, a panel of about
  // half the screen with two tabs. Operation = the controls (#panel). Training = this lab. The
  // Training tab always shows the policy that is driving; picking another one switches to it, and
  // every chart keeps its place so the two can be compared.
  const LS_TAB = 'giar.side.tab.v1', LS_SPLIT = 'giar.side.width.v1', LS_TREE = 'giar.lab.tree.v1', LS_TRAINING = 'giar.lab.training.v1', LS_PUPPET = 'giar.lab.puppet.v1';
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
    if (t === 'train') startLab(); else stopLab();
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
      setTimeout(() => { if (L.open) { drawStrip(); drawSchedule(); L.netDirty = true; } }, 50);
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
    syncActive(true);
    if (!L.pollTimer) L.pollTimer = setInterval(poll, 100);
    if (!L.trainTimer) L.trainTimer = setInterval(pollTrain, 3000);
    if (!L.anim) L.anim = requestAnimationFrame(animate);
  }
  function stopLab() {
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
    if (name && st && st.active !== name) call('request_switch', { name }).catch(() => {});
  }
  function closeLab() { showTab('op'); }

  // Follow the driving policy: a switch (from here, Operation, a ladder's live cut) reloads what
  // belongs to the policy -- info, weights, training curves, modules -- without moving a chart.
  function syncActive(force) {
    if (!L.open) return;
    const st = curStatus();
    if (!st) return;
    renderBrain(st);
    renderRunNow(st);
    syncScene(st);
    const name = st.active;
    if (!name || name === 'damping' || (name === L.name && !force)) return;
    L.name = name;
    note('');
    renderTrain();
    L.weights = null; L.actOrder = {}; L.netDirty = true;
    loadInfo();
    loadTraining();
    loadRewardTerms();
    autoModules();
  }

  // The page's first state (app.js sayHello): fill the Training combo from it.
  window.labHello = (h) => loadExperiments(h.experiments);
  // A new server process (relaunch): frame numbers restart, the policy may differ.
  window.labReset = () => {
    L.epoch = (L.epoch || 0) + 1; L.polling = false; // an answer the old process never sent must not block the polling
    L.since = 0; L.frames = []; L.name = null; L.sceneKey = null; L.families = null; L.famKey = null; L.netEdges = []; L.cursorT = null;
    if (L.open) syncActive(true); };

  // The scene playing is the server's (status.scene): the combo shows it and WATCH reads it, so a
  // reload or a second page sees the same thing.
  const curScene = () => ((curStatus() || {}).scene) || null;
  function syncScene(st) {
    const sc = st.scene || null;
    const key = sc ? `${sc.id}|${sc.started}` : '';
    if (key === L.sceneKey) return;
    L.sceneKey = key;
    // Somebody else (another page, the MCP) started a scene: show it. Never right after a choice
    // made here: the status is a moment behind and would undo it.
    if (sc && L.trainings && sc.id !== L.trId && performance.now() - (L.trChosenAt || -1e9) > 4000 && L.trainings.some((t) => t.id === sc.id)) {
      L.trId = sc.id; renderTraining();
    } else renderWatch();
  }

  window.openLab = openLab;
  window.labSelectJoint = (j) => selectJoint(j);
  window.closeLab = closeLab;

  function loadInfo() {
    const name = L.name;
    call('lab_info', { name }).then((info) => {
      if (name !== L.name) return;
      const sameNet = L.info && L.info.sizes.join() === info.sizes.join();
      L.info = info;
      L.dt = info.dt || 0.02;
      renderSummary();
      if (!sameNet || !L.strip) buildStrip(); else drawStrip();
      drawSchedule();
      if (L.result) applyResult(L.result, L.resultMeta, true);
      if (info.available) {
        call('lab_weights', { name }).then((w) => { if (name !== L.name) return; L.weights = decodeWeights(w); L.netDirty = true; renderHistograms(); });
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
    L.polling = true;
    const epoch = L.epoch;
    call('lab_poll', { since: L.since }).then((r) => {
      if (epoch !== L.epoch) return;
      L.polling = false;
      L.dt = r.dt || L.dt;
      L.check = r.check;
      if (r.frames.length) {
        for (const f of r.frames) {
          f.L = f.layers ? f.layers.map(([b, s]) => ({ q: b64i8(b), s })) : null;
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
      updateExperiment(r.experiment);
      drawBody();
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
  function buildStrip() {
    const wrap = root.querySelector('#lab-strip-charts');
    wrap.innerHTML = '';
    const charts = [
      { id: 'rew', title: 'Rewards per term', unit: 'per step', h: 170 },
      { id: 'stim', title: 'Stimulus', unit: 'N', h: 70 },
    ];
    const sizes = (L.info && L.info.sizes) || [];
    sizes.forEach((n, i) => charts.push({ id: `L${i}`, layer: i, title: layerName(i, sizes.length), unit: `${n} neurons`, h: layerHeight(i, sizes.length) }));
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
    }
    const cursor = el('div', 'lab-cursor');
    cursor.hidden = true;
    cursor.appendChild(el('div', 'lab-cursor-grip'));
    wrap.appendChild(cursor);
    const sel = el('div', 'lab-select');
    sel.hidden = true;
    wrap.appendChild(sel);
    bindStripMouse(wrap, cursor, sel);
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
    L.perf.charts = {};
    for (const c of L.strip) {
      const tc = performance.now();
      const g = chartGeom(c.canvas);
      L.perf.charts[c.id + '_geom'] = Math.round(performance.now() - tc);
      if (c.id === 'axis') { drawAxis(g, a, b); continue; }
      drawFrameChrome(g, c, a, b);
      if (c.id === 'stim') drawStim(g, fr, a, b);
      else if (c.id === 'rew') drawRewards(g, fr, a, b);
      else drawLayer(g, c, fr, a, b);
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

  function drawStim(g, fr, a, b) {
    const { ctx } = g;
    let maxF = 10;
    const parts = new Set();
    for (const f of fr) if (f.stim) for (const [p, v] of Object.entries(f.stim.f)) { parts.add(p); maxF = Math.max(maxF, Math.hypot(...v)); }
    const ys = yScale(g, -maxF, maxF);
    // shaded bands where a stimulus is on, with its label at the onset
    ctx.font = '10px -apple-system, sans-serif';
    let onset = null;
    for (let i = 0; i <= fr.length; i++) {
      const on = i < fr.length && fr[i].stim;
      if (on && onset === null) onset = i;
      if (!on && onset !== null) {
        const x = Math.max(g.x0, xOf(g, a, b, fr[onset].t)), x2 = Math.min(g.x1, xOf(g, a, b, fr[i - 1].t));
        ctx.fillStyle = 'rgba(232,194,58,.12)';
        ctx.fillRect(x, g.y0, Math.max(1, x2 - x), g.y1 - g.y0);
        ctx.fillStyle = css('--ink');
        ctx.fillText(fr[onset].stim.label, x + 3, g.y0 + 11);
        onset = null;
      }
    }
    ctx.strokeStyle = css('--line');
    ctx.beginPath(); ctx.moveTo(g.x0, ys.y(0)); ctx.lineTo(g.x1, ys.y(0)); ctx.stroke();
    for (const p of parts) {
      ctx.strokeStyle = PART_COLORS[p] || '#aaa';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      let pen = false;
      for (const f of fr) {
        const v = f.stim && f.stim.f[p];
        if (!v) { pen = false; continue; }
        const k = v.reduce((m, x, i) => (Math.abs(x) > Math.abs(v[m]) ? i : m), 0);
        const val = Math.sign(v[k]) * Math.hypot(...v);
        const x = xOf(g, a, b, f.t), y = ys.y(val);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
    }
    drawYTicks(g, ys, 0);
  }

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
    renderRewardLegend([...terms].sort());
  }

  function renderRewardLegend(terms) {
    const box = root.querySelector('#lab-rew-legend');
    const key = terms.join('|') + [...L.hiddenTerms].join('|');
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.innerHTML = '';
    for (const t of ['total', ...terms]) {
      const lab = el('label', 'lab-chip');
      const chk = el('input');
      chk.type = 'checkbox';
      chk.checked = !L.hiddenTerms.has(t);
      chk.onchange = () => { if (chk.checked) L.hiddenTerms.delete(t); else L.hiddenTerms.add(t); drawStrip(); };
      const sw = el('span', 'lab-swatch');
      sw.style.background = t === 'total' ? css('--ink') : termColor(t);
      lab.append(chk, sw, document.createTextNode(t));
      box.appendChild(lab);
    }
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
    if (L.pupInfo !== L.info) { L.pupInfo = L.info; L.pup = L.info && L.info.available ? Puppet.build(L.info) : null; sizeNet(); }
    return L.pup;
  }
  function netOrder(li, n) {
    if (!byBody()) return layerOrder(li, n);
    return li === 0 ? L.pup.inOrder : li === L.info.sizes.length - 1 ? L.pup.outOrder : null;
  }
  function layerOrder(li, n) {
    if (!L.info || li === L.info.sizes.length - 1) return null;
    if (L.order === 'modules' && L.resultOk && L.result.layers[li] && L.result.layers[li].order.length === n) return L.result.layers[li].order;
    if (L.order === 'activity' && L.actOrder[li] && L.actOrder[li].length === n) return L.actOrder[li];
    return null;
  }
  const byModules = () => L.order === 'modules' && L.resultOk;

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
    // colour scale: hidden/output layers share one scale (median of the per-frame maxima);
    // the sensor layer uses one scale per row (each sensor on its own range).
    let rowScale = null, scale = 1;
    if (li === 0) {
      rowScale = new Float32Array(n);
      for (const f of valid) { const { q, s } = f.L[li]; const k = s / 127; for (let j = 0; j < n; j++) { const v = Math.abs(q[j] * k); if (v > rowScale[j]) rowScale[j] = v; } }
      for (let j = 0; j < n; j++) rowScale[j] = rowScale[j] || 1; // each sensor's max |value| in the window
      L.rowScale[li] = rowScale;
    } else {
      const ss = valid.map((f) => f.L[li].s).sort((x, y) => x - y);
      scale = ss[Math.floor(ss.length * 0.5)] || 1;
      L.rowScale[li] = null;
    }
    L[`scale${li}`] = scale;
    const cols = Math.min(pw, Math.max(1, Math.round((b - a) / L.dt)));
    const img = new ImageData(cols, n);
    const order = layerOrder(li, n);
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
    // module bands at the left edge when ordered by modules
    if (order && byModules()) drawModuleBand(ctx, li, n, g.x0 - 7, g.y0, g.y1);
    // input term bands (names) for the sensor layer
    if (li === 0 && L.info.arch && L.info.arch.inputs && !order) drawTermBands(ctx, n, g);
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
    if (rowScale) { ctx.fillText('each row', 8, g.y0 + 42); ctx.fillText('its own range', 8, g.y0 + 54); }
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

  function drawModuleBand(ctx, li, n, x, y0, y1) {
    const labels = L.result.layers[li].labels, order = L.result.layers[li].order;
    for (let r = 0; r < n; r++) {
      ctx.fillStyle = PART_COLORS[labels[order[r]]] || '#777';
      ctx.fillRect(x, y0 + r / n * (y1 - y0), 6, Math.max(1, (y1 - y0) / n));
    }
  }

  // ---- cursor, zoom ----
  function tAtX(x) {
    const cv = L.strip[0].canvas;
    const [a, b] = stripWindow();
    const w = cv.clientWidth;
    return a + (x - ML) / (w - MR - ML) * (b - a);
  }

  function placeCursor() {
    const wrap = root.querySelector('#lab-strip-charts');
    const cur = wrap.querySelector('.lab-cursor');
    const read = root.querySelector('#lab-cursor-read');
    if (L.cursorT == null) { cur.hidden = true; read.textContent = 'Click a chart: cursor · drag across a chart: see that portion · double-click: reset · ✛ bottom right: drag down for height, sideways to zoom in time'; return; }
    const [a, b] = stripWindow();
    const w = L.strip[0].canvas.clientWidth;
    const x = ML + (L.cursorT - a) / (b - a) * (w - MR - ML);
    cur.hidden = x < ML || x > w - MR;
    cur.style.left = `${x}px`;
    const f = frameAt(L.cursorT);
    let since = null, lasted = null;
    if (f) {
      const i = L.frames.indexOf(f);
      let j = i;
      while (j >= 0 && !L.frames[j].stim) j--;
      if (j >= 0) {
        let s = j;
        while (s > 0 && L.frames[s - 1].stim) s--;
        since = L.cursorT - L.frames[s].t;
        if (j < i) lasted = L.frames[j].t - L.frames[s].t;
      }
    }
    read.innerHTML = '';
    read.append(
      el('b', null, `t = ${fmt(L.cursorT, 2)} s`),
      document.createTextNode(`  ·  episode ${f ? fmt(f.ep, 2) : '—'} s`),
      document.createTextNode(`  ·  since the last stimulus began ${since == null ? '—' : fmt(since, 2) + ' s'}`),
      document.createTextNode(lasted == null ? '' : `  ·  that stimulus lasted ${fmt(lasted, 2)} s`),
    );
  }

  function frameAt(t) {
    if (!L.frames.length) return null;
    let i = lowerBound(t);
    if (i >= L.frames.length) i = L.frames.length - 1;
    if (i > 0 && Math.abs(L.frames[i - 1].t - t) < Math.abs(L.frames[i].t - t)) i--;
    return L.frames[i];
  }

  function bindStripMouse(wrap, cursor, sel) {
    const xIn = (e) => e.clientX - wrap.getBoundingClientRect().left;
    cursor.addEventListener('mousedown', (e) => { e.stopPropagation(); e.preventDefault(); L.drag = { kind: 'cursor' }; });
    wrap.addEventListener('mousedown', (e) => {
      const x = xIn(e);
      if (x < ML) return;
      e.preventDefault();
      L.drag = { kind: 'maybe', x0: x };
    });
    window.addEventListener('mousemove', (e) => {
      if (!L.drag || !L.open) return;
      const x = xIn(e);
      if (L.drag.kind === 'cursor') { L.cursorT = tAtX(x); L.netDirty = true; placeCursor(); return; }
      if (Math.abs(x - L.drag.x0) > 5) {
        L.drag.kind = 'zoom';
        sel.hidden = false;
        sel.style.left = `${Math.min(x, L.drag.x0)}px`;
        sel.style.width = `${Math.abs(x - L.drag.x0)}px`;
      }
    });
    wrap.addEventListener('dblclick', (e) => { if (xIn(e) >= ML) resetZoom(); });
    window.addEventListener('mouseup', (e) => {
      if (!L.drag) return;
      const d = L.drag;
      L.drag = null;
      sel.hidden = true;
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

  function computeEdges(f) {
    const edges = [];
    if (!L.weights) return edges;
    for (let l = 0; l < L.weights.length; l++) {
      const { out, in: nin, w } = L.weights[l];
      const a = act(f, l);
      if (a.length !== nin) continue;
      const K = L.topK;
      const best = []; let minAbs = 0, minIdx = -1;
      for (let j = 0; j < out; j++) {
        const row = j * nin;
        for (let i = 0; i < nin; i++) {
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
      const mx = Math.max(1e-9, ...best.map((e) => e.av));
      for (const e of best) { e.rel = e.av / mx; edges.push(e); }
    }
    return edges;
  }

  // The canvas: the puppet (its height is the reader's, by the grip), the wiring, the network.
  const NET_H = 680, PUP_MIN = 70, PUP_MAX = 620;
  const puppetOn = () => byBody() && L.pupH >= PUP_MIN;
  function sizeNet() {
    const cv = root.querySelector('#lab-net-canvas'), grip = root.querySelector('#lab-pup-grip');
    const on = L.order === 'body' && L.pup && L.pupH >= PUP_MIN;
    cv.style.height = `${NET_H + (on ? L.pupH + Puppet.room(L.pup).bus : 0)}px`;
    grip.hidden = !(L.order === 'body' && L.pup);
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
    if (!cv || !L.info) return;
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
    const key = `${f ? f.k : 'none'}|${L.order}|${L.selJoint}|${L.topK}|${L.focus}|${L.pupH}|${w}x${h}|${!!L.weights}`;
    if (L.netDirty || key !== L.lastNetKey || !L.netStatic) {
      if (f) L.netEdges = computeEdges(f);
      L.netStatic = renderNetStatic(cv, f);
      L.lastNetKey = key;
      L.netDirty = false;
      const note = root.querySelector('#lab-net-instant');
      if (note) note.textContent = f ? (L.cursorT != null ? `instant under the cursor: t = ${fmt(f.t, 2)} s` : `now: t = ${fmt(f.t, 2)} s`) : '';
    }
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(L.netStatic, 0, 0, w, h);
    const lay = L.netLay;
    for (const e of L.netEdges) {
      const x1 = lay.colX[e.l] + 7, y1 = lay.pos(e.l, e.i), x2 = lay.colX[e.l + 1] - 7, y2 = lay.pos(e.l + 1, e.j);
      const ph = ((now / 900) + (e.i * 0.137 + e.j * 0.071)) % 1;
      ctx.fillStyle = e.v >= 0 ? '#ffb17a' : '#9be7ff';
      ctx.beginPath(); ctx.arc(x1 + (x2 - x1) * ph, y1 + (y2 - y1) * ph, 1.4 + 1.8 * e.rel, 0, 2 * Math.PI); ctx.fill();
    }
    if (lay.pup && f) Puppet.pulses(ctx, lay.pup, L.pupVals || {}, focusId(), now);
  }

  // How much each part of the body is saying (0..1 of its range lately) and being told (-1..1:
  // with two muscles per joint, agonist minus antagonist).
  function puppetValues(f) {
    const out = {};
    if (!f || !L.pup) return out;
    const last = L.info.sizes.length - 1, x = act(f, 0), y = act(f, last), rs = L.rowScale[0];
    const ys = Math.max(1e-6, L[`scale${last}`] || f.L[last].s || 1);
    for (const e of L.pup.list) {
      let a = 0;
      for (const t of e.terms) { const r0 = t.rows[t.rows.length - 1]; a = Math.max(a, Math.abs(x[r0]) / ((rs && rs[r0]) || 1)); }
      const o = e.outs.length === 2 ? y[e.outs[0]] - y[e.outs[1]] : e.outs.length ? y[e.outs[0]] : null;
      out[e.id] = { in: Math.min(1, a), out: o == null ? null : Math.max(-1, Math.min(1, o / ys)) };
    }
    return out;
  }
  const focusId = () => L.focus || (L.selJoint != null && L.pup && (L.pup.list.find((e) => e.joint === L.selJoint) || {}).id) || null;

  function renderNetStatic(cv, f) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    const off = document.createElement('canvas');
    off.width = Math.round(w * dpr); off.height = Math.round(h * dpr);
    const ctx = off.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const lay = L.netLay = netLayout(cv);
    const sizes = L.info.sizes;
    if (lay.pup) {
      L.pupVals = puppetValues(f);
      Puppet.draw(ctx, lay.pup, L.pupVals, focusId(), { bg: css('--bg'), body: css('--bg-raised'), ink: css('--ink'), muted: css('--muted') });
    }
    ctx.font = '600 12px -apple-system, sans-serif';
    ctx.fillStyle = css('--ink');
    ctx.textAlign = 'center';
    sizes.forEach((n, li) => ctx.fillText(`${layerName(li, sizes.length)} · ${n}`, lay.colX[li], lay.top - 12));
    ctx.textAlign = 'start';
    for (const e of L.netEdges) {
      const x1 = lay.colX[e.l] + 7, y1 = lay.pos(e.l, e.i), x2 = lay.colX[e.l + 1] - 7, y2 = lay.pos(e.l + 1, e.j);
      ctx.strokeStyle = e.v >= 0 ? `rgba(255,122,61,${0.25 + 0.65 * e.rel})` : `rgba(79,209,193,${0.25 + 0.65 * e.rel})`;
      ctx.lineWidth = 0.4 + 2.6 * e.rel;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
    if (!f) {
      ctx.fillStyle = css('--muted');
      ctx.font = '12px -apple-system, sans-serif';
      ctx.fillText('waiting for activations… (the lab records while this page is open)', lay.colX[0] + 20, (lay.top + lay.bot) / 2);
      return off;
    }
    sizes.forEach((n, li) => {
      const a = act(f, li);
      const rs = li === 0 ? L.rowScale[0] : null;
      const sc = li === 0 ? 1 : (L[`scale${li}`] || f.L[li].s || 1);
      const hh = Math.max(1, (lay.bot - lay.top) / n);
      for (let j = 0; j < n; j++) {
        const v = rs ? a[j] / (rs[j] || 1) : a[j] / sc;
        const [R, G, B] = divergingRGB(v);
        ctx.fillStyle = `rgb(${R},${G},${B})`;
        ctx.fillRect(lay.colX[li] - 7, lay.pos(li, j) - hh / 2, 14, Math.max(1, hh - (hh > 3 ? 1 : 0)));
      }
      ctx.strokeStyle = css('--line');
      ctx.strokeRect(lay.colX[li] - 7.5, lay.top - 0.5, 15, lay.bot - lay.top + 1);
      if (layerOrder(li, n) && byModules()) drawModuleBand(ctx, li, n, lay.colX[li] + 10, lay.top, lay.bot);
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
    return off;
  }

  function animate(now) {
    if (!L.open) { L.anim = null; return; }
    const t0perf = performance.now();
    try { drawNet(now); } catch (e) { if (!L.netErr) { L.netErr = true; console.warn('lab network draw:', e); } }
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
      const e0 = lay.pup && Puppet.hit(lay.pup, x, y);
      if (L.focus !== (e0 ? e0.id : null)) { L.focus = e0 ? e0.id : null; L.netDirty = true; }
      cv.style.cursor = e0 && e0.joint != null ? 'pointer' : 'default';
      if (e0) {
        tip.textContent = entityText(e0);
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
      const mod = L.result && L.result.layers[li] ? ` · module: ${L.result.layers[li].labels[j]}` : '';
      tip.textContent = `${what} · a = ${a == null ? '—' : a.toFixed(3)}${mod}`;
      tip.hidden = false;
      tip.style.left = `${Math.min(x + 14, r.width - 260)}px`;
      tip.style.top = `${y + 10}px`;
    });
    cv.addEventListener('mouseleave', () => { tip.hidden = true; if (L.focus) { L.focus = null; L.netDirty = true; } });
  }
  // A part of the body in words: what it senses now and what it is ordered.
  function entityText(e) {
    const f = netInstant(), side = /^(left|right)_/.exec(e.part), lines = [`${side && !e.label.startsWith(side[1]) ? `${side[1]} ` : ''}${e.label} · ${e.rows.length} input neurons${e.outs.length ? `, ${e.outs.length} output` : ''}`];
    if (!f) return lines[0];
    const x = act(f, 0), y = act(f, L.info.sizes.length - 1), by = {};
    for (const t of e.terms) (by[t.name] = by[t.name] || []).push(x[t.rows[t.rows.length - 1]].toFixed(2));
    for (const k in by) lines.push(`${k.replace(/_/g, ' ')}: ${by[k].join(', ')}${/actions/.test(k) ? ' (what it was ordered before)' : ''}`);
    if (e.outs.length === 2) lines.push(`order now: agonist ${y[e.outs[0]].toFixed(2)}, antagonist ${y[e.outs[1]].toFixed(2)}`);
    else if (e.outs.length) lines.push(`order now: ${e.outs.map((j) => y[j].toFixed(2)).join(', ')}`);
    if (e.joint != null) lines.push('Click: keep it lit');
    return lines.join('\n');
  }

  // A click on an output neuron picks its joint; with two muscles per joint both neurons of
  // the pair light up and the server draws the can on the robot.
  function bindNetClick() {
    const cv = root.querySelector('#lab-net-canvas');
    cv.addEventListener('click', (e) => {
      if (!L.info || !L.info.available) return;
      const r = cv.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const lay = netLayout(cv);
      const e0 = lay.pup && Puppet.hit(lay.pup, x, y);
      if (e0) { if (e0.joint != null) selectJoint(e0.joint === L.selJoint ? null : e0.joint); return; }
      const last = L.info.sizes.length - 1;
      if (Math.abs(lay.colX[last] - x) > 14 || y < lay.top || y > lay.bot) return;
      const n = L.info.sizes[last];
      const rr = Math.min(n - 1, Math.max(0, Math.floor((y - lay.top) / (lay.bot - lay.top) * n)));
      const order = netOrder(last, n), j = order ? order[rr] : rr;
      const joint = L.info.antagonist ? Math.floor(j / 2) : j;
      selectJoint(joint === L.selJoint ? null : joint);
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
  const PHASE_NAMES = { rest: 'rest', shake: 'shake', recover: 'recovery' };
  const partName = (p) => (p || '').replace('_', ' ');

  function loadDefinition(id) {
    call('lab_experiment_definition', { experiment_id: id }).then((d) => {
      L.def = d;
      root.querySelector('#lab-exp-title').textContent = d.title;
      root.querySelector('#lab-exp-question').textContent = d.question || '';
      const lg = root.querySelector('#lab-exp-sched-legend');
      lg.innerHTML = '';
      for (const p of d.protocol.parts) {
        const c = el('span', 'lab-chip');
        const sw = el('span', 'lab-swatch'); sw.style.background = PART_COLORS[p];
        c.append(sw, document.createTextNode(`${partName(p)} ${stimSize(d.protocol, p)}`));
        lg.appendChild(c);
      }
      lg.appendChild(el('span', 'lab-muted', `· ${d.schedule.length} trials · ${d.n_runs || 0} runs so far · ⓘ for the protocol`));
      updateExperiment(L.experiment);
      drawSchedule();
      drawBody();
    }).catch((e) => { root.querySelector('#lab-exp-question').textContent = `Couldn't load the experiment: ${e.message}`; });
  }

  function stimSize(pr, part) {
    return pr && pr.stimulus === 'pin' && pr.pin ? `pinched ±${Math.round(pr.pin.amplitude_m * 100)} cm` : `${pr.amplitudes[part]} N`;
  }

  // ---------- WATCH: play the selected training's scene, or the experiment's protocol ----------
  function watchSpec() {
    const t = curTraining();
    if (!t) return null;
    if (t.kind === 'investigation') return { invest: true };
    return t.watch || null;
  }
  // One WATCH, one meaning (José, 2026-12-15): see what is being trained. While a run goes on it
  // is played by the run's newest live cut. Free tests of a policy belong to Operation.
  function renderWatch() {
    const b = root.querySelector('#lab-watch');
    const spec = watchSpec(), sc = curScene();
    const on = !!(spec && sc && sc.id === (curTraining() || {}).id);
    b.disabled = !spec;
    b.classList.toggle('on', on);
    b.textContent = on ? '■ STOP' : '▶ WATCH';
    b.title = !spec ? 'This training has no scripted scene yet: drive it with the sticks in the command map below'
      : spec.invest ? 'Run this experiment\'s protocol on the policy that is driving' : (spec.note || 'Play this training\'s scene');
  }
  function toggleWatch() {
    const t = curTraining();
    if (!watchSpec() || !t) return;
    const sc = curScene();
    const on = sc && sc.id === t.id;
    const req = on ? call('stop_scene') : call('start_scene', { experiment_id: t.id }).then(() => watchNewestCut(true));
    req.then(() => (t.kind === 'investigation' ? call('lab_experiment_status').then(updateExperiment) : null))
      .catch((e) => note(`WATCH: ${e.message}`));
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
    const can = !!(t && t.kind === 'training' && t.train);
    const on = can && !!((L.trainSt || {})[t.id] || {}).running;
    const other = !on && runsNow(st)[0], alien = can && t.family !== st.current_task;
    const name = Lineage.title(st.active);
    b.hidden = !can;
    b.disabled = !!other || alien;
    b.classList.toggle('on', on);
    b.textContent = on ? '■ STOP TRAINING' : '⚙ TRAIN';
    b.title = !can ? '' : on ? 'Stop this training: what it learned so far stays in its live cuts'
      : alien ? `This training is for ${familyName(t.family)}; the robot runs ${familyName(st.current_task)}`
      : other ? `One training at a time: ${other.name} is running` : `Train ${name} in the background: ${t.train.note || ''}`;
    const w = root.querySelector('#lab-act-watch');
    w.innerHTML = '';
    if (t && t.watch && t.watch.note) { w.appendChild(el('span', 'lab-act-k', 'Watch')); w.appendChild(document.createTextNode(t.watch.note)); }
    root.querySelector('#lab-act-train').hidden = !can;
    const each = root.querySelector('#lab-act-each');
    each.innerHTML = '';
    if (alien) each.append(el('b', null, `Only for ${familyName(t.family)} networks. `), document.createTextNode(`The robot runs ${familyName(st.current_task)}: put ${familyName(t.family)} on it first (under the selected policy).`));
    else if (can) each.append(el('b', null, on ? '' : `${name} → a new policy, its child. `), document.createTextNode(t.train.each || t.train.note || ''));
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
    if (L.trainTicks % 5 === 0) loadLineage();
  }
  function toggleTrain() {
    const t = curTraining(), st = curStatus();
    if (!t || !t.train || !st) return;
    const on = ((L.trainSt || {})[t.id] || {}).running;
    const req = on ? call('stop_experiment_training', { experiment_id: t.id })
      : call('start_experiment_training', { experiment_id: t.id, base: st.active });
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
      runs.push({ name: t ? t.title : id, base: e.base, min: m ? +m[1] : null, elapsed: Date.now() / 1000 - e.started });
    }
    return runs;
  }
  const mins = (s) => (s < 90 ? `${Math.max(0, Math.round(s))} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
  function renderRunNow(st) {
    const box = root.querySelector('#lab-run-now'), runs = runsNow(st), r = runs[0];
    const see = root.querySelector('#lab-run-see');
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
  const shownTask = () => L.treeTask || ((curTraining() || {}).kind === 'training' && curTraining().family) || ownTask();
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
    }).catch((e) => { root.querySelector('#lab-tree').textContent = `family tree not loaded: ${e.message}`; });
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
          const t = (L.trainings || []).filter((x) => x.kind === 'training' && x.family === shown).sort((x, y) => (x.order || 99) - (y.order || 99))[0];
          if (t) { L.trId = t.id; L.trChosenAt = performance.now(); lsSet(LS_TRAINING, t.id); renderTraining(); }
          note(`Starting the robot with ${familyName(shown)}…`);
        }).catch((e) => note(`family: ${e.message}`));
      };
      box.append(b, el('span', 'lab-muted', `its networks are not compatible with ${familyName(own)}: no shared training, no mixing`));
    }
  }
  function treeCourses() {
    return (L.trainings || []).filter((t) => t.kind === 'training' && t.family === shownTask())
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

  function startExperiment() {
    root.querySelector('#lab-exp-msg').textContent = 'starting…';
    call('lab_experiment_start', { experiment_id: L.def ? L.def.id : undefined }).then((st) => updateExperiment(st))
      .catch((e) => { root.querySelector('#lab-exp-msg').textContent = e.message; });
  }

  // Where the run is, in seconds from its start, on the planned schedule.
  function runPosition() {
    const st = L.experiment, d = L.def;
    if (!st || st.state !== 'running' || !d || !d.schedule[st.i]) return null;
    const tr = d.schedule[st.i];
    const t0 = { rest: tr.t_rest, shake: tr.t_shake, recover: tr.t_recover }[st.phase];
    return t0 + Math.max(0, st.phase_elapsed || 0);
  }

  function drawSchedule() {
    const cv = root.querySelector('#lab-exp-sched');
    const d = L.def;
    if (!cv || !d || !cv.clientWidth) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const pr = d.protocol, sch = d.schedule;
    const total = sch.length * (pr.rest_s + pr.shake_s + pr.recover_s);
    const x0 = 8, x1 = W - 8, y0 = 14, y1 = H - 26;
    const X = (t) => x0 + (t / total) * (x1 - x0);
    const st = L.experiment;
    c.font = '10px -apple-system, sans-serif';
    sch.forEach((tr, i) => {
      const col = PART_COLORS[tr.part] || '#888';
      c.globalAlpha = 0.18; c.fillStyle = col;
      c.fillRect(X(tr.t_rest), y0, X(tr.t_rest + pr.rest_s + pr.shake_s + pr.recover_s) - X(tr.t_rest) - 1, y1 - y0);
      c.globalAlpha = 1;
      const hgt = { x: 1, y: 0.8, z: 0.6 }[tr.axis] || 1;
      c.fillRect(X(tr.t_shake), y1 - (y1 - y0) * hgt, X(tr.t_recover) - X(tr.t_shake), (y1 - y0) * hgt);
      const w = X(tr.t_recover) - X(tr.t_shake);
      if (w > 9) { c.fillStyle = '#111'; c.fillText(tr.axis, X(tr.t_shake) + w / 2 - 3, y1 - 4); }
      if (st && st.state === 'running' && i < st.i) { c.fillStyle = 'rgba(0,0,0,.35)'; c.fillRect(X(tr.t_rest), y0, X(tr.t_rest + pr.rest_s + pr.shake_s + pr.recover_s) - X(tr.t_rest), y1 - y0); }
    });
    // time axis, seconds of simulation from the run's start
    c.fillStyle = css('--muted'); c.strokeStyle = css('--line');
    for (const tk of niceTicks(0, total, 8)) {
      const x = X(tk);
      c.beginPath(); c.moveTo(x, y1); c.lineTo(x, y1 + 4); c.stroke();
      c.fillText(`${tk} s`, x - 8, H - 8);
    }
    c.fillText('trial 1', x0, 10);
    c.fillText(`trial ${sch.length}`, x1 - 40, 10);
    const pos = runPosition();
    if (pos != null) {
      const x = X(pos);
      c.strokeStyle = css('--accent'); c.lineWidth = 2;
      c.beginPath(); c.moveTo(x, 2); c.lineTo(x, y1 + 2); c.stroke();
      c.lineWidth = 1;
    }
  }

  // A front view of the robot (facing you: its left hand is on your right), the body being
  // shaken in its colour, and the force as an arrow: y (left) to your right, z up, x (toward
  // you when it faces you) drawn oblique.
  const BODY_PTS = {
    head: [110, 34], neck: [110, 56], pelvis: [110, 132], left_shoulder: [138, 66], right_shoulder: [82, 66],
    left_hand: [158, 128], right_hand: [62, 128], left_hip: [124, 140], right_hip: [96, 140],
    left_foot: [130, 236], right_foot: [90, 236],
  };
  function drawBody() {
    const cv = root.querySelector('#lab-exp-body');
    if (!cv) return;
    const c = cv.getContext('2d');
    c.clearRect(0, 0, cv.width, cv.height);
    const P = BODY_PTS;
    const last = L.frames.length ? L.frames[L.frames.length - 1] : null;
    const stim = last && last.stim ? last.stim.f : {};
    const st = L.experiment;
    const target = st && st.state === 'running' && L.def && L.def.schedule[st.i] ? L.def.schedule[st.i].part : null;
    c.lineCap = 'round';
    c.strokeStyle = css('--muted'); c.lineWidth = 5;
    const seg = (a, b) => { c.beginPath(); c.moveTo(...P[a]); c.lineTo(...P[b]); c.stroke(); };
    seg('neck', 'pelvis'); seg('left_shoulder', 'right_shoulder');
    seg('left_shoulder', 'left_hand'); seg('right_shoulder', 'right_hand');
    seg('left_hip', 'right_hip'); seg('left_hip', 'left_foot'); seg('right_hip', 'right_foot');
    c.beginPath(); c.arc(...P.head, 16, 0, 2 * Math.PI); c.stroke();
    for (const part of ['left_hand', 'right_hand', 'left_foot', 'right_foot', 'pelvis']) {
      const on = part === target;
      c.fillStyle = PART_COLORS[part];
      c.globalAlpha = on ? 1 : 0.35;
      c.beginPath(); c.arc(...P[part], on ? 11 : 7, 0, 2 * Math.PI); c.fill();
      c.globalAlpha = 1;
    }
    c.fillStyle = css('--muted'); c.font = '10px -apple-system, sans-serif';
    c.fillText('its right', 6, 160); c.fillText('its left', 172, 160);
    for (const [part, f] of Object.entries(stim || {})) {
      if (!P[part]) continue;
      const k = 0.9; // px per N
      const [fx, fy, fz] = f;
      const dx = (fy + fx * 0.45) * k, dy = (-fz + fx * 0.45) * k;
      const [x, y] = P[part];
      c.strokeStyle = '#ff7a3d'; c.fillStyle = '#ff7a3d'; c.lineWidth = 3;
      c.beginPath(); c.moveTo(x, y); c.lineTo(x + dx, y + dy); c.stroke();
      const m = Math.hypot(dx, dy);
      if (m > 3) {
        const ux = dx / m, uy = dy / m;
        c.beginPath(); c.moveTo(x + dx, y + dy);
        c.lineTo(x + dx - 8 * ux + 4 * uy, y + dy - 8 * uy - 4 * ux);
        c.lineTo(x + dx - 8 * ux - 4 * uy, y + dy - 8 * uy + 4 * ux); c.closePath(); c.fill();
      }
      c.fillText(`${Math.round(Math.hypot(fx, fy, fz))} N`, x + dx + 4, y + dy);
    }
  }

  function updateExperiment(st) {
    const msg = root.querySelector('#lab-exp-msg');
    const sub = root.querySelector('#lab-exp-sub');
    const phase = root.querySelector('#lab-exp-phase');
    const startBtn = root.querySelector('#lab-exp-start');
    const stopBtn = root.querySelector('#lab-exp-stop');
    const prev = L.experiment;
    L.experiment = st;
    const running = !!st && st.state === 'running';
    startBtn.disabled = running || !L.def; stopBtn.disabled = !running;
    renderWatch();
    if (running && L.def) {
      const tr = L.def.schedule[st.i] || {};
      const pr = st.protocol || L.def.protocol;
      const dur = { rest: pr.rest_s, shake: pr.shake_s, recover: pr.recover_s }[st.phase] || 1;
      const el_ = Math.max(0, st.phase_elapsed || 0);
      msg.textContent = `Trial ${st.i + 1} of ${st.n_trials} · ${partName(tr.part)} · axis ${tr.axis} · ${PHASE_NAMES[st.phase]}`;
      sub.textContent = `${fmt(el_, 1)} of ${dur} s in this phase · ${stimSize(pr, tr.part)} at ${pr.frequency} Hz · policy ${st.policy}`;
      phase.style.width = `${Math.min(100, 100 * el_ / dur)}%`;
      phase.style.background = st.phase === 'shake' ? (PART_COLORS[tr.part] || 'var(--accent)') : 'var(--muted)';
    } else if (st) {
      msg.textContent = st.state === 'done' ? 'Run finished' : `Run ${st.state}`;
      sub.textContent = `${st.id} / run ${st.run_id} · policy ${st.policy}`;
      phase.style.width = '0%';
    } else {
      msg.textContent = 'Not running';
      sub.textContent = 'Run experiment plays the whole protocol on the policy that is driving.';
      phase.style.width = '0%';
    }
    drawSchedule();
    if (!running && prev && prev.state === 'running') {
      call('lab_run_result', { experiment_id: st.id, run_id: st.run_id }).then((r) => {
        if (r && r.result) applyResult(r.result, { id: st.id, run_id: st.run_id, policy: r.policy });
        loadExperiments();
        loadDefinition();
      });
    }
  }

  // ---------- the training picker (top of the Training tab) ----------
  // Every curriculum stage is an experiment of kind "training" (experiments/<id>/experiment.json:
  // explanation, rules, the stages whose policies it owns); limb shaking is one of kind
  // "investigation". Picking one never moves a chart: its explanation floats over the page.
  const curTraining = () => (L.trainings || []).find((t) => t.id === L.trId) || null;
  const runningTask = () => (L.info && L.info.arch && L.info.arch.task) || (curStatus() || {}).task || null;

  function loadExperiments(given) {
    return (given ? Promise.resolve(given) : call('lab_experiments')).then((list) => {
      L.trainings = list || [];
      const sel = root.querySelector('#lab-training');
      sel.innerHTML = '';
      const groups = {};
      for (const t of L.trainings) {
        const g = t.kind === 'training' ? `Curriculum · ${(t.family || '').replace('Rugiar-G1Edu-', '')}` : 'Investigations';
        (groups[g] = groups[g] || []).push(t);
      }
      const names = Object.keys(groups).sort((a, b) => (a === 'Investigations') - (b === 'Investigations') || a.localeCompare(b));
      for (const g of names) {
        const og = el('optgroup'); og.label = g;
        groups[g].sort((a, b) => (a.order || 99) - (b.order || 99));
        for (const t of groups[g]) {
          const o = el('option', null, t.kind === 'training' ? `${t.order}. ${t.title}` : t.title);
          o.value = t.id;
          og.appendChild(o);
        }
        sel.appendChild(og);
      }
      // the modules' runs: every run of every investigation, newest first
      L.runs = [];
      for (const t of L.trainings) for (const r of t.runs || []) if (t.kind === 'investigation') L.runs.push({ ...r, exp: t.id, title: t.title });
      L.runs.sort((a, b) => (a.run_id < b.run_id ? 1 : -1));
      const rs = root.querySelector('#lab-run');
      rs.innerHTML = '';
      for (const r of L.runs) {
        const o = el('option', null, `${r.title} · ${r.run_id} · ${r.policy} · ${r.valid_trials}/${r.trials} valid`);
        o.value = `${r.exp}/${r.run_id}`;
        rs.appendChild(o);
      }
      if (!L.runs.length) rs.appendChild(el('option', null, 'no run yet'));
      const st = curStatus();
      const sc = curScene();
      if (sc && L.trainings.some((t) => t.id === sc.id)) { L.trId = sc.id; }
      const saved = lsGet(LS_TRAINING);
      if (!L.trId && L.trainings.some((t) => t.id === saved)) L.trId = saved;
      if (!L.trId && st) selectTrainingForStage((st.policy_stage || {})[st.active]);
      if (!L.trId && L.trainings.length) L.trId = L.trainings[0].id;
      renderTraining();
      if (L.name) autoModules();
    }).catch((e) => {
      const sel = root.querySelector('#lab-training');
      sel.innerHTML = '';
      sel.appendChild(el('option', null, `trainings not loaded: ${e.message}`));
    });
  }

  function selectTrainingForStage(stage) {
    if (!L.trainings) return;
    const task = runningTask();
    const t = L.trainings.find((x) => x.kind === 'training' && (!task || x.family === task) && (x.stages || []).includes(stage || ''));
    if (t && t.id !== L.trId) { L.trId = t.id; renderTraining(); }
  }

  function renderTraining() {
    const t = curTraining();
    if (!t) return;
    root.querySelector('#lab-training').value = t.id;
    const invest = t.kind === 'investigation';
    root.querySelector('#lab-exp-training').hidden = invest;
    root.querySelector('#lab-exp-invest').hidden = !invest;
    if (invest) loadDefinition(t.id);
    else {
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
    }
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
    pop.appendChild(el('div', 'lab-muted', `${t.kind} · ${t.family || ''}${t.stages && t.stages[0] ? ' · stage ' + t.stages.join(', ') : ''}`));
    pop.appendChild(el('p', null, t.question || ''));
    if (t.rules && t.rules.length) {
      pop.appendChild(el('h4', null, 'Rules'));
      const ul = el('ul', 'lab-rules');
      for (const r of t.rules) ul.appendChild(el('li', null, r));
      pop.appendChild(ul);
    }
    if (t.status) pop.appendChild(el('p', 'lab-tr-status', t.status));
    if (t.kind === 'investigation' && L.def) {
      const pr = L.def.protocol;
      pop.appendChild(el('h4', null, 'Protocol (fixed: edit experiments/' + t.id + '/experiment.json to change it)'));
      const ul = el('ul', 'lab-rules');
      ul.appendChild(el('li', null, `Body parts: ${pr.parts.map((p) => `${partName(p)} ${stimSize(pr, p)}`).join(' · ')}`));
      if (pr.stimulus === 'pin') ul.appendChild(el('li', null, `Pinch: the hand is held where it is by a spring (${pr.pin.stiffness} N/m, damping ${pr.pin.damping}) whose point moves ±${Math.round(pr.pin.amplitude_m * 100)} cm${pr.still ? '; the robot stands still' : ''}`));
      ul.appendChild(el('li', null, `Axes: ${pr.axes.join(', ')} (robot heading frame: x front, y left, z up)`));
      ul.appendChild(el('li', null, `Each trial: ${pr.rest_s} s rest · ${pr.shake_s} s shake (sine ${pr.frequency} Hz) · ${pr.recover_s} s recovery`));
      ul.appendChild(el('li', null, `${L.def.schedule.length} trials = parts × axes × ${pr.repeats} repeats, order fixed by seed ${pr.seed}`));
      ul.appendChild(el('li', null, 'A trial where the episode resets (a fall) is left out of the analysis.'));
      ul.appendChild(el('li', null, 'Analysis: z-score of each neuron during the shake against its own rest spread; a neuron answers to a part if z ≥ 2 and 1.5× its next best; then each module is ordered by hierarchical clustering of the neurons\' activity in time (1 − correlation).'));
      pop.appendChild(ul);
    }
    if (L.rewardTerms && L.rewardTerms.length && t.kind === 'training') {
      pop.appendChild(el('h4', null, `Reward terms of the running task (${L.rewardTerms.length})`));
      const ul = el('ul', 'lab-rules');
      for (const r of L.rewardTerms) ul.appendChild(el('li', null, `${r.name} (${r.weight >= 0 ? '+' : ''}${fmt(r.weight, 3)}): ${r.doc || '—'}`));
      pop.appendChild(ul);
    }
  }

  // ---------- reward terms: what each curve pays for ----------
  function loadRewardTerms() {
    call('lab_reward_terms').then((terms) => { L.rewardTerms = terms || []; renderRewardTable(); }).catch(() => {});
  }
  function renderRewardTable() {
    const box = root.querySelector('#lab-rew-table');
    box.innerHTML = '';
    const terms = L.rewardTerms || [];
    if (!terms.length) { box.appendChild(el('p', 'lab-muted', 'This task reports no reward terms.')); return; }
    const tb = el('table');
    const hd = el('tr');
    for (const h of ['term', 'weight', 'now', 'what it pays for']) hd.appendChild(el('th', null, h));
    tb.appendChild(hd);
    for (const r of terms) {
      const tr = el('tr');
      const name = el('td');
      const sw = el('span', 'lab-swatch'); sw.style.background = termColor(r.name);
      name.append(sw, document.createTextNode(' ' + r.name));
      tr.appendChild(name);
      tr.appendChild(el('td', 'num', `${r.weight >= 0 ? '+' : ''}${fmt(r.weight, 3)}`));
      const now = el('td', 'num', '—'); now.dataset.term = r.name; tr.appendChild(now);
      const params = Object.entries(r.params || {}).map(([k, v]) => `${k}=${v}`).join(', ');
      tr.appendChild(el('td', null, `${r.doc || '—'}${params ? ` [${params}]` : ''}`));
      tb.appendChild(tr);
    }
    box.appendChild(tb);
  }
  function updateRewardValues() {
    const f = L.frames[L.frames.length - 1];
    if (!f || !f.rew) return;
    root.querySelectorAll('#lab-rew-table td[data-term]').forEach((td) => { td.textContent = fmt(f.rew[td.dataset.term], 3); });
  }

  // ---------- neuron order: as stored, by live activity, or by modules ----------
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
    if (byUser) L.orderUser = true;
    root.querySelector('#lab-order').value = mode;
    if (mode === 'activity') computeActivityOrder();
    sizeNet();
    drawStrip();
  }

  // ---------- one joint, picked in the network ----------
  function selectJoint(j) {
    L.selJoint = j;
    L.netDirty = true;
    call('lab_select_joint', { joint: j }).then((r) => { L.jointState = j == null ? null : r; drawJointCan(); }).catch(() => {});
    drawJointCan();
  }
  function drawJointCan() {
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

  // ---------- modules (limb shaking), loaded for the policy that drives ----------
  function autoModules() {
    if (!L.runs) return;
    const note = root.querySelector('#lab-mod-note');
    if (!L.runs.length) { note.textContent = 'No limb-shaking run yet: pick "Limb shaking" above and run it.'; return; }
    const r = L.runs.find((x) => x.policy === L.name) || L.runs[0];
    loadRun(r.exp, r.run_id);
  }
  function loadRun(exp, runId) {
    root.querySelector('#lab-run').value = `${exp}/${runId}`;
    call('lab_run_result', { experiment_id: exp, run_id: runId }).then((r) => {
      if (r && r.result) applyResult(r.result, { id: exp, run_id: runId, policy: r.policy });
    }).catch(() => {});
  }

  function applyResult(result, meta, quiet) {
    L.result = result;
    L.resultMeta = meta;
    const ok = L.info && result.layers.length === L.info.sizes.length && result.layers.every((ly, i) => ly.size === L.info.sizes[i]);
    L.resultOk = ok;
    const opt = root.querySelector('#lab-order option[value="modules"]');
    opt.disabled = !ok;
    const same = meta.policy === L.name;
    root.querySelector('#lab-mod-note').textContent = ok
      ? `${same ? 'recorded on this policy' : `recorded on ${meta.policy}: same network shape, but its own weights -- the modules are only exact for that policy`}`
      : `recorded on ${meta.policy}: its network does not match this one`;
    root.querySelector('#lab-net-note').textContent = ok ? `modules from ${meta.id} / run ${meta.run_id} (${meta.policy})` : '';
    if (!ok && L.order === 'modules') setOrder('body');
    if (!quiet || !root.querySelector('#lab-exp-result').childElementCount) renderResult();
    L.netDirty = true;
    drawStrip();
  }

  function renderResult() {
    const box = root.querySelector('#lab-exp-result');
    box.innerHTML = '';
    const res = L.result;
    if (!res) return;
    box.appendChild(el('div', 'lab-muted', `${res.n_valid_trials} valid trials · response = mean |Δactivation| during the shake ÷ the neuron's own rest spread (z-score)`));
    const labels = [...res.parts, 'integration', 'quiet'];
    const legend = el('div', 'lab-legend-row');
    for (const lab of labels) { const s = el('span', 'lab-chip'); const sw = el('span', 'lab-swatch'); sw.style.background = PART_COLORS[lab] || '#777'; s.append(sw, document.createTextNode(lab)); legend.appendChild(s); }
    box.appendChild(legend);
    const grid = el('div', 'lab-res-grid');
    res.layers.forEach((ly, li) => {
      const card = el('div', 'lab-res-card');
      card.appendChild(el('div', 'lab-res-title', `${layerName(li, res.layers.length)} · ${ly.size}`));
      // stacked bar of counts
      const bar = el('div', 'lab-res-bar');
      for (const lab of labels) {
        const c = ly.counts[lab] || 0;
        if (!c) continue;
        const seg = el('span');
        seg.style.width = `${100 * c / ly.size}%`;
        seg.style.background = PART_COLORS[lab] || '#777';
        seg.title = `${lab}: ${c}`;
        bar.appendChild(seg);
      }
      card.appendChild(bar);
      card.appendChild(el('div', 'lab-muted lab-res-counts', labels.filter((l) => ly.counts[l]).map((l) => `${l} ${ly.counts[l]}`).join(' · ')));
      // selectivity heatmap: rows = neurons in module order, columns = parts
      const cv = el('canvas', 'lab-res-heat');
      const rows = ly.order.length, colsN = res.parts.length;
      cv.width = colsN; cv.height = rows;
      const img = new ImageData(colsN, rows);
      const zmax = 6;
      ly.order.forEach((j, r) => {
        ly.response[j].forEach((z, c) => {
          const v = Math.min(1, z / zmax);
          const p = (r * colsN + c) * 4;
          img.data[p] = Math.round(255 * v); img.data[p + 1] = Math.round(180 * v); img.data[p + 2] = Math.round(60 * v); img.data[p + 3] = 255;
        });
      });
      cv.getContext('2d').putImageData(img, 0, 0);
      card.appendChild(cv);
      card.appendChild(el('div', 'lab-muted lab-res-axis', `${res.parts.map((p) => p.replace('_', ' ')).join(' | ')} · colour 0 → z ${zmax}+`));
      grid.appendChild(card);
    });
    box.appendChild(grid);
  }

  // ---------- 5. training ----------
  function loadTraining() {
    const box = root.querySelector('#lab-train-body');
    box.textContent = 'Loading…';
    Promise.all([
      call('policy_info', { name: L.name }).catch(() => null),
      call('get_policy_weight_fingerprint', { name: L.name }).catch(() => null),
    ]).then(([info, fp]) => {
      box.innerHTML = '';
      try {
        if (info && typeof renderPolicyInfo === 'function') box.appendChild(renderPolicyInfo(info, { noLive: true }));
        else box.appendChild(el('p', 'lab-muted', 'No training record for this policy.'));
        if (typeof renderWeightFingerprint === 'function') box.appendChild(renderWeightFingerprint(fp));
      } catch (e) { box.appendChild(el('p', 'lab-muted', `Couldn't draw the training record: ${e.message}`)); }
    });
  }

  function renderHistograms() {
    const box = root.querySelector('#lab-hist');
    box.innerHTML = '';
    if (!L.weights) return;
    L.weights.forEach((ly, li) => {
      const card = el('div', 'lab-hist-card');
      const w = ly.w;
      let mx = 0; for (let i = 0; i < w.length; i++) mx = Math.max(mx, Math.abs(w[i]));
      const NB = 41, bins = new Array(NB).fill(0);
      for (let i = 0; i < w.length; i++) bins[Math.min(NB - 1, Math.floor((w[i] / mx + 1) / 2 * NB))]++;
      const cv = el('canvas', 'lab-hist-canvas');
      card.appendChild(el('div', 'lab-res-title', `W${li + 1}: ${ly.in} → ${ly.out}`));
      card.appendChild(cv);
      card.appendChild(el('div', 'lab-muted lab-res-axis', `weight −${fmt(mx, 2)} … 0 … +${fmt(mx, 2)} · bars: count (log scale)`));
      box.appendChild(card);
      requestAnimationFrame(() => {
        const g = chartGeom(cv);
        const { ctx, w: W, h: H } = g;
        ctx.clearRect(0, 0, W, H);
        const lmax = Math.log10(1 + Math.max(...bins));
        bins.forEach((c, i) => {
          const bh = (H - 14) * Math.log10(1 + c) / lmax;
          const v = (i + 0.5) / NB * 2 - 1;
          const [R, G, B] = divergingRGB(v * 1.4);
          ctx.fillStyle = `rgb(${Math.max(60, R)},${Math.max(60, G)},${Math.max(60, B)})`;
          ctx.fillRect(i * W / NB + 1, H - 12 - bh, W / NB - 2, bh);
        });
        ctx.fillStyle = css('--muted'); ctx.fillRect(W / 2, H - 12, 1, 4);
      });
    });
  }

  // ---------- wiring ----------
  const stopAll = () => call('stop_scene').catch(() => {});
  tabs.forEach((b) => b.addEventListener('click', () => {
    if (b.dataset.tab !== 'train' && L.open) stopAll(); // leaving the trainings: their scene does not follow
    showTab(b.dataset.tab);
  }));
  root.querySelector('#lab-toggle-info').onclick = () => setInfo(!infoShown());
  document.getElementById('policy-info-close')?.addEventListener('click', () => setTimeout(syncInfoBtn, 0));
  root.querySelector('#lab-training').onchange = (e) => {
    L.trId = e.target.value; L.trChosenAt = performance.now(); L.treeTask = null;
    lsSet(LS_TRAINING, L.trId);
    stopAll(); // whatever was playing (a scene, the tutor) stops: the robot goes back to idle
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
  root.querySelector('#lab-run').onchange = (e) => { const [exp, run] = e.target.value.split('/'); if (run) loadRun(exp, run); };
  root.querySelector('#lab-joint-clear').onclick = () => selectJoint(null);
  bindSplit();
  // The lab's width changes with the splitter and the dock: redraw what is sized in pixels.
  if (window.ResizeObserver) {
    let lastW = 0;
    new ResizeObserver(() => {
      if (!L.open || Math.abs(root.clientWidth - lastW) < 4) return;
      lastW = root.clientWidth;
      drawStrip(); drawSchedule(); L.netDirty = true;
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
  root.querySelector('#lab-exp-start').onclick = startExperiment;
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
  root.querySelector('#lab-exp-stop').onclick = () => call('lab_experiment_stop').then(updateExperiment);
  window.addEventListener('resize', () => { if (L.open) { placeGrips(); drawStrip(); drawSchedule(); L.netDirty = true; } });
  bindNetHover();
  bindNetClick();
  bindPuppetGrip();
  {
    const w = lsGet(LS_SPLIT);
    if (w) document.body.style.setProperty('--side-w', `${w}%`);
    showTab(lsGet(LS_TAB) === 'train' ? 'train' : 'op');
  }
})();
