// The puppet over the network (José, 2026-12-15): like the cortex's map of the body, every neuron
// of the input and of the output hangs from the part of the robot it belongs to. The body is out of
// proportion on purpose (big hands: that is where the sensors are). From each joint one wire comes
// down and splits: left to its sensor neurons, right to its muscles. Wires run as on a circuit
// board: parallel tracks, chamfered corners, a dot where two tracks really join.
//
// Generic: it reads names (arch.inputs[].labels, arch.outputs), not this robot's numbers. A term it
// does not recognise becomes a box of its own. Pure geometry and drawing; lab.js owns the state.

window.Puppet = (() => {
  const PARTS = ['command', 'imu', 'left_hand', 'left_arm', 'left_leg', 'trunk', 'right_leg', 'right_arm', 'right_hand', 'other'];
  const COLORS = { command: '#cfd8e3', imu: '#efe28a', left_hand: '#4f9dff', left_arm: '#4fd1c1', left_leg: '#7fcf4a', trunk: '#e8b03a',
    right_leg: '#c77dff', right_arm: '#ff5d8f', right_hand: '#ff7a3d', other: '#8e9aa6' };
  const TOUCH = '#ffee33', TRACK = 2.7, LABEL = 100, LEAD = 14, GAP = 11, CORNER = 5;
  const FINGER = { thumb: 0.67, index: 0.745, middle: 0.81, ring: 0.875, pinky: 0.935, little: 0.935 };
  const clean = (s) => String(s).replace(/ (ant)?agonist$/, '').replace(/_joint$/, '');

  // Where a joint is on the puppet: d = distance from the middle (0..1), y = height (0 top .. 1).
  function spot(name) {
    const side = /^left|^l_/.test(name) ? -1 : /^right|^r_/.test(name) ? 1 : 0;
    const s = side < 0 ? 'left_' : 'right_';
    const at = (part, d, y, label) => ({ part, d: side * d, y, label });
    const axis = (a) => (/pitch/.test(name) ? a[0] : /roll/.test(name) ? a[1] : a[2]);
    const ax = /pitch/.test(name) ? ' pitch' : /roll/.test(name) ? ' roll' : /yaw/.test(name) ? ' yaw' : '';
    const f = /(thumb|index|middle|ring|pinky|little)/.exec(name);
    if (side && f) {
      const d = FINGER[f[1]], th = f[1] === 'thumb';
      if (/touch|tactile|pressure|force/.test(name)) return { ...at(`${s}hand`, d + 0.014, th ? 0.68 : 0.74, `${f[1]} pressure`), tip: side * d };
      if (/metacarpal|abd|rot/.test(name)) return at(`${s}hand`, d - 0.022, 0.4, `${f[1]} base`);
      if (/distal|tip/.test(name)) return at(`${s}hand`, d, 0.64, `${f[1]} tip`);
      return at(`${s}hand`, d - (th ? 0 : 0.012), 0.52, f[1]);
    }
    if (side && /shoulder/.test(name)) return at(`${s}arm`, axis([0.27, 0.3, 0.33]), 0.3, `shoulder${ax}`);
    if (side && /elbow/.test(name)) return at(`${s}arm`, 0.45, 0.33, 'elbow');
    if (side && /wrist/.test(name)) return at(`${s}arm`, axis([0.585, 0.555, 0.615]), 0.33, `wrist${ax}`);
    if (side && /hip/.test(name)) return at(`${s}leg`, axis([0.065, 0.09, 0.115]), 0.58, `hip${ax}`);
    if (side && /knee|calf/.test(name)) return at(`${s}leg`, 0.165, 0.75, 'knee');
    if (side && /ankle/.test(name)) return at(`${s}leg`, axis([0.215, 0.24, 0.228]), 0.9, `ankle${ax}`);
    if (side && /foot|sole|toe/.test(name)) return at(`${s}leg`, 0.262, 0.95, 'foot');
    if (/waist|torso|spine/.test(name)) return { part: 'trunk', d: axis([0, 0.022, -0.022]), y: 0.45, label: `waist${ax}` };
    if (/head|neck/.test(name)) return { part: 'trunk', d: axis([0.012, 0.03, -0.012]), y: 0.16, label: `head${ax}` };
    return null;
  }
  const IMU = /gyro|acc(el)?\b|_acc|gravity|ang_vel|lin_vel|imu|orientation|quat/;
  const SLOTS = [-0.39, 0.39, -0.5, 0.5, -0.345, 0.345, -0.55, 0.55]; // boxes: in the gaps under the arms

  // The network's input and output rows, grouped by what they are on the robot.
  function build(info) {
    const arch = info && info.arch;
    if (!arch || !arch.inputs || !arch.inputs.length || !info.sizes || !info.sizes.length) return null;
    const nIn = info.sizes[0], nOut = info.sizes[info.sizes.length - 1];
    const outs = (arch.outputs || []).length === nOut ? arch.outputs : Array.from({ length: nOut }, (_, j) => `output ${j}`);
    const joints = (info.joints || []).map(clean);
    const byId = {}, list = [];
    let boxes = 0;
    const entity = (id, make) => { if (!byId[id]) { byId[id] = { id, rows: [], outs: [], terms: [], joint: null, ...make() }; list.push(byId[id]); } return byId[id]; };
    const box = (part, label) => () => { const k = boxes++; return { part, label, d: SLOTS[k % SLOTS.length] + (k >= SLOTS.length ? 0.012 * Math.floor(k / SLOTS.length) : 0), y: 0.72, box: true }; };
    const named = (name) => {
      const p = spot(name);
      return entity(name, p ? () => p : box('other', name));
    };
    for (const t of arch.inputs) {
      // A term with no labels but one value per joint (or per output) is in the joints' order.
      const labels = t.labels && t.labels.length === t.per_frame ? t.labels
        : t.per_frame === outs.length ? outs : t.per_frame === joints.length ? joints : null;
      for (let k = 0; k < t.per_frame; k++) {
        const lab = labels ? clean(labels[k]) : '';
        let e;
        if (IMU.test(t.name)) {
          const torso = /torso|chest|head/.test(t.name);
          e = entity(torso ? 'torso IMU' : 'pelvis IMU', () => ({ part: 'imu', label: torso ? 'torso IMU' : 'pelvis IMU', d: torso ? -0.045 : 0.045, y: torso ? 0.29 : 0.52, chip: true }));
        } else if (lab && (joints.includes(lab) || spot(lab))) e = named(lab);
        else {
          const side = /^(left|right)_/.exec(lab);
          const name = side ? `${side[1]} ${t.name.replace(/s$/, '')}` : t.name.replace(/_/g, ' ');
          e = entity(name, box('command', name));
        }
        const rows = [];
        for (let h = 0; h < t.history; h++) rows.push(t.offset + h * t.per_frame + k);
        e.terms.push({ name: t.name, label: labels ? labels[k] : `${k}`, rows });
        e.rows.push(...rows);
      }
    }
    outs.forEach((o, j) => named(clean(o)).outs.push(j));
    joints.forEach((n, j) => { if (byId[n]) byId[n].joint = j; });
    list.sort((a, b) => PARTS.indexOf(a.part) - PARTS.indexOf(b.part) || a.d - b.d);
    const tone = {};
    const span = (key) => { let at = 0; for (const e of list) { e[`${key}At`] = at; at += e[key].length; } return at; };
    list.forEach((e) => { const i = tone[e.part] = (tone[e.part] ?? -1) + 1; e.color = e.tip != null ? TOUCH : lighten(COLORS[e.part], [0, 0.28, 0.52][i % 3]); });
    const inOrder = list.flatMap((e) => e.rows), outOrder = list.flatMap((e) => e.outs);
    if (span('rows') !== nIn || span('outs') !== nOut || new Set(inOrder).size !== nIn) return null; // not this network
    return { list, nIn, nOut, inOrder, outOrder, withIn: list.filter((e) => e.rows.length), withOut: list.filter((e) => e.outs.length) };
  }

  function lighten(hex, f) {
    const n = parseInt(hex.slice(1), 16);
    return `rgb(${[16, 8, 0].map((s) => { const v = (n >> s) & 255; return Math.round(v + (255 - v) * f); }).join(',')})`;
  }

  // Room the wiring needs: {bus: height under the puppet, left, right: beside the columns}
  function room(m) {
    return { bus: m.list.length * TRACK + 22, left: m.withIn.length * TRACK + LABEL + 14, right: m.withOut.length * TRACK + LABEL + 14 };
  }

  // Every part keeps its name, however few neurons it has: names are pushed apart to GAP px and a
  // short lead joins each with its neurons.
  function spread(want, top, bot) {
    const gap = Math.min(GAP, (bot - top) / want.length), y = want.slice();
    for (let i = 0; i < y.length; i++) y[i] = Math.max(y[i], i ? y[i - 1] + gap : top + gap / 2);
    for (let i = y.length - 1; i >= 0; i--) y[i] = Math.min(y[i], i < y.length - 1 ? y[i + 1] - gap : bot - gap / 2);
    return y;
  }

  // Pixel geometry. g: {w, h: puppet's height, xIn, xOut, top, bot: the columns'}
  function layout(m, g) {
    const cx = g.w / 2, hw = (g.w / 2) * 0.985;
    const X = (d) => cx + d * hw, Y = (y) => 6 + y * (g.h - 10);
    const busTop = g.h + 6, N = m.list.length, H = g.bot - g.top;
    const wires = [];
    const mid = (key, n) => (e) => g.top + (e[`${key}At`] + e[key].length / 2) / n * H;
    const inLab = spread(m.withIn.map(mid('rows', m.nIn)), g.top, g.bot), outLab = spread(m.withOut.map(mid('outs', m.nOut)), g.top, g.bot);
    let kIn = 0, kOut = 0;
    m.list.forEach((e, k) => {
      const x = X(e.d), y = Y(e.y), ry = busTop + (N - 1 - k) * TRACK; // the first block = the innermost track
      const w = { e, x, y, ry, color: e.color };
      if (e.rows.length) {
        const c = g.top + (e.rowsAt + e.rows.length / 2) / m.nIn * H;
        w.inY = c; w.inH = e.rows.length / m.nIn * H; w.inLab = inLab[kIn]; w.inX = g.xIn - LABEL - ++kIn * TRACK;
        w.in = chamfer([[x, y], [x, ry], [w.inX, ry], [w.inX, w.inLab], [g.xIn - LEAD, w.inLab], [g.xIn - 3, c]]);
      }
      if (e.outs.length) {
        const c = g.top + (e.outsAt + e.outs.length / 2) / m.nOut * H;
        w.outY = c; w.outH = e.outs.length / m.nOut * H; w.outLab = outLab[kOut]; w.outX = g.xOut + LABEL + ++kOut * TRACK;
        w.out = chamfer([[x, y], [x, ry], [w.outX, ry], [w.outX, w.outLab], [g.xOut + LEAD, w.outLab], [g.xOut + 3, c]]);
      }
      wires.push(w);
    });
    return { g, X, Y, wires, busTop, busBot: busTop + N * TRACK };
  }

  // Corners cut at 45 degrees, with the length along the wire for the pulses.
  function chamfer(p) {
    const out = [p[0]];
    for (let i = 1; i < p.length - 1; i++) {
      const [a, b, c] = [p[i - 1], p[i], p[i + 1]];
      const la = Math.hypot(b[0] - a[0], b[1] - a[1]), lc = Math.hypot(c[0] - b[0], c[1] - b[1]), r = Math.min(CORNER, la / 2, lc / 2);
      if (r < 0.5) { out.push(b); continue; }
      out.push([b[0] + (a[0] - b[0]) / la * r, b[1] + (a[1] - b[1]) / la * r], [b[0] + (c[0] - b[0]) / lc * r, b[1] + (c[1] - b[1]) / lc * r]);
    }
    out.push(p[p.length - 1]);
    const len = [0];
    for (let i = 1; i < out.length; i++) len.push(len[i - 1] + Math.hypot(out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1]));
    return { p: out, len, total: len[len.length - 1] };
  }
  function along(path, s) {
    let i = 1;
    while (i < path.len.length - 1 && path.len[i] < s) i++;
    const f = (s - path.len[i - 1]) / Math.max(1e-6, path.len[i] - path.len[i - 1]);
    const a = path.p[i - 1], b = path.p[i];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  }
  function trace(ctx, path) { ctx.beginPath(); path.p.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); }

  function body(ctx, lay, ink) {
    const { X, Y, g } = lay, u = g.h / 280;
    const limb = (pts, width, color) => {
      ctx.lineCap = ctx.lineJoin = 'round';
      for (const [wd, al] of [[width + 2, 0.75], [width, 1]]) {
        ctx.lineWidth = wd * u; ctx.globalAlpha = al;
        ctx.strokeStyle = wd > width ? color : ink.body;
        ctx.beginPath(); pts.forEach(([d, y], i) => (i ? ctx.lineTo(X(d), Y(y)) : ctx.moveTo(X(d), Y(y)))); ctx.stroke();
      }
      ctx.globalAlpha = 0.16; ctx.strokeStyle = color; ctx.stroke(); ctx.globalAlpha = 1;
    };
    const shape = (color, draw) => {
      ctx.beginPath(); draw(); ctx.fillStyle = ink.body; ctx.fill();
      ctx.globalAlpha = 0.16; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 0.75;
      ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke(); ctx.globalAlpha = 1;
    };
    for (const s of [-1, 1]) {
      const n = s < 0 ? 'left' : 'right', leg = COLORS[`${n}_leg`], arm = COLORS[`${n}_arm`], hand = COLORS[`${n}_hand`];
      limb([[s * 0.09, 0.56], [s * 0.165, 0.75], [s * 0.222, 0.9]], 24, leg);
      limb([[s * 0.222, 0.94], [s * 0.275, 0.95]], 17, leg);
      limb([[s * 0.28, 0.27], [s * 0.45, 0.31], [s * 0.6, 0.31]], 24, arm);
      for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky']) limb([[s * FINGER[f], 0.36], [s * FINGER[f], f === 'thumb' ? 0.7 : 0.76]], f === 'thumb' ? 20 : 17, hand);
      shape(hand, () => ctx.roundRect(Math.min(X(s * 0.64), X(s * 0.965)), Y(0.2), Math.abs(X(0.965) - X(0.64)), Y(0.44) - Y(0.2), 14 * u));
    }
    limb([[0, 0.16], [0, 0.24]], 20, COLORS.trunk);
    shape(COLORS.trunk, () => { ctx.moveTo(X(-0.25), Y(0.21)); ctx.lineTo(X(0.25), Y(0.21)); ctx.lineTo(X(0.09), Y(0.43)); ctx.lineTo(X(0.12), Y(0.6)); ctx.lineTo(X(-0.12), Y(0.6)); ctx.lineTo(X(-0.09), Y(0.43)); ctx.closePath(); });
    shape(COLORS.trunk, () => ctx.ellipse(X(0), Y(0.1), 27 * u, Y(0.18) - Y(0.1), 0, 0, 2 * Math.PI));
    ctx.fillStyle = ink.muted; ctx.font = `600 ${Math.max(9, Math.min(12, 11 * u))}px -apple-system, sans-serif`; ctx.textAlign = 'center';
    if (g.h > 150) { ctx.fillText('LEFT HAND', X(-0.8), Y(0.14)); ctx.fillText('RIGHT HAND', X(0.8), Y(0.14)); }
    ctx.textAlign = 'start';
  }

  // values: e.id -> {in: 0..1, out: -1..1 | null}; focus: e.id lit while the rest fades.
  function draw(ctx, lay, values, focus, ink) {
    const { wires, g } = lay;
    body(ctx, lay, ink);
    if (g.h > 150 && wires.some((w) => w.e.tip != null)) {
      ctx.font = '600 10px -apple-system, sans-serif'; ctx.textAlign = 'center'; ctx.fillStyle = TOUCH;
      for (const s of [-1, 1]) ctx.fillText('■ fingertip pressure', lay.X(s * 0.8), lay.Y(0.33));
      ctx.textAlign = 'start';
    }
    const on = (w) => !focus || focus === w.e.id;
    ctx.lineCap = 'butt'; ctx.lineJoin = 'round';
    for (const pass of focus ? [false, true] : [true]) for (const w of wires) {
      if (on(w) !== pass) continue;
      ctx.strokeStyle = w.color; ctx.lineWidth = focus && pass ? 2.4 : 1.15;
      ctx.globalAlpha = pass ? (focus ? 1 : 0.72) : 0.1;
      if (w.in) trace(ctx, w.in);
      if (w.out) trace(ctx, w.out);
    }
    for (const w of wires) {
      const v = values[w.e.id] || {}, lit = on(w);
      ctx.globalAlpha = lit ? 1 : 0.25;
      ctx.fillStyle = w.color;
      if (w.in && w.out) { ctx.beginPath(); ctx.arc(w.x, w.ry, 2, 0, 2 * Math.PI); ctx.fill(); } // a real junction
      // the bracket of its neurons on each column, and its name on the wire
      if (w.in) { ctx.fillRect(g.xIn - 3, w.inY - w.inH / 2 + 0.5, 3, Math.max(1, w.inH - 1)); name(ctx, w.e.label, g.xIn - LEAD - 2, w.inLab, 'right', w.color, ink, focus === w.e.id); }
      if (w.out) { ctx.fillRect(g.xOut, w.outY - w.outH / 2 + 0.5, 3, Math.max(1, w.outH - 1)); name(ctx, w.e.label, g.xOut + LEAD + 2, w.outLab, 'left', w.color, ink, focus === w.e.id); }
      pad(ctx, w, v, ink, lay);
    }
    ctx.globalAlpha = 1;
  }
  function name(ctx, text, x, y, align, color, ink, force) {
    ctx.font = `${force ? '700 11' : '9.5'}px -apple-system, sans-serif`;
    const t = text.length > 15 ? `${text.slice(0, 14)}…` : text, tw = ctx.measureText(t).width;
    ctx.fillStyle = ink.bg; ctx.fillRect(align === 'right' ? x - tw - 3 : x - 3, y - 5, tw + 6, 10);
    ctx.fillStyle = force ? ink.ink : color; ctx.textAlign = align; ctx.fillText(t, x, y + 3.5); ctx.textAlign = 'start';
  }
  function pad(ctx, w, v, ink, lay) {
    const { e, x, y } = w, u = Math.max(0.75, Math.min(1.4, lay.g.h / 280));
    if (e.box || e.chip) {
      ctx.font = `600 ${e.chip ? 8.5 : 10}px -apple-system, sans-serif`;
      const tw = e.chip ? 24 : Math.max(46, ctx.measureText(e.label).width + 12), th = e.chip ? 13 : 19;
      ctx.beginPath(); ctx.roundRect(x - tw / 2, y - th / 2, tw, th, 3);
      ctx.fillStyle = ink.bg; ctx.fill(); ctx.save(); ctx.globalAlpha *= 0.15 + 0.5 * (v.in || 0); ctx.fillStyle = w.color; ctx.fill(); ctx.restore();
      ctx.strokeStyle = w.color; ctx.lineWidth = 1.3; ctx.stroke();
      ctx.fillStyle = ink.ink; ctx.textAlign = 'center'; ctx.fillText(e.chip ? 'IMU' : e.label, x, y + 3.5); ctx.textAlign = 'start';
      return;
    }
    if (e.tip != null) { // pressure: the pad of the fingertip itself, filled as it presses
      const tw = Math.max(13, 17 * u), th = Math.max(8, 13 * u), tx = lay.X(e.tip);
      ctx.beginPath(); ctx.roundRect(tx - tw / 2, y - th / 2, tw, th, 3);
      ctx.fillStyle = ink.bg; ctx.fill();
      ctx.save(); ctx.globalAlpha *= Math.min(1, 0.12 + (v.in || 0)); ctx.fillStyle = w.color; ctx.fill(); ctx.restore();
      ctx.strokeStyle = w.color; ctx.lineWidth = 1.8; ctx.stroke();
      return;
    }
    // A joint: filled by what the network orders it (orange one way, teal the other). A touch
    // sensor (no order): filled by what it feels.
    const sensor = !e.outs.length, r = (sensor ? 3.2 : 4.2) * u;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = ink.bg; ctx.fill();
    const a = sensor ? v.in || 0 : Math.abs(v.out || 0);
    ctx.save(); ctx.globalAlpha *= Math.min(1, 0.1 + a); ctx.fillStyle = sensor ? '#ffe66b' : (v.out || 0) >= 0 ? '#ff7a3d' : '#4fd1c1'; ctx.fill(); ctx.restore();
    ctx.strokeStyle = w.color; ctx.lineWidth = 1.6; ctx.stroke();
  }

  // What travels: sensor signals down to the input, orders back from the output to the joint.
  function pulses(ctx, lay, values, focus, now) {
    ctx.fillStyle = '#ffffff';
    lay.wires.forEach((w, i) => {
      if (focus && focus !== w.e.id) return;
      const v = values[w.e.id] || {};
      for (const [path, a, back] of [[w.in, v.in || 0, false], [w.out, Math.abs(v.out || 0), true]]) {
        if (!path || (a < 0.2 && !focus)) continue;
        const s = (now * 0.16 + i * 97) % path.total;
        const [x, y] = along(path, back ? path.total - s : s);
        ctx.globalAlpha = 0.35 + 0.6 * Math.min(1, a);
        ctx.beginPath(); ctx.arc(x, y, 1.1 + 1.2 * Math.min(1, a), 0, 2 * Math.PI); ctx.fill();
      }
    });
    ctx.globalAlpha = 1;
  }

  // The entity under the mouse: a pad, a neuron's label or bracket, or any stretch of its wire.
  function hit(lay, x, y) {
    let best = null, d = 9;
    for (const w of lay.wires) { const q = Math.hypot(w.x - x, w.y - y) - (w.e.box ? 16 : 0); if (q < d) { d = q; best = w; } }
    if (best) return best.e;
    const g = lay.g;
    if (y >= g.top && y <= g.bot) {
      for (const w of lay.wires) {
        if (w.in && x > g.xIn - LABEL && x < g.xIn && Math.abs(y - w.inLab) <= GAP / 2) return w.e;
        if (w.out && x < g.xOut + LABEL && x > g.xOut && Math.abs(y - w.outLab) <= GAP / 2) return w.e;
      }
    }
    d = 2.5;
    for (const w of lay.wires) for (const path of [w.in, w.out]) {
      if (!path) continue;
      for (let i = 1; i < path.p.length; i++) {
        const [ax, ay] = path.p[i - 1], [bx, by] = path.p[i], L2 = (bx - ax) ** 2 + (by - ay) ** 2 || 1;
        const f = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2));
        const q = Math.hypot(ax + f * (bx - ax) - x, ay + f * (by - ay) - y);
        if (q < d) { d = q; best = w; }
      }
    }
    return best && best.e;
  }

  return { COLORS, build, room, layout, draw, pulses, hit };
})();
