// The family tree of the policies (José, 2026-12-15): each dot is a neural network, each line the
// training that made it out of its parent, like the map of prerequisites of a degree. Time runs to
// the right; the branch that went furthest is the straight line on top, the others leave it and
// come back where two networks were mixed. The colour is the course (curriculum chapter).
// Pure drawing: data in (ControlService.policy_lineage), SVG/DOM out; lab.js owns the state.

window.Lineage = (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const COLORS = ['#e8c23a', '#7fcf4a', '#4fd1c1', '#4f9dff', '#c77dff', '#ff7a3d', '#ff5d8f'];
  const COL = 34, ROW = 34, PAD = 18;
  const svg = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const div = (cls, text, parent) => {
    const e = document.createElement('div'); e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  // "g1edu_antagonist_point_volume_v8" -> "point_volume v8"
  function title(name) {
    return (name || '').replace(/^g1edu_(antagonist_)?/, '').replace(/_(v\d+(?:_\d+)?)$/, (m, v) => ` ${v.replace('_', '.')}`);
  }
  // Under a dot there is room for a few letters: the row already says the course.
  function tag(nd) {
    const s = title(nd.name);
    const tut = /_tutor(\d+)$/.exec(nd.name);
    if (tut || /^tutor/.test(s)) return 'tutor';
    if (nd.kind === 'origin') return s.replace(/^g1edu_/, '').split('_')[0].slice(0, 6);
    const v = / (v[\d.]+)$/.exec(s);
    if (v) return v[1];
    if (nd.kind === 'run') return s.split('_')[0].slice(0, 6);
    if (nd.kind === 'external' && /^kaggle/.test(s)) return 'kaggle';
    return s.split('_').pop().slice(0, 6);
  }

  // Which dot stands for a policy: its own, or the lesson a live cut belongs to.
  function nodeOf(nodes, name) {
    return nodes.find((n) => n.name === name) || nodes.find((n) => (n.cuts || []).some((c) => c.name === name)) || null;
  }

  function ancestors(byName, nd) {
    const seen = new Set(), todo = nd ? [nd] : [];
    while (todo.length) {
      const n = todo.pop();
      if (seen.has(n.name)) continue;
      seen.add(n.name);
      for (const p of n.parents) if (byName[p.name]) todo.push(byName[p.name]);
    }
    return seen;
  }

  // x = longest way from the origin; y = the lane: a child keeps its first parent's lane when it
  // is the one whose line goes furthest, any other opens the first lane free for as long as it lasts.
  function layout(nodes, courses) {
    const byName = Object.fromEntries(nodes.map((n) => [n.name, n]));
    const kids = {}, depth = {}, size = {}, at = {}, heir = {}, lanes = [];
    nodes.forEach((n) => n.parents.forEach((p) => (kids[p.name] = kids[p.name] || []).push(n)));
    const dep = (n, path = new Set()) => {
      if (n.name in depth) return depth[n.name];
      if (path.has(n.name)) return 0;
      path.add(n.name);
      const d = n.parents.length ? 1 + Math.max(...n.parents.map((p) => dep(byName[p.name], path))) : 0;
      path.delete(n.name);
      return (depth[n.name] = d);
    };
    nodes.forEach((n) => dep(n));
    const order = [...nodes].sort((a, b) => depth[a.name] - depth[b.name]);
    const below = (n) => (kids[n.name] || []).filter((k) => k.parents[0].name === n.name);
    for (const n of [...order].reverse()) size[n.name] = 1 + Math.max(0, ...below(n).map((k) => size[k.name]));
    for (const n of nodes) heir[n.name] = below(n).sort((a, b) => size[b.name] - size[a.name] || a.created - b.created)[0];
    // A branch = a node and its line of heirs, placed whole, longest first.
    const branch = (n) => { const out = []; for (let k = n; k && !out.includes(k); k = heir[k.name]) out.push(k); return out; };
    const heads = order.filter((n) => !n.parents.length || heir[n.parents[0].name] !== n)
      .sort((a, b) => size[b.name] - size[a.name] || depth[a.name] - depth[b.name]);
    for (const h of heads) {
      const line = branch(h), tail = line[line.length - 1];
      const from = h.parents.length ? depth[h.parents[0].name] + 0.5 : depth[h.name] - 0.5;
      const to = Math.max(depth[tail.name], ...(kids[tail.name] || []).map((k) => depth[k.name] - 0.5)) + 0.4;
      let lane = lanes.findIndex((taken) => taken.every(([a, b]) => to < a || from > b));
      if (lane < 0) lane = lanes.push([]) - 1;
      lanes[lane].push([from, to]);
      line.forEach((n) => { at[n.name] = { x: depth[n.name], lane }; });
    }
    const used = courses.map((c, i) => ({ ...c, color: COLORS[i % COLORS.length] })).filter((c) => nodes.some((n) => c.stages.includes(n.stage)));
    const color = (n) => (used.find((c) => c.stages.includes(n.stage)) || { color: '#8e9aa6' }).color;
    // A second parent whose own lane goes on without this child reaches it over the top.
    const over = (p, n) => { const h = heir[p.name]; return !!(h && h !== n && depth[n.name] - depth[p.name] > 1); };
    const bus = nodes.some((n) => n.parents.slice(1).some((p) => over(byName[p.name], n)));
    return { byName, at, lanes: lanes.length, courses: used, color, over, bus, cols: 1 + Math.max(0, ...Object.values(depth)) };
  }

  function hint(n) {
    const f = n.fitness || {};
    const what = { origin: 'where this family starts', train: 'trained', merge: 'mix of two networks', distill: 'copied from its teachers', external: 'network kept outside the policies', run: n.running ? 'TRAINING NOW' : 'training that beat nothing, or was stopped: only its live cuts' }[n.kind] || n.kind;
    const par = n.parents.map((p) => title(p.name) + (p.weight != null ? ` × ${p.weight}` : '')).join(' + ');
    return [title(n.name), `${what}${par ? ` · from ${par}` : ''}`,
      f.score != null ? `exam ${f.score.toFixed(2)} (lower is better) · hand ${Math.round((f.hand_m || 0) * 100)} cm · falls ${((f.fall_rate || 0) * 100).toFixed(1)}%` : '',
      n.via, n.note, clickable(n) ? 'Click: select it' : ''].filter(Boolean).join('\n');
  }
  const clickable = (n) => n.policy || (n.cuts || []).length > 0;
  const target = (n) => (n.policy ? n.name : n.cuts[n.cuts.length - 1].name);

  function mark(g, n, x, y, color, selected) {
    const hollow = n.kind === 'run' || n.kind === 'external' || !n.policy;
    const r = selected ? 8 : 5.5;
    const look = { fill: hollow ? 'var(--bg)' : color, stroke: color, 'stroke-width': 2 };
    if (n.kind === 'merge') svg('path', { d: `M${x} ${y - r - 1.5}L${x + r + 1.5} ${y}L${x} ${y + r + 1.5}L${x - r - 1.5} ${y}Z`, ...look }, g);
    else if (n.kind === 'distill') svg('rect', { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 1.5, ...look }, g);
    else svg('circle', { cx: x, cy: y, r, ...look }, g);
    if (n.running) svg('circle', { cx: x, cy: y, r: 9, class: 'lin-live' }, g);
    if (selected) svg('circle', { cx: x, cy: y, r: 13, class: 'lin-sel' }, g);
  }

  // The whole tree. opts: {courses: [{title, stages}], active, onPick(name)}
  function drawTree(box, nodes, opts) {
    const keep = box.querySelector('.lin-scroll');
    const left = keep ? keep.scrollLeft : null, was = box.dataset.sel;
    box.innerHTML = '';
    const lay = layout(nodes, opts.courses), sel = nodeOf(nodes, opts.active), path = sel ? ancestors(lay.byName, sel) : new Set(nodes.map((n) => n.name)); // none selected here: all lit
    const W = lay.cols * COL + 2 * PAD, top = lay.bus ? 22 : 0, H = lay.lanes * ROW + top + 8;
    const X = (n) => PAD + lay.at[n.name].x * COL, Y = (n) => top + lay.at[n.name].lane * ROW + 16;
    const legend = div('lin-courses', null, box), scroll = div('lin-scroll', null, box);
    for (const c of lay.courses) {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'lin-course'; b.style.setProperty('--c', c.color); b.textContent = c.title;
      b.title = `Go to where ${c.title} starts`;
      b.onclick = () => scroll.scrollTo({ left: Math.min(...nodes.filter((n) => c.stages.includes(n.stage)).map(X)) - 60, behavior: 'smooth' });
      legend.appendChild(b);
    }
    const s = svg('svg', { width: W, height: H, role: 'group', 'aria-label': 'Family tree of the policies' }, scroll);
    const back = svg('g', {}, s), front = svg('g', {}, s), dots = svg('g', {}, s);
    for (const n of nodes) {
      n.parents.forEach((p, i) => {
        const a = lay.byName[p.name], x1 = X(a), y1 = Y(a), x2 = X(n), y2 = Y(n), on = path.has(n.name);
        // The first parent turns at once and runs on the child's lane; another one joins at the end.
        const bend = (xa, ya, yb) => `C${xa + COL * 0.5} ${ya} ${xa + COL * 0.4} ${yb} ${xa + COL * 0.9} ${yb}`;
        const d = i > 0 && lay.over(a, n) ? `M${x1} ${y1}${bend(x1, y1, 6)}H${x2 - COL * 0.9}${bend(x2 - COL * 0.9, 6, y2)}L${x2} ${y2}`
          : y1 === y2 ? `M${x1} ${y1}H${x2}`
            : i === 0 ? `M${x1} ${y1}${bend(x1, y1, y2)}H${x2}`
              : `M${x1} ${y1}H${x2 - COL * 0.9}${bend(x2 - COL * 0.9, y1, y2)}L${x2} ${y2}`;
        svg('path', { d, class: `lin-edge${on ? ' on' : ''}${n.kind === 'run' ? ' run' : ''}${i > 0 ? ' second' : ''}`, stroke: lay.color(i > 0 ? a : n) }, on ? front : back);
      });
    }
    for (const n of nodes) {
      const can = clickable(n), x = X(n), y = Y(n);
      const g = svg('g', { class: `lin-node${path.has(n.name) ? ' on' : ''}${can ? ' can' : ''}` }, dots);
      svg('title', {}, g).textContent = hint(n);
      svg('rect', { x: x - COL / 2, y: y - 15, width: COL, height: ROW, fill: 'transparent' }, g);
      mark(g, n, x, y, lay.color(n), n === sel);
      svg('text', { x, y: y + 20, class: 'lin-tag' }, g).textContent = tag(n);
      if (can) {
        g.setAttribute('tabindex', '0'); g.setAttribute('role', 'button'); g.setAttribute('aria-label', title(n.name));
        g.onclick = () => opts.onPick(target(n));
        g.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); opts.onPick(target(n)); } };
      }
    }
    div('lin-key', `● trained   ◆ mix of two   ■ copied from a teacher   ○ no policy came out of it${sel ? '   ·   bright line: where the selected one comes from' : ''}`, box);
    box.dataset.sel = sel ? sel.name : '';
    // A redraw keeps the place; a new selection comes into view.
    scroll.scrollLeft = left != null && was === box.dataset.sel ? left : (sel ? X(sel) - scroll.clientWidth * 0.7 : W);
  }

  // Folded: the branch of the selected policy only, oldest to newest, and its children.
  function drawBranch(box, nodes, opts) {
    box.innerHTML = ''; box.dataset.sel = '';
    const byName = Object.fromEntries(nodes.map((n) => [n.name, n])), sel = nodeOf(nodes, opts.active);
    const line = div('lin-branch', null, box);
    if (!sel) { line.textContent = 'the policy driving is not in this tree'; return; }
    const chain = [];
    for (let n = sel; n && !chain.includes(n); n = n.parents[0] && byName[n.parents[0].name]) chain.unshift(n);
    const chip = (n) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = `lin-chip${n === sel ? ' on' : ''}${n.running ? ' live' : ''}`;
      b.textContent = `${{ merge: '◆ ', distill: '■ ', run: '○ ', external: '○ ' }[n.kind] || ''}${title(n.name)}`;
      b.title = hint(n); b.disabled = !clickable(n);
      b.onclick = () => opts.onPick(target(n));
      line.appendChild(b);
    };
    const shown = chain.slice(-5);
    if (chain.length > shown.length) div('lin-more', `${chain.length - shown.length} before →`, line);
    shown.forEach((n, i) => { if (i) div('lin-more', '→', line); chip(n); });
    const kids = nodes.filter((n) => n.parents.some((p) => p.name === sel.name));
    if (kids.length) { div('lin-more', kids.length > 1 ? '⇉' : '→', line); kids.forEach(chip); }
  }

  return { title, nodeOf, drawTree, drawBranch };
})();
