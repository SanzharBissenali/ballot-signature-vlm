// Charts for the project page: plain SVG, no libraries. Data: window.RESULTS (static/data/results.js).
// Colours follow the deck (ExpertLens chart palette): one colour per model family, light tint = zero-shot,
// hatched = + GRPO, orange = API models.
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const FAM = {   // fallbacks; the live colours come from the --c-* variables in site.css (palette block)
    inkling: ['#e91e63', '#ffcbe1'], qwen9b: ['#238cc4', '#bcd8ec'], qwen4b: ['#8753b5', '#dcccec'],
    qwen2b: ['#2e7d32', '#a9d3ad'], api: ['#e67e22', '#f8d2a0'],
  };
  function readPalette() {
    const cs = getComputedStyle(document.documentElement);
    for (const f in FAM) {
      const solid = cs.getPropertyValue(`--c-${f}`).trim(), light = cs.getPropertyValue(`--c-${f}-light`).trim();
      if (solid) FAM[f][0] = solid;
      if (light) FAM[f][1] = light;
    }
  }
  const SHORT = {
    'Inkling 2 Mini + LoRA': 'Inkling + LoRA', 'Qwen3.5-9B + LoRA + GRPO': '9B + LoRA + GRPO',
    'Qwen3.5-9B + LoRA': '9B + LoRA', 'Qwen3.5-4B + LoRA': '4B + LoRA', 'Qwen3.5-2B + LoRA + GRPO': '2B + LoRA + GRPO',
    'Qwen3.5-2B + LoRA': '2B + LoRA', 'GPT-6 Luna': 'GPT-6 Luna', 'Claude Haiku 5.5': 'Claude Haiku',
    'Inkling 2 Mini zero-shot': 'Inkling zero-shot', 'Qwen3.5-9B zero-shot': '9B zero-shot',
    'Qwen3.5-4B zero-shot': '4B zero-shot', 'Qwen3.5-2B zero-shot': '2B zero-shot',
  };
  const R = () => window.RESULTS;
  const sys = tag => R().systems.find(s => s.tag === tag);
  const color = s => (s.kind === 'zs' ? FAM[s.base][1] : FAM[s.base][0]);

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function svgFor(container, w, h) {
    container.innerHTML = '';
    readPalette();
    const s = el('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: 'chart', role: 'img' }, container);
    const defs = el('defs', {}, s);
    for (const f in FAM) {  // white hatch over the family colour (GRPO)
      const p = el('pattern', { id: `hatch-${f}-${container.id}`, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
      el('rect', { width: 6, height: 6, fill: FAM[f][0] }, p);
      el('line', { x1: 0, y1: 0, x2: 0, y2: 6, stroke: '#fff', 'stroke-width': 2.2 }, p);
    }
    const hatch = el('pattern', { id: `county-${container.id}`, width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
    el('line', { x1: 0, y1: 0, x2: 0, y2: 7, stroke: '#c4c4c4', 'stroke-width': 1 }, hatch);
    return s;
  }
  function text(parent, x, y, str, cls, anchor) {
    const t = el('text', { x, y, class: cls || '', 'text-anchor': anchor || 'start' }, parent);
    t.textContent = str;
    return t;
  }
  function tween(dur, fn) {  // fn(t in 0..1), eased
    const t0 = performance.now();
    const ease = t => 1 - Math.pow(1 - t, 3);
    const step = now => { const t = Math.min(1, (now - t0) / dur); fn(ease(t)); if (t < 1) requestAnimationFrame(step); };
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) fn(1); else requestAnimationFrame(step);
  }
  const narrow = c => c.clientWidth < 520;
  const label = (s, c) => (narrow(c) ? SHORT[s.label] : s.label);

  // ---------- AUC bars (sorted, CI whiskers, animated between test sets) ----------
  function aucBars(container, setKey, opts = {}) {
    const W = container.clientWidth, isN = narrow(container);
    const filter = opts.filter || (() => true);
    const rows = Object.entries(R().auc[setKey]).map(([tag, v]) => ({ s: sys(tag), v })).filter(r => filter(r.s))
      .sort((a, b) => b.v[0] - a.v[0]);
    const rowH = isN ? 24 : 27, top = 6, labW = isN ? 112 : 182, right = 46, axisH = 34;
    const H = top + rows.length * rowH + axisH;
    const svg = svgFor(container, W, H);
    const x0 = labW, x1 = W - right, lo = 0.5, hi = 1.0;
    const X = v => x0 + (Math.max(lo, v) - lo) / (hi - lo) * (x1 - x0);
    const g = el('g', {}, svg);
    const tiny = W < 320, ticks = tiny ? [0.5, 1.0] : [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
    ticks.forEach(t => {
      el('line', { x1: X(t), x2: X(t), y1: top - 2, y2: top + rows.length * rowH, class: 'grid' }, g);
      text(g, X(t), top + rows.length * rowH + 15, tiny ? String(t) : t.toFixed(1), 'tick', 'middle');
    });
    text(g, (x0 + x1) / 2, H - 3, tiny || isN ? 'AUC' : 'AUC (0.5 = coin flip, 1 = perfect)', 'axis', 'middle');
    const prev = container._prev || {};
    const now = {};
    rows.forEach((r, i) => {
      const y = top + i * rowH, s = r.s, [v, l, h] = r.v;
      const fill = s.kind === 'grpo' ? `url(#hatch-${s.base}-${container.id})` : color(s);
      const row = el('g', { class: 'row' }, g);
      text(row, x0 - 8, y + rowH / 2 + 4, label(s, container), 'lab' + (s.kind === 'zs' ? ' lab-zs' : ''), 'end');
      const bar = el('rect', { x: X(lo), y: y + 4, height: rowH - 8, width: 0, fill }, row);
      const ci = el('line', { y1: y + rowH / 2, y2: y + rowH / 2, class: 'ci' }, row);
      const c1 = el('line', { y1: y + rowH / 2 - 4, y2: y + rowH / 2 + 4, class: 'ci' }, row);
      const c2 = el('line', { y1: y + rowH / 2 - 4, y2: y + rowH / 2 + 4, class: 'ci' }, row);
      const val = text(row, 0, y + rowH / 2 + 4, v.toFixed(3), 'val');
      const tip = el('title', {}, row); tip.textContent = `${s.label}: AUC ${v.toFixed(3)} (95% CI ${l.toFixed(2)}–${h.toFixed(2)})`;
      const p = prev[s.tag] || { v: lo, l: lo, h: lo };
      now[s.tag] = { v, l, h };
      tween(opts.instant ? 1 : 650, t => {
        const vv = p.v + (v - p.v) * t, ll = p.l + (l - p.l) * t, hh = p.h + (h - p.h) * t;
        bar.setAttribute('width', Math.max(0, X(vv) - X(lo)));
        ci.setAttribute('x1', X(ll)); ci.setAttribute('x2', X(hh));
        c1.setAttribute('x1', X(ll)); c1.setAttribute('x2', X(ll));
        c2.setAttribute('x1', X(hh)); c2.setAttribute('x2', X(hh));
        val.setAttribute('x', X(hh) + 5);
      });
    });
    container._prev = now;
  }

  // ---------- zero-shot -> fine-tuned arrows, API models as reference lines ----------
  function fineTuneArrows(container, setKey) {
    const W = container.clientWidth, isN = narrow(container), A = R().auc[setKey];
    const bases = [['inkling', 'Inkling 2 Mini'], ['qwen9b', 'Qwen3.5-9B'], ['qwen4b', 'Qwen3.5-4B'], ['qwen2b', 'Qwen3.5-2B']];
    const rows = bases.map(([b, name]) => {
      const zs = R().systems.find(s => s.base === b && s.kind === 'zs'), ft = R().systems.find(s => s.base === b && s.kind === 'sft');
      return { b, name, zs: A[zs.tag], ft: A[ft.tag] };
    }).filter(r => r.ft);
    const apis = R().systems.filter(s => s.kind === 'api' && A[s.tag]);
    const rowH = isN ? 40 : 44, top = 34, labW = isN ? 88 : 120, right = isN ? 46 : 52, axisH = 34;
    const H = top + rows.length * rowH + axisH;
    const svg = svgFor(container, W, H);
    const x0 = labW, x1 = W - right, lo = 0.5, hi = 1.0, X = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
    for (let t = 0.5; t <= 1.0001; t += 0.1) {
      el('line', { x1: X(t), x2: X(t), y1: top - 6, y2: top + rows.length * rowH, class: 'grid' }, svg);
      text(svg, X(t), top + rows.length * rowH + 15, t.toFixed(1), 'tick', 'middle');
    }
    text(svg, (x0 + x1) / 2, H - 3, 'AUC', 'axis', 'middle');
    apis.forEach((s, k) => {
      const v = A[s.tag][0];
      el('line', { x1: X(v), x2: X(v), y1: top - 6, y2: top + rows.length * rowH, class: 'ref' + (k ? ' ref2' : '') }, svg);
      text(svg, X(v), k ? 24 : 11, `${isN ? SHORT[s.label] : s.label} ${v.toFixed(2)}`, 'ref-lab', 'middle');
    });
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2, c = FAM[r.b][0];
      text(svg, x0 - 10, y + 4, r.name, 'lab', 'end');
      if (!r.zs) {
        el('circle', { cx: X(r.ft[0]), cy: y, r: 6, fill: c }, svg);
        text(svg, X(r.ft[0]) + 10, y + 4, `${r.ft[0].toFixed(3)} (zero-shot not run)`, 'val');
        return;
      }
      const line = el('line', { x1: X(r.zs[0]), x2: X(r.zs[0]), y1: y, y2: y, stroke: c, 'stroke-width': 2.5 }, svg);
      el('circle', { cx: X(r.zs[0]), cy: y, r: 5.5, fill: '#fff', stroke: c, 'stroke-width': 2 }, svg);
      const head = el('path', { d: '', fill: c }, svg);
      const dot = el('circle', { cx: X(r.zs[0]), cy: y, r: 6.5, fill: c }, svg);
      text(svg, X(r.zs[0]) - 9, y + 4, r.zs[0].toFixed(2), 'val val-zs', 'end');
      const v = text(svg, 0, y + 4, r.ft[0].toFixed(3), 'val val-ft');
      const tip = el('title', {}, svg); tip.textContent = `${r.name}: zero-shot ${r.zs[0].toFixed(3)} → fine-tuned ${r.ft[0].toFixed(3)}`;
      tween(900 + i * 120, t => {
        const xv = X(r.zs[0] + (r.ft[0] - r.zs[0]) * t);
        line.setAttribute('x2', xv - 6); dot.setAttribute('cx', xv);
        head.setAttribute('d', `M${xv - 13},${y - 5} L${xv - 5},${y} L${xv - 13},${y + 5} Z`);
        v.setAttribute('x', xv + 10); v.style.opacity = t;
      });
    });
  }

  // ---------- workload: share sent to a person vs share of forgeries let through ----------
  const WSTYLE = {
    'inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600': [FAM.inkling[0], ''],
    'qwen3.5-9b-lora-r32-lr0.0001-step600': [FAM.qwen9b[0], ''],
    'qwen3.5-9b-grpo-lr2e-05-g8-t128-step240': [FAM.qwen9b[0], '6 4'],
    'gpt-6-luna': [FAM.api[0], ''],
    'claude-haiku-5-5': [FAM.api[0], '6 4'],
  };
  const INK = 'inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600';
  function workloadLines(container, setKey, opts = {}) {
    const W = container.clientWidth, isN = narrow(container), Wd = R().workload, curves = Wd.curves[setKey];
    const H = opts.height || (isN ? 260 : 300), l = 44, r = 14, t = 10, b = 40;
    const svg = svgFor(container, W, H);
    const xmax = 0.20, X = f => l + (xmax - f) / xmax * (W - l - r), Y = p => t + (1 - p) * (H - t - b);  // x reversed
    [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(p => { el('line', { x1: l, x2: W - r, y1: Y(p), y2: Y(p), class: 'grid' }, svg); text(svg, l - 6, Y(p) + 4, Math.round(p * 100), 'tick', 'end'); });
    [0.2, 0.15, 0.1, 0.05, 0.01].forEach(f => { el('line', { x1: X(f), x2: X(f), y1: t, y2: H - b, class: 'grid' }, svg); text(svg, X(f), H - b + 15, Math.round(f * 100), 'tick', 'middle'); });
    el('rect', { x: l, width: W - l - r, y: Y(Wd.counties[1]), height: Y(Wd.counties[0]) - Y(Wd.counties[1]), fill: `url(#county-${container.id})` }, svg);
    text(svg, (l + W - r) / 2, H - 4, 'forgeries the machine lets through (%)', 'axis', 'middle');
    const yl = text(svg, 0, 0, 'signatures a person checks (%)', 'axis', 'middle'); yl.setAttribute('transform', `translate(11 ${(t + H - b) / 2}) rotate(-90)`);
    Object.keys(WSTYLE).forEach(tag => {
      const pts = curves[tag].map((v, i) => `${X(Wd.grid[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
      const pl = el('polyline', { points: pts, fill: 'none', stroke: WSTYLE[tag][0], 'stroke-width': 2.2, 'stroke-dasharray': WSTYLE[tag][1] }, svg);
      const tip = el('title', {}, pl); tip.textContent = sys(tag).label;
    });
    if (opts.dots !== false) {
      [0.01, 0.05].forEach(f => {
        const v = curves[INK][Math.round(f / 0.001)];
        el('circle', { cx: X(f), cy: Y(v), r: 5, fill: FAM.inkling[0] }, svg);
        const lab = text(svg, X(f), Y(v) + 22, `${Math.round(v * 100)}%`, 'dot-lab', 'middle');
        lab.setAttribute('paint-order', 'stroke');
      });
    }
    if (opts.hover) {  // crosshair + readout
      const vline = el('line', { y1: t, y2: H - b, class: 'hover-line', visibility: 'hidden' }, svg);
      const box = container.parentElement.querySelector(opts.readout);
      const show = f => {
        const i = Math.round(f / 0.001);
        vline.setAttribute('x1', X(f)); vline.setAttribute('x2', X(f)); vline.setAttribute('visibility', 'visible');
        box.innerHTML = `<b>${(f * 100).toFixed(1)}%</b> of forgeries let through: ` + Object.keys(WSTYLE).map(tag =>
          `<span><i style="background:${WSTYLE[tag][0]}"></i>${SHORT[sys(tag).label]} ${Math.round(curves[tag][i] * 100)}%</span>`).join('');
      };
      const hit = el('rect', { x: l, y: t, width: W - l - r, height: H - t - b, fill: 'transparent' }, svg);
      const move = e => { const pt = svg.getBoundingClientRect(); const px = (e.touches ? e.touches[0].clientX : e.clientX) - pt.left; show(Math.min(xmax, Math.max(0, xmax * (1 - (px - l) / (W - l - r))))); };
      hit.addEventListener('mousemove', move); hit.addEventListener('touchmove', move, { passive: true });
      show(0.01);
    }
  }
  function workloadSlider(container, setKey, f) {
    const W = container.clientWidth, isN = narrow(container), Wd = R().workload, curves = Wd.curves[setKey];
    const tags = (arguments[3] && arguments[3].tags) || Object.keys(WSTYLE), rowH = 30, top = 8, labW = isN ? 112 : 182, right = 44, H = top + tags.length * rowH + 30;
    const svg = svgFor(container, W, H);
    const X = p => labW + p * (W - labW - right);
    el('rect', { x: X(Wd.counties[0]), width: X(Wd.counties[1]) - X(Wd.counties[0]), y: top - 4, height: tags.length * rowH + 4, fill: `url(#county-${container.id})` }, svg);
    text(svg, (X(0.5) + X(0.8)) / 2, H - 4, 'counties today', 'axis', 'middle');
    [0, 0.25, 0.5, 0.75, 1].forEach(p => text(svg, X(p), top + tags.length * rowH + 14, `${p * 100}%`, 'tick', 'middle'));
    const i = Math.round(f / 0.001);
    tags.forEach((tag, k) => {
      const y = top + k * rowH, v = curves[tag][i], s = sys(tag);
      text(svg, labW - 8, y + rowH / 2 + 4, isN ? SHORT[s.label] : s.label, 'lab', 'end');
      const fill = s.kind === 'grpo' ? `url(#hatch-${s.base}-${container.id})` : FAM[s.base][0];
      el('rect', { x: X(0), y: y + 6, width: X(v) - X(0), height: rowH - 12, fill }, svg);
      text(svg, X(v) + 6, y + rowH / 2 + 4, `${Math.round(v * 100)}%`, 'val');
    });
  }


  // ---------- grouped columns: proprietary (left) | open models zero-shot vs fine-tuned (right) ----------
  // opts: ref (dashed line at the best proprietary AUC), shade (label the two regions), gains (+delta over each pair)
  function groupedColumns(container, setKey, opts = {}) {
    const W = container.clientWidth, isN = narrow(container), A = R().auc[setKey];
    const H = opts.height || (isN ? 290 : 330), l = 48, r = 8, t = opts.shade ? 30 : 16, b = 30;
    const svg = svgFor(container, W, H);
    const lo = 0.5, hi = 1.0, Y = v => t + (hi - Math.max(lo, v)) / (hi - lo) * (H - t - b);
    const apis = ['claude-haiku-5-5', 'gpt-6-luna'];
    const opens = [['qwen2b', 'Qwen3.5-2B', '2B'], ['qwen4b', 'Qwen3.5-4B', '4B'], ['qwen9b', 'Qwen3.5-9B', '9B'], ['inkling', 'Inkling 2 Mini', 'Inkling']]
      .map(([bs, name, short]) => ({ bs, name, short, zs: R().systems.find(s => s.base === bs && s.kind === 'zs').tag, ft: R().systems.find(s => s.base === bs && s.kind === 'sft').tag }))
      .filter(g => A[g.ft] || A[g.zs]);
    // horizontal layout: [api api] gap | [zs ft] [zs ft] ...
    const nBars = apis.length + opens.length * 2, gaps = 1 + opens.length;  // between-group gaps (first one wider)
    const inner = W - l - r, unit = inner / (nBars + gaps * 0.9 + 0.6), bw = unit * 0.92;
    let x = l + unit * 0.3;
    const slots = [];
    apis.forEach(tag => { slots.push({ tag, x, kind: 'api' }); x += unit; });
    const divider = x + unit * 0.45; x += unit * 0.9 * 1.2;
    opens.forEach(g => { slots.push({ tag: g.zs, x, kind: 'zs', g }); x += unit; slots.push({ tag: g.ft, x, kind: 'sft', g }); x += unit + unit * 0.9; });
    // grid + axis
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => { el('line', { x1: l, x2: W - r, y1: Y(v), y2: Y(v), class: 'grid' }, svg); text(svg, l - 6, Y(v) + 4, v.toFixed(1), 'tick', 'end'); });
    const yl = text(svg, 0, 0, isN ? 'AUC' : 'AUC (0.5 = coin flip)', 'axis', 'middle'); yl.setAttribute('transform', `translate(11 ${(t + H - b) / 2}) rotate(-90)`);
    if (opts.shade) {
      el('rect', { x: l, y: t - 22, width: divider - l, height: H - b - t + 22, fill: '#fbf3ec' }, svg).parentNode.insertBefore(svg.lastChild, svg.children[1]);
      el('rect', { x: divider, y: t - 22, width: W - r - divider, height: H - b - t + 22, fill: '#f3f6f8' }, svg).parentNode.insertBefore(svg.lastChild, svg.children[1]);
      text(svg, (l + divider) / 2, t - 8, isN ? 'Proprietary' : 'Proprietary (zero-shot)', 'region region-api', 'middle');
      text(svg, (divider + W - r) / 2, t - 8, isN ? 'Open-weight (ours)' : 'Open-weight: zero-shot vs fine-tuned (ours)', 'region', 'middle');
    }
    el('line', { x1: divider, x2: divider, y1: t - (opts.shade ? 22 : 6), y2: H - b + 6, class: 'divider' }, svg);
    const bestApi = Math.max(...apis.filter(a => A[a]).map(a => A[a][0]));
    if (opts.ref) el('line', { x1: divider, x2: W - r, y1: Y(bestApi), y2: Y(bestApi), class: 'ref' }, svg);  // explained in the legend
    // group labels under the bars (proprietary names are written inside their bars)
    if (!opts.shade) text(svg, slots[0].x + unit, H - b + 18, 'Proprietary', 'xlab xlab-api', 'middle');
    opens.forEach(g => { const zs = slots.find(s => s.tag === g.zs); text(svg, zs.x + unit, H - b + 18, isN ? g.short : g.name, 'xlab', 'middle'); });
    // proprietary names inside their bars: full names if both fit, else short names for both, else none
    const room = Math.min(...apis.filter(a => A[a]).map(a => Y(lo) - Y(A[a][0]) - 12));
    const apiNames = 12 * 6.3 <= room ? { 'claude-haiku-5-5': 'Claude Haiku', 'gpt-6-luna': 'GPT-6 Luna' }
      : 5 * 6.3 <= room ? { 'claude-haiku-5-5': 'Haiku', 'gpt-6-luna': 'Luna' } : {};
    // bars
    const prev = container._prev || {}, now = {};
    slots.forEach(sl => {
      const s = sys(sl.tag), v = A[sl.tag];
      if (!v) { text(svg, sl.x + bw / 2, H - b - 6, 'n/a', 'na', 'middle'); return; }
      const fill = sl.kind === 'zs' ? FAM[s.base][1] : FAM[s.base][0];
      const g = el('g', { class: 'col' }, svg);
      const bar = el('rect', { x: sl.x, width: bw, fill }, g);
      const ci = el('line', { x1: sl.x + bw / 2, x2: sl.x + bw / 2, class: 'ci' }, g);
      const c1 = el('line', { x1: sl.x + bw / 2 - 3, x2: sl.x + bw / 2 + 3, class: 'ci' }, g);
      const c2 = el('line', { x1: sl.x + bw / 2 - 3, x2: sl.x + bw / 2 + 3, class: 'ci' }, g);
      const showVal = !isN || sl.kind !== 'zs';
      const val = showVal ? text(g, sl.x + bw / 2, 0, isN ? v[0].toFixed(2) : v[0].toFixed(3), 'val val-col' + (sl.kind === 'sft' ? ' val-ft' : ''), 'middle') : null;
      const tip = el('title', {}, g); tip.textContent = `${s.label}: AUC ${v[0].toFixed(3)} (95% CI ${v[1].toFixed(2)}–${v[2].toFixed(2)})`;
      if (sl.kind === 'api') {  // name inside the bar, rotated; shorter name (or none) if the bar is too short
        const name = apiNames[sl.tag];
        if (name) {
          const nm = text(g, 0, 0, name, 'inbar', 'start');
          nm.setAttribute('transform', `translate(${sl.x + bw / 2 + 4} ${Y(lo) - 7}) rotate(-90)`);
        }
      }
      const p = prev[sl.tag] || [lo, lo, lo]; now[sl.tag] = v;
      tween(opts.instant ? 1 : 700, k => {
        const vv = p[0] + (v[0] - p[0]) * k, ll = p[1] + (v[1] - p[1]) * k, hh = p[2] + (v[2] - p[2]) * k;
        bar.setAttribute('y', Y(vv)); bar.setAttribute('height', Math.max(0, Y(lo) - Y(vv)));
        ci.setAttribute('y1', Y(ll)); ci.setAttribute('y2', Y(hh));
        c1.setAttribute('y1', Y(hh)); c1.setAttribute('y2', Y(hh)); c2.setAttribute('y1', Y(ll)); c2.setAttribute('y2', Y(ll));
        if (val) val.setAttribute('y', Math.min(Y(hh), Y(vv)) - 5);
      });
    });
    if (opts.gains) opens.forEach(g => {
      if (!A[g.zs] || !A[g.ft]) return;
      const zs = slots.find(s => s.tag === g.zs), d = A[g.ft][0] - A[g.zs][0];
      const gt = text(svg, zs.x + bw / 2, Y(A[g.ft][0]) + 4, `+${d.toFixed(2)}`, 'gain', 'middle');
      gt.style.opacity = 0; tween(900, k => { gt.style.opacity = k; });
    });
    container._prev = now;
  }

  // ---------- horizontal grouped bars: proprietary on top | each open model: zero-shot + fine-tuned ----------
  function groupedBars(container, setKey, opts = {}) {
    const W = container.clientWidth, isN = narrow(container), A = R().auc[setKey];
    const apis = ['claude-haiku-5-5', 'gpt-6-luna'];
    const opens = [['qwen2b', 'Qwen3.5-2B'], ['qwen4b', 'Qwen3.5-4B'], ['qwen9b', 'Qwen3.5-9B'], ['inkling', 'Inkling 2 Mini']]
      .map(([bs, name]) => ({ name, zs: R().systems.find(s => s.base === bs && s.kind === 'zs').tag, ft: R().systems.find(s => s.base === bs && s.kind === 'sft').tag }))
      .filter(g => A[g.ft] || A[g.zs]);
    const rowH = isN ? 23 : 25, gap = 10, head = 20, labW = isN ? 112 : 182, right = 46, axisH = 34;
    const rows = []; let y = head;  // section header for proprietary
    apis.forEach(tag => { rows.push({ tag, y, kind: 'api' }); y += rowH; });
    const divY = y + gap / 2 + 2; y += gap + head + 4;
    opens.forEach((g, k) => { rows.push({ tag: g.zs, y, kind: 'zs' }); y += rowH; rows.push({ tag: g.ft, y, kind: 'sft' }); y += rowH + (k < opens.length - 1 ? gap : 0); });
    const plotB = y + 4, H = plotB + axisH;
    const svg = svgFor(container, W, H);
    const x0 = labW, x1 = W - right, lo = 0.5, hi = 1.0, X = v => x0 + (Math.max(lo, v) - lo) / (hi - lo) * (x1 - x0);
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(t => {
      el('line', { x1: X(t), x2: X(t), y1: head - 4, y2: plotB, class: 'grid' }, svg);
      text(svg, X(t), plotB + 15, t.toFixed(1), 'tick', 'middle');
    });
    text(svg, (x0 + x1) / 2, H - 3, isN ? 'AUC' : 'AUC (0.5 = coin flip, 1 = perfect)', 'axis', 'middle');
    text(svg, x0, head - 7, 'Proprietary', 'section section-api', 'start');
    text(svg, x0, divY + gap / 2 + head - 3, isN ? 'Open-weight (ours)' : 'Open-weight: zero-shot vs fine-tuned (ours)', 'section', 'start');
    el('line', { x1: 0, x2: W, y1: divY, y2: divY, class: 'divider' }, svg);
    const prev = container._prev || {}, now = {};
    rows.forEach(r => {
      const s = sys(r.tag), v = A[r.tag], cy = r.y + rowH / 2;
      const g = el('g', { class: 'row' }, svg);
      text(g, x0 - 8, cy + 4, label(s, container), 'lab' + (r.kind === 'zs' ? ' lab-zs' : ''), 'end');
      if (!v) { text(g, x0 + 6, cy + 4, 'not run', 'na'); return; }
      const fill = r.kind === 'zs' ? FAM[s.base][1] : FAM[s.base][0];
      const bar = el('rect', { x: X(lo), y: r.y + 3, height: rowH - 6, width: 0, fill }, g);
      const ci = el('line', { y1: cy, y2: cy, class: 'ci' }, g);
      const c1 = el('line', { y1: cy - 4, y2: cy + 4, class: 'ci' }, g);
      const c2 = el('line', { y1: cy - 4, y2: cy + 4, class: 'ci' }, g);
      const val = text(g, 0, cy + 4, v[0].toFixed(3), 'val' + (r.kind === 'sft' ? ' val-ft' : ''));
      const tip = el('title', {}, g); tip.textContent = `${s.label}: AUC ${v[0].toFixed(3)} (95% CI ${v[1].toFixed(2)}–${v[2].toFixed(2)})`;
      const p = prev[r.tag] || [lo, lo, lo]; now[r.tag] = v;
      tween(opts.instant ? 1 : 650, t => {
        const vv = p[0] + (v[0] - p[0]) * t, ll = p[1] + (v[1] - p[1]) * t, hh = p[2] + (v[2] - p[2]) * t;
        bar.setAttribute('width', Math.max(0, X(vv) - X(lo)));
        ci.setAttribute('x1', X(ll)); ci.setAttribute('x2', X(hh));
        c1.setAttribute('x1', X(ll)); c1.setAttribute('x2', X(ll)); c2.setAttribute('x1', X(hh)); c2.setAttribute('x2', X(hh));
        val.setAttribute('x', X(hh) + 5);
      });
    });
    container._prev = now;
  }

  window.Charts = { groupedBars, groupedColumns, aucBars, fineTuneArrows, workloadLines, workloadSlider, FAM, SHORT };
})();
