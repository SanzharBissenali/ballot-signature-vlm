// Page behaviour: charts, the reasoning demo, example tabs, citation copy, contents highlight, reading progress.

// results + workload charts
(() => {
  const C = window.Charts, R = window.RESULTS;
  const notes = { cedar: '15 writers never seen in training · 360 pairs', sigcomp: '54 Dutch writers no model here trained on · 1,287 pairs', class: '26 classmates · 156 pairs' };
  const WTAGS = ['claude-haiku-5-5', 'gpt-6-luna', 'qwen3.5-9b-lora-r32-lr0.0001-step600', 'inkling-2-mini-lora-r32-lr0.0001-inkling-attn-step600'];
  const st = { results: 'cedar', workload: 'cedar' };
  const range = document.getElementById('workload-range');
  function drawResults(instant) {
    C.groupedBars(document.getElementById('chart-results'), st.results, { instant });
    document.getElementById('chart-results-note').textContent = notes[st.results];
  }
  function drawWorkload() {
    const f = +range.value / 100, pct = `${(f * 100).toFixed(1).replace('.0', '')}%`;
    document.getElementById('workload-out').textContent = pct;
    C.workloadSlider(document.getElementById('chart-workload'), st.workload, f, { tags: WTAGS });
    const v = R.workload.curves[st.workload][WTAGS[3]][Math.round(f / 0.001)];
    document.getElementById('chart-workload-note').textContent = `Letting ${pct} of forgeries through, Inkling + LoRA sends ${Math.round(v * 100)}% of signatures to a person (counties today: 50–80%).`;
  }
  document.querySelectorAll('.chart-tabs[data-chart]').forEach(tabs => tabs.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    tabs.querySelectorAll('button').forEach(o => o.setAttribute('aria-pressed', o === b ? 'true' : 'false'));
    st[tabs.dataset.chart] = b.dataset.set;
    tabs.dataset.chart === 'results' ? drawResults() : drawWorkload();
  })));
  range.addEventListener('input', drawWorkload);
  // draw the results chart (animated) when it first scrolls into view
  const target = document.getElementById('chart-results');
  if ('IntersectionObserver' in window) {
    drawResults(true); target._prev = {};
    const io = new IntersectionObserver(es => { if (es[0].isIntersecting) { drawResults(); io.disconnect(); } }, { threshold: 0.3 });
    io.observe(target);
  } else drawResults();
  drawWorkload();
  let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { drawResults(true); drawWorkload(); }, 150); });
  // charts use the page fonts: redraw once they have loaded
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { drawResults(true); drawWorkload(); });
})();

// reasoning demo: fine-tuned only vs fine-tuned + RL, streamed when it scrolls into view
(() => {
  const D = window.Demo, root = document.getElementById('demo-ba');
  let cur = 'forged';
  function show(ex, animate) {
    cur = ex; const e = D.EX[ex];
    root.querySelector('.i-ref').src = e.ref; root.querySelector('.i-q').src = e.query;
    root.querySelectorAll('[data-ex]').forEach(b => b.setAttribute('aria-pressed', b.dataset.ex === ex ? 'true' : 'false'));
    const vs = root.querySelector('.v-sft'), vr = root.querySelector('.v-rl');
    vs.innerHTML = D.verdictHTML(e.verdict); vr.innerHTML = D.verdictHTML(e.verdict);
    const rl = root.querySelector('.out-rl'); clearInterval(rl._timer); rl.textContent = '';
    if (!animate) return;
    setTimeout(() => vs.querySelector('.verdict').classList.add('show'), 400);
    D.stream(rl, e.rl2, vr.querySelector('.verdict'));
  }
  root.querySelectorAll('[data-ex]').forEach(b => b.addEventListener('click', () => show(b.dataset.ex, true)));
  root.querySelector('.replay').addEventListener('click', () => show(cur, true));
  show('forged', false);
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => { if (es[0].isIntersecting) { show(cur, true); io.disconnect(); } }, { threshold: 0.4 });
    io.observe(root);
  } else show(cur, true);
})();

// citation copy
document.querySelectorAll('.citation-copy').forEach(b => b.addEventListener('click', () => {
  const t = b.parentElement.querySelector('pre').textContent;
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(() => { b.textContent = 'copied'; setTimeout(() => b.textContent = 'copy', 1500); }).catch(() => {});
}));

// example tabs
document.querySelectorAll('.example').forEach(fig => {
  const tabs = fig.querySelectorAll('.tab');
  tabs.forEach(t => t.addEventListener('click', () => {
    tabs.forEach(o => o.setAttribute('aria-selected', o === t ? 'true' : 'false'));
    fig.querySelectorAll('.panel').forEach(p => { p.hidden = p.id !== t.getAttribute('aria-controls'); });
  }));
});

// contents: mark the section being read; reading-progress bar
(() => {
  const links = [...document.querySelectorAll('.contents a[href^="#"]')];
  const secs = links.map(a => document.querySelector(a.getAttribute('href')));
  const bar = document.querySelector('.progress');
  function update() {
    const y = innerHeight * 0.3;
    let i = -1;
    secs.forEach((s, k) => { if (s && s.getBoundingClientRect().top <= y) i = k; });
    links.forEach((a, k) => a.classList.toggle('on', k === i));
    const max = document.documentElement.scrollHeight - innerHeight;
    if (bar) bar.style.transform = `scaleX(${max > 0 ? Math.min(1, scrollY / max) : 0})`;
  }
  addEventListener('scroll', update, { passive: true });
  addEventListener('resize', update);
  update();
})();

// light / dark
(() => {
  const btn = document.querySelector('.contents .theme'), root = document.documentElement;
  if (!btn) return;
  const sync = () => {
    const dark = root.dataset.theme === 'dark';
    btn.textContent = dark ? 'light' : 'dark';
    btn.setAttribute('aria-label', dark ? 'Switch to the light page' : 'Switch to the dark page');
  };
  btn.addEventListener('click', () => {
    if (root.dataset.theme === 'dark') delete root.dataset.theme; else root.dataset.theme = 'dark';
    try { localStorage.setItem('theme', root.dataset.theme === 'dark' ? 'dark' : 'light'); } catch (e) { /* private mode */ }
    sync();
    dispatchEvent(new Event('resize'));   // the charts take their colours from the CSS: redraw them
  });
  sync();
})();
