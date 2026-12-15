/* ===================================================================
   Crowd Behavior Analysis — site.js
   Page chrome only: nav, hero drone scene + slider, behaviour accordion,
   pipeline line, scroll reveal. The upload / predict flow is in script.js.
   =================================================================== */

(() => {
  'use strict';

  const reduceMQ = window.matchMedia('(prefers-reduced-motion: reduce)');
  const reduced = () => reduceMQ.matches;

  /* ─────────────────────────── Nav ─────────────────────────── */
  const nav = document.getElementById('site-nav');
  const navToggle = document.getElementById('nav-toggle');
  const navMenu = document.getElementById('nav-menu');

  function setMenu(open) {
    nav.classList.toggle('is-open', open);
    navToggle.setAttribute('aria-expanded', String(open));
    navToggle.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
  }
  navToggle.addEventListener('click', () => setMenu(!nav.classList.contains('is-open')));
  navMenu.addEventListener('click', (e) => { if (e.target.closest('a')) setMenu(false); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && nav.classList.contains('is-open')) {
      setMenu(false);
      navToggle.focus();
    }
  });
  window.matchMedia('(min-width: 900px)').addEventListener('change', (e) => { if (e.matches) setMenu(false); });

  const onScrollNav = () => nav.classList.toggle('is-solid', window.scrollY > 24);
  onScrollNav();
  window.addEventListener('scroll', onScrollNav, { passive: true });

  /* ─────────────────────────── Scroll reveal ─────────────────────────── */
  const revealEls = document.querySelectorAll('.reveal');
  const markDone = (el) => {
    const delay = parseFloat(getComputedStyle(el).getPropertyValue('--d')) || 0;
    window.setTimeout(() => el.classList.add('is-done'), delay + 900);
  };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-in');
        markDone(entry.target);
        io.unobserve(entry.target);
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 });
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('is-in', 'is-done'));
  }

  /* ─────────────────────────── Behaviour accordion ─────────────────────────── */
  const panels = Array.from(document.querySelectorAll('.acc-panel'));
  const accDesktop = window.matchMedia('(min-width: 1100px)');

  function openPanel(panel) {
    panels.forEach((p) => {
      const on = p === panel;
      p.classList.toggle('is-open', on);
      p.querySelector('.acc-trigger').setAttribute('aria-expanded', String(on || !accDesktop.matches));
    });
  }
  panels.forEach((p) => {
    const trigger = p.querySelector('.acc-trigger');
    p.addEventListener('mouseenter', () => { if (accDesktop.matches) openPanel(p); });
    trigger.addEventListener('focus', () => { if (accDesktop.matches) openPanel(p); });
    trigger.addEventListener('click', () => openPanel(p));
  });
  const syncAcc = () => openPanel(panels.find((p) => p.classList.contains('is-open')) || panels[0]);
  accDesktop.addEventListener('change', syncAcc);
  syncAcc();

  /* ─────────────────────────── Pipeline line ─────────────────────────── */
  const stepsEl = document.getElementById('steps');
  const stepEls = stepsEl ? Array.from(stepsEl.querySelectorAll('.step')) : [];
  let stepsTicking = false;

  function updateSteps() {
    stepsTicking = false;
    const n = stepEls.length;
    let p = 1;
    if (!reduced()) {
      const r = stepsEl.getBoundingClientRect();
      const vh = window.innerHeight;
      p = (vh * 0.8 - r.top) / (r.height * 0.9 + vh * 0.3);
      p = Math.min(1, Math.max(0, p));
    }
    const pos = p * (n - 1);
    stepEls.forEach((s, i) => {
      s.style.setProperty('--f', Math.min(1, Math.max(0, pos - i)).toFixed(3));
      s.classList.toggle('is-lit', p > 0 && pos >= i - 0.02);
    });
  }
  if (stepEls.length) {
    const req = () => { if (!stepsTicking) { stepsTicking = true; requestAnimationFrame(updateSteps); } };
    window.addEventListener('scroll', req, { passive: true });
    window.addEventListener('resize', req);
    updateSteps();
  }

  /* ─────────────────────────── Hero drone scene ─────────────────────────── */
  const stage = document.getElementById('scene-stage');
  if (!stage) return;

  // Seeded RNG so every layout is the same on every visit.
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const W = 1440;
  const H = 880;
  const F = { x: 1080, y: 420 };       // focal point (ring centre)
  const N_FOCAL = 46;
  const N_AMBIENT = 64;
  const DEG = Math.PI / 180;

  const SCENES = [
    { key: 'normal',     name: 'Normal',     desc: 'two walking lanes',     color: '#4ADE80', r: 188 },
    { key: 'panic',      name: 'Panic',      desc: 'outward scatter',       color: '#F87171', r: 200 },
    { key: 'aggressive', name: 'Aggressive', desc: 'two groups facing off', color: '#FB923C', r: 164 },
    { key: 'idle',       name: 'Idle',       desc: 'queue rows',            color: '#60A5FA', r: 142 },
  ];

  const PATHS = [
    { x: 720,  y: 470, a: -14, len: 1900, w: 84 },
    { x: 1080, y: 420, a: 66,  len: 1300, w: 66 },
    { x: 380,  y: 460, a: -58, len: 1200, w: 58 },
  ];

  /* Static ground: plaza, paths, rooftops, trees */
  const ground = document.createElement('div');
  ground.className = 'scene-ground';
  stage.appendChild(ground);

  function addEl(cls, css) {
    const el = document.createElement('div');
    el.className = cls;
    Object.assign(el.style, css);
    stage.appendChild(el);
    return el;
  }

  PATHS.forEach((p) => {
    addEl('scene-path', {
      left: (p.x - p.len / 2) + 'px',
      top: (p.y - p.w / 2) + 'px',
      width: p.len + 'px',
      height: p.w + 'px',
      transform: `rotate(${p.a}deg)`,
    });
  });

  addEl('scene-plaza', { left: (F.x - 270) + 'px', top: (F.y - 270) + 'px', width: '540px', height: '540px' });

  const ROOFS = [
    [40, 40, 210, 130], [280, 24, 150, 96], [1250, 30, 170, 150], [1060, 20, 150, 74],
    [1290, 640, 150, 210], [40, 700, 230, 150], [520, 760, 190, 120], [800, 790, 170, 90],
    [1150, 790, 110, 80], [60, 300, 120, 170], [600, 40, 120, 80],
  ];
  ROOFS.forEach(([x, y, w, h]) => addEl('scene-roof', { left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px' }));

  const treeRng = mulberry32(7);
  for (let i = 0; i < 18; i++) {
    const a = (i / 18) * Math.PI * 2 + treeRng() * 0.2;
    const rr = 300 + treeRng() * 40;
    const s = 22 + treeRng() * 22;
    addEl('scene-tree', {
      left: (F.x + Math.cos(a) * rr - s / 2) + 'px',
      top: (F.y + Math.sin(a) * rr * 0.92 - s / 2) + 'px',
      width: s + 'px',
      height: s + 'px',
    });
  }
  [[200, 560, 40], [470, 210, 34], [760, 660, 30], [880, 150, 36], [330, 640, 26]].forEach(([x, y, s]) => {
    addEl('scene-tree', { left: (x - s / 2) + 'px', top: (y - s / 2) + 'px', width: s + 'px', height: s + 'px' });
  });

  /* Ring + label */
  const ring = addEl('scene-ring', {});
  const label = addEl('scene-label', {});
  const labelText = document.createElement('span');
  label.appendChild(labelText);

  /* People */
  const dotRng = mulberry32(42);
  const dots = [];
  for (let i = 0; i < N_FOCAL + N_AMBIENT; i++) {
    const el = document.createElement('span');
    el.className = 'scene-dot' + (i < N_FOCAL ? ' is-focal' : '');
    el.style.transitionDelay = Math.round(dotRng() * 180) + 'ms';
    stage.appendChild(el);
    dots.push(el);
  }

  // Stable ambient base positions along the paths.
  const ambientBase = [];
  const baseRng = mulberry32(1234);
  for (let i = 0; i < N_AMBIENT; i++) {
    const p = PATHS[i % 3];
    ambientBase.push({
      p,
      t: (baseRng() - 0.5) * p.len * 0.78,
      off: (baseRng() - 0.5) * p.w * 0.7,
      dir: baseRng() < 0.5 ? -1 : 1,
    });
  }

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  function focalLayout(key, phase) {
    const rng = mulberry32(100 + SCENES.findIndex((s) => s.key === key));
    const out = [];
    const j = (amt) => (rng() - 0.5) * 2 * amt;

    if (key === 'normal') {
      const a = -14 * DEG;
      const dx = Math.cos(a), dy = Math.sin(a);
      const nx = -dy, ny = dx;
      for (let i = 0; i < N_FOCAL; i++) {
        const lane = i < N_FOCAL / 2 ? 0 : 1;
        const k = i % (N_FOCAL / 2);
        const along = (k - 11) * 14.5 + j(3) + phase * (lane ? -16 : 16);
        const perp = (lane ? 22 : -22) + j(5);
        out.push({ x: F.x + along * dx + perp * nx, y: F.y + along * dy + perp * ny });
      }
    } else if (key === 'panic') {
      for (let i = 0; i < N_FOCAL; i++) {
        const ang = rng() * Math.PI * 2;
        const r = (28 + rng() * 128) * (1 + phase * 0.22);
        out.push({ x: F.x + Math.cos(ang) * r, y: F.y + Math.sin(ang) * r * 0.9 });
      }
    } else if (key === 'aggressive') {
      // two dense groups (sunflower packing), each flattened on the side facing the other
      const half = N_FOCAL / 2;
      for (let i = 0; i < N_FOCAL; i++) {
        const side = i < half ? -1 : 1;
        const k = i % half;
        const cx = F.x + side * (64 - phase * 5);
        const r = 9.6 * Math.sqrt(k + 0.5);
        const ang = k * 2.39996;
        let x = Math.cos(ang) * r * 0.8;
        if (x * side < 0) x *= 0.55;
        out.push({ x: cx + x + j(1.5 + phase), y: F.y + Math.sin(ang) * r * 1.05 + j(1.5 + phase) });
      }
    } else { // idle: queue rows
      const cols = 9, rows = 5;
      for (let i = 0; i < N_FOCAL; i++) {
        const k = Math.min(i, cols * rows - 1);
        const c = k % cols;
        const r = Math.floor(k / cols);
        const extra = i >= cols * rows ? 18 : 0;
        out.push({
          x: F.x + (c - (cols - 1) / 2) * 19 + extra + j(1.5 + phase * 0.8),
          y: F.y + (r - (rows - 1) / 2) * 30 + j(1.5 + phase * 0.8),
        });
      }
    }
    return out;
  }

  function ambientLayout(key, phase) {
    const rng = mulberry32(500 + SCENES.findIndex((s) => s.key === key) * 17 + phase);
    return ambientBase.map((b) => {
      let t = b.t;
      if (key === 'normal') t += b.dir * (phase * 22 + 30);
      if (key === 'idle') t *= 0.98;
      const a = b.p.a * DEG;
      let x = b.p.x + Math.cos(a) * t - Math.sin(a) * b.off;
      let y = b.p.y + Math.sin(a) * t + Math.cos(a) * b.off;

      let vx = x - F.x, vy = y - F.y;
      let d = Math.hypot(vx, vy) || 1;
      if (key === 'panic') {
        const push = 70 + phase * 45;
        x += (vx / d) * push; y += (vy / d) * push;
      } else if (key === 'aggressive' && d < 520) {
        x -= (vx / d) * 40; y -= (vy / d) * 40;    // onlookers drift in
      }
      x += (rng() - 0.5) * 8;
      y += (rng() - 0.5) * 8;

      // keep the focal ring clear of passers-by
      vx = x - F.x; vy = y - F.y; d = Math.hypot(vx, vy) || 1;
      if (d < 232) { x = F.x + (vx / d) * 232; y = F.y + (vy / d) * 232; }
      return { x: clamp(x, 10, W - 10), y: clamp(y, 10, H - 10) };
    });
  }

  let current = 0;
  let phase = 0;

  function render() {
    const s = SCENES[current];
    const pts = focalLayout(s.key, phase).concat(ambientLayout(s.key, phase));
    dots.forEach((el, i) => {
      el.style.transform = `translate(${pts[i].x.toFixed(1)}px, ${pts[i].y.toFixed(1)}px)`;
    });
    stage.style.setProperty('--scene', s.color);
    ring.style.transform = `translate(${F.x}px, ${F.y}px) scale(${(s.r / 200).toFixed(3)})`;
    label.style.transform = `translate(${F.x}px, ${F.y + s.r + 22}px)`;
  }

  /* ─────────────────────────── Slider ─────────────────────────── */
  const hero = document.getElementById('top');
  const controls = document.getElementById('hero-controls');
  const segs = Array.from(document.querySelectorAll('.scene-progress .seg'));
  const caption = document.getElementById('scene-caption');
  const capNum = document.getElementById('scene-num');
  const capName = document.getElementById('scene-name');
  const capDesc = document.getElementById('scene-desc');
  let phaseTimer = null;

  function swapAnim(el) {
    el.classList.remove('is-swapping');
    void el.offsetWidth;            // restart the CSS animation
    el.classList.add('is-swapping');
  }

  function goTo(index, opts = {}) {
    current = (index + SCENES.length) % SCENES.length;
    phase = 0;
    const s = SCENES[current];

    segs.forEach((seg, i) => {
      seg.classList.remove('is-active');
      seg.classList.toggle('is-done', i < current);
      seg.toggleAttribute('aria-current', i === current);
    });
    void segs[current].offsetWidth;  // restart the fill so manual changes reset the 6 s timer
    segs[current].classList.add('is-active');

    labelText.textContent = s.name;
    capNum.textContent = String(current + 1).padStart(2, '0');
    capName.textContent = s.name;
    capDesc.textContent = s.desc;
    caption.style.setProperty('--scene', s.color);
    if (!opts.initial) { swapAnim(label); swapAnim(caption); }

    render();

    window.clearInterval(phaseTimer);
    if (!reduced()) {
      phaseTimer = window.setInterval(() => {
        if (phase >= 2) return;
        phase += 1;
        render();
      }, 1900);
    }
  }

  // Auto-advance when the active segment finishes filling (6 s, CSS-driven).
  // Pausing the CSS animation therefore also pauses the slider.
  segs.forEach((seg, i) => {
    seg.addEventListener('click', () => goTo(i));
    seg.querySelector('.seg-fill').addEventListener('animationend', () => {
      if (i === current && !reduced()) goTo(current + 1);
    });
  });
  document.getElementById('scene-prev').addEventListener('click', () => goTo(current - 1));
  document.getElementById('scene-next').addEventListener('click', () => goTo(current + 1));

  let hoverPause = false;
  let focusPause = false;
  const syncPause = () => hero.classList.toggle('is-paused', hoverPause || focusPause);
  controls.addEventListener('mouseenter', () => { hoverPause = true; syncPause(); });
  controls.addEventListener('mouseleave', () => { hoverPause = false; syncPause(); });
  hero.addEventListener('focusin', () => { focusPause = true; syncPause(); });
  hero.addEventListener('focusout', (e) => {
    if (!hero.contains(e.relatedTarget)) { focusPause = false; syncPause(); }
  });

  goTo(0, { initial: true });
})();
