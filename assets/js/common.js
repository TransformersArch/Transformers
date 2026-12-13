/* ==========================================================================
   common.js — shared helpers for every page (no dependencies).
   Exposes a single global: T
   ========================================================================== */
(function () {
  "use strict";
  const T = (window.T = {});

  /* ---------------- navigation (injected so every page stays in sync) ---- */
  const NAV = [
    ["Foundations", [["architecture.html", "Architecture", "Every block of the Transformer"], ["attention.html", "Attention", "Q, K, V computed by hand"], ["tinygpt.html", "Tiny GPT (live)", "Train a GPT in your browser"]]],
    ["Modalities", [["generative.html", "Audio · Image · Video", "ViT, VLMs, diffusion, codecs, vLLM"], ["vjepa.html", "V-JEPA", "Latent prediction & world models"]]],
    ["Training & efficiency", [["training.html", "Fine-tune · Distil · Quantize", "LoRA, DPO, KD, GPTQ"], ["scaling.html", "Scaling & distributed", "Scaling laws, parallelism, MFU"], ["advanced.html", "Advanced techniques", "MoE, long context, optimizers, spec. decoding"]]],
    ["Frontier", [["reasoning.html", "Reasoning & test-time compute", "CoT, search, RL for reasoning"], ["rag-agents.html", "RAG & agents", "Embeddings, retrieval, tools, MCP"], ["ssm.html", "State-space models", "Mamba, linear attention, hybrids"], ["interpretability.html", "Interpretability", "Superposition, SAEs, circuits"], ["evaluation.html", "Evaluation & safety", "Benchmarks, judges, red-teaming"]]],
    ["Reference", [["glossary.html", "Glossary", "Every term, defined"], ["references.html", "References & papers", "Primary sources"], ["notebooks.html", "Code notebooks", "PyTorch companions"]]],
  ];
  T.NAV = NAV;
  const ASSET_BASE = (() => { const sc = document.currentScript; return sc && sc.src ? sc.src.replace(/js\/common\.js.*$/, "") : "assets/"; })();
  T.loadScript = src => new Promise((res, rej) => { const s = document.createElement("script"); s.src = ASSET_BASE + src; s.onload = res; s.onerror = rej; document.head.append(s); });
  function buildNav() {
    const here = location.pathname.split("/").pop() || "index.html";
    const nav = document.createElement("nav");
    nav.className = "topnav";
    nav.innerHTML =
      `<a class="brand" href="index.html"><span class="logo">T</span><span class="brand-text">Transformers, Visually</span></a>` +
      `<button class="nav-burger" aria-label="Menu">☰</button>` +
      `<div class="links">${NAV.map(([g, items]) => {
        const act = items.some(i => i[0] === here);
        return `<div class="dd ${act ? "active" : ""}"><button class="dd-btn">${g} <span class="caret">▾</span></button><div class="dd-menu">${items.map(([h, n, d]) =>
          `<a href="${h}" class="${h === here ? "current" : ""}"><b>${n}</b><small>${d}</small></a>`).join("")}</div></div>`;
      }).join("")}</div>` +
      `<button class="icon-btn" id="searchBtn" title="Search (/)" aria-label="Search">⌕</button>` +
      `<button class="icon-btn" id="themeBtn" title="Toggle light/dark" aria-label="Toggle theme">◐</button>`;
    document.body.prepend(nav);
    nav.querySelector(".nav-burger").onclick = () => nav.classList.toggle("open");
    nav.querySelectorAll(".dd-btn").forEach(b => (b.onclick = e => { e.stopPropagation(); const dd = b.parentElement, was = dd.classList.contains("open"); nav.querySelectorAll(".dd").forEach(x => x.classList.remove("open")); if (!was) dd.classList.add("open"); }));
    document.addEventListener("click", () => nav.querySelectorAll(".dd").forEach(x => x.classList.remove("open")));
    nav.querySelector("#searchBtn").onclick = openSearch;
    nav.querySelector("#themeBtn").onclick = () => { const t = document.documentElement.dataset.theme === "light" ? "dark" : "light"; document.documentElement.dataset.theme = t; try { localStorage.setItem("theme", t); } catch (e) {} };
    document.addEventListener("keydown", e => { if (e.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName)) { e.preventDefault(); openSearch(); } if (e.key === "Escape") closeSearch(); });
    const bar = document.createElement("div");
    bar.className = "progress-bar";
    document.body.append(bar);
    window.addEventListener("scroll", () => {
      const h = document.documentElement;
      bar.style.width = (100 * h.scrollTop) / Math.max(1, h.scrollHeight - h.clientHeight) + "%";
    }, { passive: true });
    const foot = document.createElement("footer");
    foot.className = "footer";
    foot.innerHTML = `<div class="foot-cols">${NAV.map(([g, items]) => `<div><b>${g}</b>${items.map(([h, n]) => `<a href="${h}">${n}</a>`).join("")}</div>`).join("")}</div>
      <p>Transformers, Visually · an interactive field guide · plain HTML, Canvas &amp; SVG · <a href="https://github.com/TransformersArch/TransformersArch.github.io">source on GitHub</a></p>`;
    document.body.append(foot);
  }
  try { const th = localStorage.getItem("theme"); if (th) document.documentElement.dataset.theme = th; } catch (e) {}

  /* ---------------- search ------------------------------------------------ */
  let searchReady = null;
  function ensureSearchData() {
    if (!searchReady) searchReady = Promise.all([window.SEARCH_INDEX ? 0 : T.loadScript("js/search-index.js"), window.GLOSSARY ? 0 : T.loadScript("js/glossary-data.js")]).catch(() => {});
    return searchReady;
  }
  function openSearch() {
    let m = document.getElementById("searchModal");
    if (!m) {
      m = document.createElement("div"); m.id = "searchModal"; m.className = "search-modal";
      m.innerHTML = `<div class="search-box"><input type="text" id="searchInput" placeholder="Search topics, terms, sections…  (Esc to close)" autocomplete="off"><div id="searchResults"></div></div>`;
      m.onclick = e => { if (e.target === m) closeSearch(); };
      document.body.append(m);
      const inp = m.querySelector("#searchInput");
      inp.addEventListener("input", () => runSearch(inp.value));
      inp.addEventListener("keydown", e => { if (e.key === "Enter") { const a = m.querySelector("#searchResults a"); if (a) location.href = a.href; } });
    }
    m.classList.add("open"); const inp = m.querySelector("#searchInput"); inp.focus(); inp.select();
    ensureSearchData().then(() => runSearch(inp.value));
  }
  function closeSearch() { const m = document.getElementById("searchModal"); if (m) m.classList.remove("open"); }
  function runSearch(q) {
    const out = document.getElementById("searchResults"); if (!out) return;
    q = q.trim().toLowerCase();
    const items = (window.SEARCH_INDEX || []).concat((window.GLOSSARY || []).map(g => ({ t: g.t, s: g.d, u: g.p, k: "glossary" })));
    if (!q) { out.innerHTML = `<p class="muted small">Try "KV cache", "LoRA", "flow matching", "Mamba", "induction"…</p>`; return; }
    const words = q.split(/\s+/);
    const scored = items.map(it => {
      const t = it.t.toLowerCase(), s = (it.s || "").toLowerCase(); let sc = 0;
      words.forEach(w => { if (t.includes(w)) sc += t.startsWith(w) ? 6 : 4; if (s.includes(w)) sc += 1; });
      if (t === q) sc += 10; return [sc, it];
    }).filter(x => x[0] > 0).sort((a, b) => b[0] - a[0]).slice(0, 14);
    out.innerHTML = scored.length ? scored.map(([, it]) => `<a href="${it.u}"><span class="tag ${it.k === "glossary" ? "v" : "k"}">${it.k}</span> <b>${T.esc(it.t)}</b><small>${T.esc((it.s || "").slice(0, 140))}</small></a>`).join("") : `<p class="muted small">No matches.</p>`;
  }

  /* ---------------- glossary tooltips (auto-link first mention per page) ---- */
  function glossaryLinks() {
    const main = document.querySelector("main.content"); if (!main || !window.GLOSSARY) return;
    const here = location.pathname.split("/").pop() || "index.html";
    const entries = [];
    window.GLOSSARY.filter(g => g.auto && !g.p.startsWith(here + "#") && g.p !== here).forEach(g => [g.t, ...(g.a || [])].forEach(name => entries.push([name, g])));
    entries.sort((a, b) => b[0].length - a[0].length);
    const done = new Set();
    const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, { acceptNode: n => {
      const p = n.parentElement; if (!p || p.closest("code,pre,a,h1,h2,h3,h4,h5,.katex,script,style,button,label,.demo,.mat-wrap,.gl-term,.tag,summary,th")) return NodeFilter.FILTER_REJECT;
      return n.nodeValue.trim().length > 3 ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT; } });
    const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(node => {
      for (const [name, g] of entries) {
        if (done.has(g.t)) continue;
        const re = new RegExp(`(^|[^\\w-])(${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})(?![\\w-])`);
        const m = re.exec(node.nodeValue); if (!m) continue;
        done.add(g.t);
        const start = m.index + m[1].length, before = node.nodeValue.slice(0, start), word = m[2], after = node.nodeValue.slice(start + word.length);
        const span = document.createElement("a"); span.className = "gl-term"; span.href = g.p; span.textContent = word; span.dataset.def = g.d; span.dataset.term = g.t;
        const frag = document.createDocumentFragment(); frag.append(before, span, after);
        node.parentNode.replaceChild(frag, node);
        break;   // one link per text node keeps things simple
      }
    });
    let tip = null;
    main.addEventListener("mouseover", e => {
      const a = e.target.closest(".gl-term"); if (!a) return;
      if (!tip) { tip = document.createElement("div"); tip.className = "gl-tip"; document.body.append(tip); }
      tip.innerHTML = `<b>${T.esc(a.dataset.term)}</b><br>${T.esc(a.dataset.def)}<br><span class="muted small">click for the deep dive →</span>`;
      const r = a.getBoundingClientRect(); tip.style.left = Math.min(window.innerWidth - 340, r.left) + "px"; tip.style.top = r.bottom + 8 + "px"; tip.classList.add("on");
    });
    main.addEventListener("mouseout", e => { if (tip && e.target.closest(".gl-term")) tip.classList.remove("on"); });
  }

  /* ---------------- quizzes + progress ------------------------------------- */
  const PAGE = (location.pathname.split("/").pop() || "index.html").replace(".html", "");
  T.store = { get(k, d) { try { const v = localStorage.getItem("tv:" + k); return v ? JSON.parse(v) : d; } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem("tv:" + k, JSON.stringify(v)); } catch (e) {} } };
  function quizzes() {
    document.querySelectorAll(".quiz").forEach((qz, qi) => {
      const data = JSON.parse(qz.querySelector("script").textContent);
      const key = `quiz:${PAGE}:${qz.id || qi}`, saved = T.store.get(key, {});
      qz.innerHTML = `<div class="quiz-head"><span class="demo-title" style="position:static">Check your understanding</span><span class="quiz-score"></span></div>` + data.map((q, i) => `
        <div class="quiz-q" data-i="${i}"><p><b>${i + 1}.</b> ${q.q}</p><div class="quiz-opts">${q.o.map((o, j) => `<button class="btn quiz-opt" data-j="${j}">${o}</button>`).join("")}</div><div class="quiz-exp"></div></div>`).join("");
      const score = () => { const s = T.store.get(key, {}); const right = Object.values(s).filter(Boolean).length; qz.querySelector(".quiz-score").textContent = `${right} / ${data.length} correct`; const prog = T.store.get("progress", {}); prog[PAGE] = Object.assign(prog[PAGE] || {}, { quiz: right, total: data.length }); T.store.set("progress", prog); };
      qz.querySelectorAll(".quiz-q").forEach(el => {
        const i = +el.dataset.i, q = data[i];
        const show = (j, persist) => {
          el.querySelectorAll(".quiz-opt").forEach((b, k) => { b.disabled = true; b.classList.toggle("right", k === q.a); b.classList.toggle("wrong", k === j && j !== q.a); });
          el.querySelector(".quiz-exp").innerHTML = `${j === q.a ? "✓ <b class='o'>Correct.</b>" : "✗ <b class='r'>Not quite.</b>"} ${q.e}`;
          T.renderMath(el);
          if (persist) { const s = T.store.get(key, {}); s[i] = j === q.a; T.store.set(key, s); score(); }
        };
        el.querySelectorAll(".quiz-opt").forEach(b => (b.onclick = () => show(+b.dataset.j, true)));
        if (saved[i] !== undefined) show(saved[i] ? q.a : (q.a + 1) % q.o.length, false);
      });
      const reset = document.createElement("button"); reset.className = "btn small"; reset.textContent = "↺ reset quiz";
      reset.onclick = () => { T.store.set(key, {}); quizzes.rebuild(qz, data); };
      qz.append(reset); score();
    });
  }
  quizzes.rebuild = (qz, data) => { qz.innerHTML = `<script type="application/json">${JSON.stringify(data)}<\/script>`; quizzes(); };
  function markVisited() { const prog = T.store.get("progress", {}); prog[PAGE] = Object.assign(prog[PAGE] || {}, { visited: Date.now() }); T.store.set("progress", prog); }
  T.reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------------- table of contents + scroll-spy ---------------------- */
  function buildTOC() {
    const toc = document.querySelector(".toc");
    if (!toc) return;
    const heads = [...document.querySelectorAll("main.content h2[id], main.content h3[id]")];
    toc.innerHTML = `<div class="toc-title">On this page</div>` +
      heads.map(h => `<a href="#${h.id}" class="${h.tagName === "H3" ? "sub" : ""}">${h.dataset.toc || h.textContent}</a>`).join("");
    const links = [...toc.querySelectorAll("a")];
    const obs = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
          const act = toc.querySelector("a.active");
          if (act) act.scrollIntoView({ block: "nearest" });
        }
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    heads.forEach(h => obs.observe(h));
  }

  /* ---------------- reveal-on-scroll ------------------------------------ */
  function reveal() {
    const els = document.querySelectorAll(".reveal");
    const obs = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); obs.unobserve(e.target); } }), { threshold: .08 });
    els.forEach(el => obs.observe(el));
  }

  /* ---------------- KaTeX ------------------------------------------------ */
  T.renderMath = function (root) {
    if (!window.renderMathInElement) return;
    window.renderMathInElement(root || document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  };
  T.tex = function (el, src, display = true) {
    if (window.katex) window.katex.render(src, el, { displayMode: display, throwOnError: false });
    else el.textContent = src;
  };

  /* ---------------- maths ------------------------------------------------ */
  T.matmul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
  T.transpose = A => A[0].map((_, j) => A.map(r => r[j]));
  T.add = (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j]));
  T.scale = (A, s) => A.map(r => r.map(x => x * s));
  T.dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  T.softmax = (row, temp = 1) => {
    const m = Math.max(...row.filter(Number.isFinite));
    const e = row.map(x => (Number.isFinite(x) ? Math.exp((x - m) / temp) : 0));
    const s = e.reduce((a, b) => a + b, 0) || 1;
    return e.map(x => x / s);
  };
  T.softmaxRows = (A, temp = 1) => A.map(r => T.softmax(r, temp));
  T.mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  T.variance = a => { const m = T.mean(a); return T.mean(a.map(x => (x - m) ** 2)); };
  T.layerNorm = (row, eps = 1e-5) => { const m = T.mean(row), v = T.variance(row); return row.map(x => (x - m) / Math.sqrt(v + eps)); };
  T.gelu = x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
  T.relu = x => Math.max(0, x);
  T.silu = x => x / (1 + Math.exp(-x));
  T.clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  T.lerp = (a, b, t) => a + (b - a) * t;
  T.ease = t => (t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  T.fmt = (x, d = 2) => {
    if (x === -Infinity) return "−∞";
    if (x === Infinity) return "∞";
    const s = (+x).toFixed(d);
    return s === "-" + (0).toFixed(d) ? (0).toFixed(d) : s.replace("-", "−");
  };
  T.fmtBig = n => {
    const a = Math.abs(n);
    if (a >= 1e12) return (n / 1e12).toFixed(2) + " T";
    if (a >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (a >= 1e6) return (n / 1e6).toFixed(2) + " M";
    if (a >= 1e3) return (n / 1e3).toFixed(1) + " K";
    return String(Math.round(n));
  };
  T.fmtBytes = b => {
    const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
    while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
    return b.toFixed(b < 10 ? 2 : 1) + " " + u[i];
  };
  /* seeded RNG so examples are reproducible */
  T.rng = function (seed = 42) {
    let a = seed >>> 0;
    const r = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    r.normal = () => { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    r.matrix = (n, m, s = 1) => Array.from({ length: n }, () => Array.from({ length: m }, () => +(r.normal() * s).toFixed(2)));
    return r;
  };

  /* ---------------- colour ---------------------------------------------- */
  const HUES = { q: [245, 165, 36], k: [34, 211, 238], v: [167, 139, 250], o: [52, 211, 153], r: [251, 113, 133], b: [96, 165, 250] };
  T.HUES = HUES;
  T.rgba = (h, a) => { const c = HUES[h] || HUES.b; return `rgba(${c[0]},${c[1]},${c[2]},${a})`; };
  /** diverging colour: negatives rose, positives in the given hue */
  T.cellColor = (v, maxAbs, hue = "b") => {
    if (!Number.isFinite(v)) return "transparent";
    const t = T.clamp(Math.abs(v) / (maxAbs || 1), 0, 1);
    return v >= 0 ? T.rgba(hue, .12 + .78 * t) : T.rgba("r", .12 + .7 * t);
  };
  /** sequential colour (for probabilities 0..1) */
  T.heat = (v, hue = "o") => T.rgba(hue, .08 + .88 * T.clamp(v, 0, 1));
  /** viridis-like colormap for canvas heatmaps; t in 0..1 */
  T.viridis = t => {
    t = T.clamp(t, 0, 1);
    const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
    const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
    const c = stops[i].map((a, j) => Math.round(a + (stops[i + 1][j] - a) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  T.viridisArr = t => {
    t = T.clamp(t, 0, 1);
    const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
    const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
    return stops[i].map((a, j) => Math.round(a + (stops[i + 1][j] - a) * f));
  };

  /* ---------------- matrix renderer ------------------------------------- */
  /**
   * T.matrix(M, opts) → HTMLElement
   * opts: title, hue ('q'|'k'|'v'|'o'|'b'), mode ('div'|'prob'), digits,
   *       rowLabels, colLabels, maxAbs, masked(i,j)
   */
  T.matrix = function (M, opts = {}) {
    const { title = "", hue = "b", mode = "div", digits = 2, rowLabels, colLabels, masked } = opts;
    const maxAbs = opts.maxAbs || Math.max(1e-9, ...M.flat().filter(Number.isFinite).map(Math.abs));
    const wrap = document.createElement("div");
    wrap.className = "mat-wrap";
    let html = "";
    if (title) html += `<div class="mat-title">${title}<span class="dims">${M.length}×${M[0].length}</span></div>`;
    html += `<table class="mat">`;
    if (colLabels) html += `<tr>${rowLabels ? "<th></th>" : ""}${colLabels.map(c => `<th>${c}</th>`).join("")}</tr>`;
    M.forEach((r, i) => {
      html += "<tr>";
      if (rowLabels) html += `<th class="rl">${rowLabels[i]}</th>`;
      r.forEach((x, j) => {
        const isM = masked && masked(i, j);
        const bg = isM ? "" : mode === "prob" ? T.heat(x, hue) : T.cellColor(x, maxAbs, hue);
        html += `<td data-i="${i}" data-j="${j}" class="${isM ? "masked" : ""}" style="background:${bg}">${isM ? "−∞" : T.fmt(x, digits)}</td>`;
      });
      html += "</tr>";
    });
    html += "</table>";
    wrap.innerHTML = html;
    wrap.cell = (i, j) => wrap.querySelector(`td[data-i="${i}"][data-j="${j}"]`);
    wrap.clearHL = () => wrap.querySelectorAll("td").forEach(td => td.classList.remove("hl", "hl-row", "hl-col"));
    wrap.hlRow = (i, cls = "hl-row") => wrap.querySelectorAll(`td[data-i="${i}"]`).forEach(td => td.classList.add(cls));
    wrap.hlCol = (j, cls = "hl-col") => wrap.querySelectorAll(`td[data-j="${j}"]`).forEach(td => td.classList.add(cls));
    return wrap;
  };
  T.op = s => { const d = document.createElement("span"); d.className = "mat-op"; d.innerHTML = s; return d; };
  T.row = (...els) => { const d = document.createElement("div"); d.className = "mat-row"; els.forEach(e => d.append(e)); return d; };

  /* ---------------- horizontal bar chart -------------------------------- */
  T.bars = function (el, items, opts = {}) {
    const { hue = "o", digits = 3, max } = opts;
    const m = max || Math.max(1e-9, ...items.map(d => d.value));
    if (!el._bars || el._bars.length !== items.length) {
      el.innerHTML = `<div class="bars">${items.map(() => `<div class="bar-row"><span class="lbl"></span><div class="track"><div class="fill"></div></div><span class="num"></span></div>`).join("")}</div>`;
      el._bars = [...el.querySelectorAll(".bar-row")];
    }
    items.forEach((d, i) => {
      const r = el._bars[i];
      r.querySelector(".lbl").textContent = d.label;
      const f = r.querySelector(".fill");
      f.style.width = (100 * d.value) / m + "%";
      f.style.background = d.color || T.rgba(d.hue || hue, d.dim ? .25 : .85);
      r.querySelector(".num").textContent = d.text != null ? d.text : T.fmt(d.value, digits);
    });
  };

  /* ---------------- stepper --------------------------------------------- */
  /**
   * new T.Stepper(rootEl, steps, {autoplayMs})
   * each step: { title, html, enter(stageEl) }
   */
  T.Stepper = class {
    constructor(root, steps, opts = {}) {
      this.root = root; this.steps = steps; this.i = 0; this.ms = opts.autoplayMs || 2600; this.timer = null;
      root.innerHTML = `
        <div class="stepper-bar">
          <button class="btn" data-a="prev">◀ Prev</button>
          <button class="btn primary" data-a="next">Next ▶</button>
          <button class="btn" data-a="play">▶ Auto-play</button>
          <button class="btn" data-a="reset">↺</button>
          <span class="muted small" data-r="count"></span>
          <div class="stepper-dots">${steps.map((_, i) => `<span data-i="${i}"></span>`).join("")}</div>
        </div>
        <div class="step-explain"></div>
        <div class="step-stage"></div>`;
      this.explain = root.querySelector(".step-explain");
      this.stage = root.querySelector(".step-stage");
      root.querySelector('[data-a="prev"]').onclick = () => { this.stop(); this.go(this.i - 1); };
      root.querySelector('[data-a="next"]').onclick = () => { this.stop(); this.go(this.i + 1); };
      root.querySelector('[data-a="reset"]').onclick = () => { this.stop(); this.go(0); };
      this.playBtn = root.querySelector('[data-a="play"]');
      this.playBtn.onclick = () => (this.timer ? this.stop() : this.play());
      root.querySelectorAll(".stepper-dots span").forEach(s => (s.onclick = () => { this.stop(); this.go(+s.dataset.i); }));
      this.go(0);
    }
    go(i) {
      this.i = T.clamp(i, 0, this.steps.length - 1);
      const s = this.steps[this.i];
      this.explain.innerHTML = `<h4>Step ${this.i + 1} / ${this.steps.length} — ${s.title}</h4>${s.html || ""}`;
      this.root.querySelector('[data-r="count"]').textContent = "";
      this.root.querySelectorAll(".stepper-dots span").forEach((d, j) => { d.className = j === this.i ? "on" : j < this.i ? "done" : ""; });
      this.root.querySelector('[data-a="prev"]').disabled = this.i === 0;
      this.root.querySelector('[data-a="next"]').disabled = this.i === this.steps.length - 1;
      if (s.enter) s.enter(this.stage, this);
      T.renderMath(this.explain);
      T.renderMath(this.stage);
    }
    play() {
      this.playBtn.textContent = "⏸ Pause";
      if (this.i === this.steps.length - 1) this.go(0);
      this.timer = setInterval(() => { if (this.i >= this.steps.length - 1) return this.stop(); this.go(this.i + 1); }, this.ms);
    }
    stop() { clearInterval(this.timer); this.timer = null; this.playBtn.textContent = "▶ Auto-play"; }
    refresh() { this.go(this.i); }
  };

  /* ---------------- canvas helpers -------------------------------------- */
  /** make a canvas crisp on HiDPI; returns ctx with logical w/h */
  T.canvas = function (cv, w, h) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    w = w || cv.clientWidth || cv.width; h = h || cv.clientHeight || cv.height;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.width = w + "px"; cv.style.height = h + "px";
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.W = w; ctx.H = h;
    return ctx;
  };
  /** responsive canvas: fits parent width, keeps aspect; calls draw(ctx) on resize */
  T.fitCanvas = function (cv, aspect, draw, maxH) {
    let ro;
    const go = () => {
      if (!cv.isConnected || !cv.parentElement) { if (ro) ro.disconnect(); return; }
      const w = cv.parentElement.clientWidth;
      let h = Math.round(w * aspect);
      if (maxH) h = Math.min(h, maxH);
      const ctx = T.canvas(cv, w, h);
      draw(ctx);
    };
    go();
    let t, lastW = cv.parentElement.clientWidth;
    ro = new ResizeObserver(() => {
      const w = cv.parentElement ? cv.parentElement.clientWidth : 0;
      if (w === lastW) return;            // only react to width changes (avoids height feedback loops)
      lastW = w; clearTimeout(t); t = setTimeout(go, 80);
    });
    ro.observe(cv.parentElement);
    return go;
  };
  /** run an animation loop only while element is on screen */
  T.animate = function (el, frame) {
    let on = false, raf = 0, last = performance.now();
    let acc = 0;
    const loop = now => {
      const dt = Math.min(.05, (now - last) / 1000); last = now;
      if (T.reducedMotion) { acc += dt; if (acc > .5) { frame(.5, now / 1000); acc = 0; } } else frame(dt, now / 1000);
      if (on) raf = requestAnimationFrame(loop);
    };
    new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting && !on) { on = true; last = performance.now(); raf = requestAnimationFrame(loop); }
      else if (!e.isIntersecting && on) { on = false; cancelAnimationFrame(raf); }
    })).observe(el);
  };
  T.roundRect = (ctx, x, y, w, h, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); };
  T.arrow = (ctx, x1, y1, x2, y2, head = 7) => {
    const a = Math.atan2(y2 - y1, x2 - x1);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(a - .4), y2 - head * Math.sin(a - .4));
    ctx.lineTo(x2 - head * Math.cos(a + .4), y2 - head * Math.sin(a + .4));
    ctx.closePath(); ctx.fill();
  };

  /* ---------------- SVG helper ------------------------------------------ */
  T.svg = (tag, attrs = {}, parent) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };

  /* ---------------- tiny DOM helpers ------------------------------------ */
  T.esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  T.$ = (s, r = document) => r.querySelector(s);
  T.$$ = (s, r = document) => [...r.querySelectorAll(s)];
  /** bind a range input to an <output> and callback */
  T.slider = (id, cb, fmt = v => v) => {
    const el = document.getElementById(id);
    if (!el) return null;
    const out = document.querySelector(`output[for="${id}"]`);
    const go = () => { if (out) out.textContent = fmt(+el.value); cb(+el.value); };
    el.addEventListener("input", go);
    go();
    return el;
  };
  /** pill tab group → callback(value) */
  T.tabs = (container, cb) => {
    const btns = [...container.querySelectorAll("[data-v]")];
    btns.forEach(b => (b.onclick = () => { btns.forEach(x => x.classList.toggle("active", x === b)); cb(b.dataset.v, b); }));
    const first = btns.find(b => b.classList.contains("active")) || btns[0];
    if (first) { first.classList.add("active"); cb(first.dataset.v, first); }
  };

  /* ---------------- boot ------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    buildNav();
    buildTOC();
    reveal();
    markVisited();
    quizzes();
    (window.GLOSSARY ? Promise.resolve() : T.loadScript("js/glossary-data.js")).then(glossaryLinks).catch(() => {});
    if (window.renderMathInElement) T.renderMath();
    else window.addEventListener("load", () => T.renderMath());
  });
})();
