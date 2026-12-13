/* architecture.html — all interactive widgets */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);

  /* ======================================================================
     1. Architecture diagram
     ====================================================================== */
  const INFO = {
    tok: ["Input tokens", "Raw text is split into sub-word tokens and mapped to integer ids. For the decoder during training, the target is <b>shifted right</b> by one with a <code>&lt;bos&gt;</code> token, so position t predicts token t+1.", "#tokenization"],
    emb: ["Embedding", "A lookup table $E\\in\\mathbb{R}^{V\\times d}$. Each token id picks one learned row, so the sequence becomes an $n\\times d$ matrix. In the original paper the values are scaled by $\\sqrt d$.", "#embeddings"],
    pos: ["Positional encoding", "Attention has no built-in sense of order, so position information is <b>added</b> (sinusoidal or learned) or injected by <b>rotating</b> q/k (RoPE).", "#positional"],
    mha: ["Multi-head self-attention", "Every token attends to every token, in both directions. $h$ heads each compute $\\operatorname{softmax}(QK^\\top/\\sqrt{d_k})V$ in a $d/h$ subspace, then the results are concatenated and projected by $W_O$. This is the <b>only</b> place tokens exchange information.", "attention.html"],
    mmha: ["Masked (causal) self-attention", "Same as self-attention, but a mask sets scores for future positions to $-\\infty$, so token $t$ only sees tokens $\\le t$. Training can predict all positions in parallel without cheating.", "attention.html#masking"],
    xattn: ["Cross-attention", "Queries come from the decoder, <b>keys and values from the encoder output</b>. Each target token searches the source sentence for what it needs, like 'chat' looking at 'cat'.", "attention.html#cross"],
    addnorm: ["Add &amp; Norm", "The residual connection adds the sub-layer's input back to its output ($x + F(x)$), and LayerNorm rescales each token vector to zero mean and unit variance. Modern models use the <b>pre-norm</b> form $x+F(\\text{LN}(x))$.", "#residual-norm"],
    norm: ["Final norm", "Pre-norm models apply one last LayerNorm/RMSNorm to the residual stream before the output projection.", "#layernorm"],
    ffn: ["Position-wise feed-forward", "A two-layer MLP applied to each token independently: $d\\to 4d\\to d$ with GELU/SwiGLU. It holds about two-thirds of the parameters and acts like a key–value memory.", "#ffn"],
    linear: ["Linear (unembedding)", "Projects the final $d$-dim vector to $V$ logits, one score per vocabulary entry. Often tied to the embedding matrix ($W_U=E^\\top$).", "#sampling"],
    softmax: ["Softmax", "Turns logits into a probability distribution over the vocabulary. Temperature, top-k and top-p reshape it before sampling.", "#sampling"],
    out: ["Output probabilities", "In training, compare to the true next token with cross-entropy. In inference, sample a token, append it and repeat (autoregression).", "#training-objective"],
    head: ["Task head", "For BERT: an MLM head that predicts masked tokens, or a classifier on the <code>[CLS]</code> vector. Encoder-only models produce <b>contextual embeddings</b> rather than generating text.", "#families"],
  };
  const COL = { tok: "#2d3e63", emb: "#3b82f6", pos: "#60a5fa", mha: "#f5a524", mmha: "#f5a524", xattn: "#fb7185", addnorm: "#34d399", norm: "#34d399", ffn: "#22d3ee", linear: "#a78bfa", softmax: "#a78bfa", out: "#a78bfa", head: "#a78bfa" };

  function layout(variant) {
    const N = [], E = [], R = [], boxes = [];
    const node = (id, key, cx, cy, label, w = 200, h = 32) => N.push({ id, key, cx, cy, label, w, h });
    const chain = ids => { for (let i = 0; i < ids.length - 1; i++) E.push([ids[i], ids[i + 1]]); };
    const stack = (p, cx, enc, w) => {
      node(p + "tok", "tok", cx, 612, variant === "encdec" && p === "d" ? "Outputs (shifted right)" : "Input tokens", w, 26);
      node(p + "emb", "emb", cx, 562, "Embedding", w);
      node(p + "pos", "pos", cx, 515, "+ Positional encoding", w);
    };
    if (variant === "encdec") {
      stack("e", 150, true, 200);
      node("e1", "mha", 150, 445, "Multi-Head Attention");
      node("e2", "addnorm", 150, 402, "Add & Norm", 200, 26);
      node("e3", "ffn", 150, 345, "Feed Forward");
      node("e4", "addnorm", 150, 302, "Add & Norm", 200, 26);
      chain(["etok", "eemb", "epos", "e1", "e2", "e3", "e4"]);
      R.push([150, 480, 402], [150, 380, 302]);
      boxes.push([40, 280, 220, 192, "Encoder ×N"]);
      stack("d", 410, false, 200);
      node("d1", "mmha", 410, 462, "Masked Multi-Head Attn");
      node("d2", "addnorm", 410, 422, "Add & Norm", 200, 24);
      node("d3", "xattn", 410, 372, "Cross-Attention");
      node("d4", "addnorm", 410, 332, "Add & Norm", 200, 24);
      node("d5", "ffn", 410, 285, "Feed Forward");
      node("d6", "addnorm", 410, 245, "Add & Norm", 200, 24);
      node("lin", "linear", 410, 180, "Linear");
      node("sm", "softmax", 410, 132, "Softmax");
      node("out", "out", 410, 78, "Output probabilities", 200, 30);
      chain(["dtok", "demb", "dpos", "d1", "d2", "d3", "d4", "d5", "d6", "lin", "sm", "out"]);
      R.push([410, 490, 422], [410, 397, 332], [410, 312, 245]);
      boxes.push([300, 228, 220, 262, "Decoder ×N"]);
      return { N, E, R, boxes, cross: true, order: ["etok", "eemb", "epos", "e1", "e2", "e3", "e4", "dtok", "demb", "dpos", "d1", "d2", "d3", "d4", "d5", "d6", "lin", "sm", "out"] };
    }
    const cx = 280, w = 240;
    stack("", cx, true, w);
    const isDec = variant === "dec";
    node("b1", isDec ? "mmha" : "mha", cx, 445, isDec ? "Masked Multi-Head Attention" : "Multi-Head Attention (bidirectional)", w);
    node("b2", "addnorm", cx, 402, "Add & Norm", w, 26);
    node("b3", "ffn", cx, 345, "Feed Forward", w);
    node("b4", "addnorm", cx, 302, "Add & Norm", w, 26);
    R.push([cx, 480, 402], [cx, 380, 302]);
    boxes.push([cx - 140, 280, 280, 192, (isDec ? "Decoder block" : "Encoder block") + " ×N"]);
    if (isDec) {
      node("fn", "norm", cx, 230, "Final RMSNorm", w, 26);
      node("lin", "linear", cx, 180, "Linear → V logits", w);
      node("sm", "softmax", cx, 132, "Softmax", w);
      node("out", "out", cx, 78, "Next-token probabilities", w, 30);
      chain(["tok", "emb", "pos", "b1", "b2", "b3", "b4", "fn", "lin", "sm", "out"]);
      return { N, E, R, boxes, order: ["tok", "emb", "pos", "b1", "b2", "b3", "b4", "fn", "lin", "sm", "out"] };
    }
    node("hd", "head", cx, 215, "Task head (MLM / [CLS] classifier)", w);
    node("out", "out", cx, 140, "Contextual embeddings / labels", w, 30);
    chain(["tok", "emb", "pos", "b1", "b2", "b3", "b4", "hd", "out"]);
    return { N, E, R, boxes, order: ["tok", "emb", "pos", "b1", "b2", "b3", "b4", "hd", "out"] };
  }

  const svg = $("archSvg");
  let cur = null;
  function drawArch(variant) {
    svg.innerHTML = "";
    const L = (cur = layout(variant));
    const defs = T.svg("defs", {}, svg);
    const mk = T.svg("marker", { id: "ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    T.svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "#93a3c0" }, mk);
    const mk2 = T.svg("marker", { id: "ah2", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    T.svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "#34d399" }, mk2);
    L.boxes.forEach(([x, y, w, h, label]) => {
      T.svg("rect", { x, y, width: w, height: h, rx: 14, fill: "rgba(34,211,238,.03)", stroke: "#2d3e63", "stroke-dasharray": "5 4" }, svg);
      T.svg("text", { x: x + 4, y: y - 6, fill: "#93a3c0", "font-size": 12, "font-weight": 700 }, svg).textContent = label;
    });
    const byId = Object.fromEntries(L.N.map(n => [n.id, n]));
    L.E.forEach(([a, b]) => {
      const A = byId[a], B = byId[b];
      T.svg("line", { x1: A.cx, y1: A.cy - A.h / 2, x2: B.cx, y2: B.cy + B.h / 2 + 2, stroke: "#93a3c0", "stroke-width": 1.5, "marker-end": "url(#ah)" }, svg);
    });
    L.R.forEach(([cx, y1, y2]) => {
      const x = cx - (byId.e1 && cx === 150 ? 112 : cx === 410 ? 112 : 132);
      T.svg("path", { d: `M${cx},${y1} H${x} V${y2} H${x + 10}`, fill: "none", stroke: "#34d399", "stroke-width": 1.5, "stroke-dasharray": "4 3", "marker-end": "url(#ah2)" }, svg);
    });
    if (L.cross) {
      T.svg("path", { d: "M150,286 V255 H285 V372 H306", fill: "none", stroke: "#fb7185", "stroke-width": 2, "marker-end": "url(#ah)" }, svg);
      T.svg("text", { x: 218, y: 248, fill: "#fb7185", "font-size": 11, "text-anchor": "middle" }, svg).textContent = "encoder output → K, V";
    }
    L.N.forEach(n => {
      const g = T.svg("g", { class: "flow-node", "data-id": n.id }, svg);
      T.svg("rect", { x: n.cx - n.w / 2, y: n.cy - n.h / 2, width: n.w, height: n.h, rx: 8, fill: COL[n.key] + "26", stroke: COL[n.key], "stroke-width": 1.5 }, g);
      T.svg("text", { x: n.cx, y: n.cy + 4.5, fill: "#e6ecf7", "font-size": 13, "text-anchor": "middle", "font-weight": 600 }, g).textContent = n.label;
      g.addEventListener("click", () => showInfo(n.key, n.id));
    });
    T.svg("text", { x: 280, y: 30, fill: "#5f6f8f", "font-size": 12, "text-anchor": "middle" }, svg).textContent = "data flows bottom → top";
  }
  function showInfo(key, id) {
    const [t, h, a] = INFO[key];
    $("archInfo").innerHTML = `<h4>${t}</h4><p>${h}</p><p><a href="${a}">Deep dive →</a></p>`;
    T.renderMath($("archInfo"));
    T.$$(".flow-node rect", svg).forEach(r => r.setAttribute("stroke-width", 1.5));
    const g = svg.querySelector(`[data-id="${id}"] rect`);
    if (g) g.setAttribute("stroke-width", 4);
  }
  let playT = null;
  $("archPlay").onclick = () => {
    clearInterval(playT);
    let i = 0; const order = cur.order;
    playT = setInterval(() => {
      if (i >= order.length) return clearInterval(playT);
      const n = cur.N.find(x => x.id === order[i]);
      showInfo(n.key, n.id);
      const g = svg.querySelector(`[data-id="${n.id}"] rect`);
      g.animate([{ fill: COL[n.key] + "26" }, { fill: COL[n.key] + "cc" }, { fill: COL[n.key] + "26" }], { duration: 900 });
      i++;
    }, 900);
  };
  T.tabs($("archVariant"), v => { clearInterval(playT); drawArch(v); });

  /* ======================================================================
     2. BPE trainer
     ====================================================================== */
  let bpe;
  function bpeInit() {
    const text = $("bpeCorpus").value.trim().split(/\s+/);
    const counts = {};
    text.forEach(w => (counts[w] = (counts[w] || 0) + 1));
    bpe = { words: Object.entries(counts).map(([w, c]) => ({ syms: [...w, "_"], c, fresh: new Set() })), merges: [] };
    bpeRender();
  }
  function bpePairs() {
    const p = new Map();
    bpe.words.forEach(w => { for (let i = 0; i < w.syms.length - 1; i++) { const k = w.syms[i] + "\u0001" + w.syms[i + 1]; p.set(k, (p.get(k) || 0) + w.c); } });
    return [...p.entries()].sort((a, b) => b[1] - a[1]);
  }
  function applyMerge(syms, a, b, mark) {
    const out = [];
    for (let i = 0; i < syms.length; i++) {
      if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) { out.push(a + b); if (mark) mark.add(out.length - 1); i++; }
      else out.push(syms[i]);
    }
    return out;
  }
  function bpeStep() {
    const pairs = bpePairs();
    if (!pairs.length) return false;
    const [a, b] = pairs[0][0].split("\u0001");
    bpe.merges.push([a, b, pairs[0][1]]);
    bpe.words.forEach(w => { w.fresh = new Set(); w.syms = applyMerge(w.syms, a, b, w.fresh); });
    return true;
  }
  function bpeRender() {
    $("bpeWords").innerHTML = bpe.words.map(w =>
      `<span class="bpe-word">${w.syms.map((s, i) => `<span class="sym ${w.fresh.has(i) ? "new" : ""}">${s}</span>`).join("")}<span class="cnt">×${w.c}</span></span>`).join("");
    const pairs = bpePairs().slice(0, 6);
    T.bars($("bpePairs"), pairs.map(([k, c], i) => ({ label: k.replace("\u0001", " + "), value: c, text: String(c), hue: i === 0 ? "q" : "v" })), {});
    $("bpeMerges").innerHTML = bpe.merges.length ? bpe.merges.map(([a, b, c], i) => `${i + 1}. ${a} + ${b} → <b class="q">${a + b}</b> <span class="muted">(${c})</span>`).join("<br>") : "<i>no merges yet: the vocabulary is just characters</i>";
    bpeTokenize();
  }
  function bpeTokenize() {
    const base = [...new Set(($("bpeCorpus").value + " ").replace(/\s/g, "").split(""))].sort().concat("_");
    const vocab = base.concat(bpe.merges.map(([a, b]) => a + b));
    const toks = [];
    $("bpeInput").value.trim().split(/\s+/).filter(Boolean).forEach(w => {
      let s = [...w.toLowerCase(), "_"];
      bpe.merges.forEach(([a, b]) => (s = applyMerge(s, a, b)));
      s.forEach(t => toks.push(t));
    });
    $("bpeOut").innerHTML = toks.map(t => { const id = vocab.indexOf(t); return `<span class="tok">${t}<span class="id">${id < 0 ? "UNK" : id}</span></span>`; }).join("") +
      `<span class="muted small" style="align-self:center">→ ${toks.length} tokens, vocab size ${vocab.length}</span>`;
  }
  $("bpeStep").onclick = () => { bpeStep(); bpeRender(); };
  $("bpeRun").onclick = () => { for (let i = 0; i < 10; i++) bpeStep(); bpeRender(); };
  $("bpeReset").onclick = bpeInit;
  $("bpeCorpus").onchange = bpeInit;
  $("bpeInput").oninput = bpeTokenize;
  bpeInit();

  /* ======================================================================
     3. Embeddings
     ====================================================================== */
  const VOC = ["<pad>", "the", "cat", "sat", "on", "mat", "dog", "ran", "a", "."];
  const Emb = T.rng(7).matrix(10, 6, .6);
  const embMat = T.matrix(Emb, { title: "E", hue: "b", rowLabels: VOC.map((w, i) => `${i}:${T.esc(w)}`), colLabels: [0, 1, 2, 3, 4, 5].map(i => "d" + i) });
  $("embTable").append(embMat);
  const sent = ["the", "cat", "sat", "on", "the", "mat"];
  $("embTokens").innerHTML = sent.map((w, i) => `<span class="tok" data-w="${w}">${w}<span class="id">${VOC.indexOf(w)}</span></span>`).join("");
  T.$$("#embTokens .tok").forEach(el => (el.onclick = () => {
    T.$$("#embTokens .tok").forEach(x => x.classList.toggle("sel", x === el));
    embMat.clearHL(); embMat.hlRow(VOC.indexOf(el.dataset.w), "hl");
  }));
  T.$("#embTokens .tok").click();

  const SEM = {
    king: [2.6, 3.0], queen: [2.6, 1.2], man: [0.6, 2.8], woman: [0.6, 1.0], prince: [3.4, 2.6], princess: [3.4, 0.8],
    paris: [-1.4, -0.8], france: [-3.0, -1.3], italy: [-3.1, -2.8], rome: [-1.5, -2.3], germany: [-3.2, -0.2], berlin: [-1.6, 0.3],
    walk: [0.4, -2.4], walking: [1.9, -1.8], swim: [0.3, -3.6], swimming: [1.8, -3.0], run: [0.7, -1.4], running: [2.2, -0.8],
    cat: [-2.4, 2.6], dog: [-1.8, 3.2], kitten: [-2.9, 2.0], puppy: [-2.2, 3.7],
  };
  const embCv = $("embCanvas");
  let embCtx, anim = null;
  const toPx = (ctx, [x, y]) => [ctx.W / 2 + x * ctx.W / 9.5, ctx.H / 2 - y * ctx.H / 9];
  function drawSem(extra) {
    const ctx = embCtx; if (!ctx) return;
    ctx.clearRect(0, 0, ctx.W, ctx.H);
    ctx.strokeStyle = "#16213a";
    for (let i = -4; i <= 4; i++) { const [a, b] = toPx(ctx, [i, -4.5]), [c, d] = toPx(ctx, [i, 4.5]); ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c, d); ctx.stroke(); const [e, f] = toPx(ctx, [-4.5, i]), [g, h] = toPx(ctx, [4.5, i]); ctx.beginPath(); ctx.moveTo(e, f); ctx.lineTo(g, h); ctx.stroke(); }
    ctx.font = "12px Inter"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    for (const w in SEM) {
      const [x, y] = toPx(ctx, SEM[w]);
      const hi = extra && extra.words.includes(w), ans = extra && extra.answer === w;
      ctx.fillStyle = ans ? "#34d399" : hi ? "#f5a524" : "#60a5fa";
      ctx.beginPath(); ctx.arc(x, y, ans ? 6 : 4, 0, 7); ctx.fill();
      ctx.fillStyle = ans ? "#34d399" : hi ? "#f5a524" : "#93a3c0"; ctx.fillText(w, x + 7, y);
    }
    if (extra) extra.draw(ctx);
  }
  T.fitCanvas(embCv, .62, c => { embCtx = c; drawSem(); }, 320);
  T.$$("[data-an]").forEach(b => (b.onclick = () => {
    const [a, bb, c] = b.dataset.an.split(",");
    const A = SEM[a], B = SEM[bb], C = SEM[c];
    const R = [A[0] - B[0] + C[0], A[1] - B[1] + C[1]];
    let best = null, bd = 1e9;
    for (const w in SEM) { if ([a, bb, c].includes(w)) continue; const d = Math.hypot(SEM[w][0] - R[0], SEM[w][1] - R[1]); if (d < bd) { bd = d; best = w; } }
    const t0 = performance.now();
    cancelAnimationFrame(anim);
    const step = now => {
      const t = T.clamp((now - t0) / 1600, 0, 1);
      drawSem({
        words: [a, bb, c], answer: t > .95 ? best : null,
        draw(ctx) {
          ctx.lineWidth = 2;
          const [bx, by] = toPx(ctx, B), [ax, ay] = toPx(ctx, A), [cx, cy] = toPx(ctx, C);
          ctx.strokeStyle = ctx.fillStyle = "#a78bfa"; T.arrow(ctx, bx, by, ax, ay);
          const e = T.ease(T.clamp(t * 1.4, 0, 1));
          const ox = T.lerp(bx, cx, e), oy = T.lerp(by, cy, e);
          ctx.strokeStyle = ctx.fillStyle = "#34d399"; T.arrow(ctx, ox, oy, ox + (ax - bx), oy + (ay - by));
          ctx.lineWidth = 1;
          ctx.fillStyle = "#e6ecf7"; ctx.font = "12px JetBrains Mono"; ctx.textAlign = "left";
          ctx.fillText(`${a} − ${bb} + ${c} ≈ ${t > .95 ? best : "?"}`, 10, 16);
        },
      });
      if (t < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }));

  /* ======================================================================
     4. Positional encoding
     ====================================================================== */
  const pe = (p, i, d) => { const k = Math.floor(i / 2), w = Math.pow(10000, (2 * k) / d); return i % 2 ? Math.cos(p / w) : Math.sin(p / w); };
  let peCtx, peW, peD = 128, peN = 100;
  function drawPE() {
    if (!peCtx) return;
    const ctx = peCtx; ctx.clearRect(0, 0, ctx.W, ctx.H);
    const cw = ctx.W / peD, ch = ctx.H / peN;
    for (let p = 0; p < peN; p++) for (let i = 0; i < peD; i++) { ctx.fillStyle = T.viridis((pe(p, i, peD) + 1) / 2); ctx.fillRect(i * cw, p * ch, cw + .5, ch + .5); }
    if (!peW) return;
    const w = peW; w.clearRect(0, 0, w.W, w.H);
    const dims = [0, 2, 6, 14].filter(d => d < peD), hues = ["q", "k", "v", "o"];
    dims.forEach((dim, j) => {
      w.strokeStyle = T.rgba(hues[j], .9); w.lineWidth = 1.6; w.beginPath();
      for (let p = 0; p <= peN; p += .25) { const x = (p / peN) * w.W, y = w.H / 2 - pe(p, dim, peD) * (w.H / 2 - 12); p ? w.lineTo(x, y) : w.moveTo(x, y); }
      w.stroke(); w.fillStyle = T.rgba(hues[j], 1); w.font = "11px JetBrains Mono"; w.fillText("dim " + dim, 6 + j * 62, 12);
    });
    w.lineWidth = 1;
  }
  T.fitCanvas($("peCanvas"), .4, c => { peCtx = c; drawPE(); }, 280);
  T.fitCanvas($("peWaves"), .22, c => { peW = c; drawPE(); }, 170);
  T.slider("peD", v => { peD = v; drawPE(); });
  T.slider("peN", v => { peN = v; drawPE(); });
  $("peCanvas").addEventListener("mousemove", e => {
    const r = e.target.getBoundingClientRect();
    const i = Math.floor(((e.clientX - r.left) / r.width) * peD), p = Math.floor(((e.clientY - r.top) / r.height) * peN);
    const k = Math.floor(i / 2);
    $("peReadout").innerHTML = `position <b>${p}</b>, dim <b>${i}</b> → ${i % 2 ? "cos" : "sin"}(${p} / 10000<sup>${(2 * k)}/${peD}</sup>) = <b class="o">${T.fmt(pe(p, i, peD), 4)}</b> &nbsp; (wavelength ≈ ${T.fmt(2 * Math.PI * Math.pow(10000, 2 * k / peD), 1)} positions)`;
  });

  /* RoPE */
  let ropeCtx, rM = 3, rN = 5, rT = .35;
  const qA = .35, kA = 1.1, qL = 1, kL = .85;
  function drawRope() {
    const ctx = ropeCtx; if (!ctx) return;
    ctx.clearRect(0, 0, ctx.W, ctx.H);
    const cx = ctx.W / 2, cy = ctx.H / 2, R = Math.min(cx, cy) - 20;
    ctx.strokeStyle = "#22304d"; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
    const aq = qA + rM * rT, ak = kA + rN * rT;
    // ghost originals
    ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
    ctx.strokeStyle = ctx.fillStyle = T.rgba("q", .35); T.arrow(ctx, cx, cy, cx + Math.cos(qA) * R * qL, cy - Math.sin(qA) * R * qL);
    ctx.strokeStyle = ctx.fillStyle = T.rgba("k", .35); T.arrow(ctx, cx, cy, cx + Math.cos(kA) * R * kL, cy - Math.sin(kA) * R * kL);
    ctx.setLineDash([]); ctx.lineWidth = 3;
    ctx.strokeStyle = ctx.fillStyle = "#f5a524"; T.arrow(ctx, cx, cy, cx + Math.cos(aq) * R * qL, cy - Math.sin(aq) * R * qL, 10);
    ctx.strokeStyle = ctx.fillStyle = "#22d3ee"; T.arrow(ctx, cx, cy, cx + Math.cos(ak) * R * kL, cy - Math.sin(ak) * R * kL, 10);
    ctx.lineWidth = 2; ctx.strokeStyle = "#34d399"; ctx.beginPath();
    ctx.arc(cx, cy, R * .3, -aq, -ak, ak > aq); ctx.stroke(); ctx.lineWidth = 1;
    ctx.font = "12px JetBrains Mono"; ctx.fillStyle = "#f5a524"; ctx.fillText(`Rₘq (m=${rM})`, cx + Math.cos(aq) * R * qL + 4, cy - Math.sin(aq) * R * qL);
    ctx.fillStyle = "#22d3ee"; ctx.fillText(`Rₙk (n=${rN})`, cx + Math.cos(ak) * R * kL + 4, cy - Math.sin(ak) * R * kL);
    $("ropeRel").textContent = rN - rM;
    $("ropeDot").textContent = T.fmt(qL * kL * Math.cos(ak - aq), 4);
  }
  T.fitCanvas($("ropeCanvas"), .75, c => { ropeCtx = c; drawRope(); }, 300);
  const sM = T.slider("ropeM", v => { rM = v; drawRope(); }), sN = T.slider("ropeN", v => { rN = v; drawRope(); });
  T.slider("ropeT", v => { rT = v; drawRope(); });
  $("ropeShift").onclick = () => {
    if (rM >= 20 || rN >= 20) { const mn = Math.min(rM, rN); rM -= mn; rN -= mn; }
    sM.value = rM + 1; sN.value = rN + 1; sM.dispatchEvent(new Event("input")); sN.dispatchEvent(new Event("input"));
  };

  /* ======================================================================
     5. Residual gradient simulation
     ====================================================================== */
  let resCtx, resL = 48, resG = .85;
  function drawRes() {
    const ctx = resCtx; if (!ctx) return;
    const d = 32, r = T.rng(11);
    let gp = Array.from({ length: d }, () => r.normal()), gr = gp.slice();
    const n0 = Math.hypot(...gp); gp = gp.map(x => x / n0); gr = gr.map(x => x / n0);
    const plain = [1], res = [1], alpha = 1 / Math.sqrt(resL);
    for (let l = 0; l < resL; l++) {
      const W = Array.from({ length: d }, () => Array.from({ length: d }, () => (r.normal() * resG) / Math.sqrt(d)));
      gp = W.map(row => T.dot(row, gp));
      gr = gr.map((x, i) => x + alpha * T.dot(W[i], gr));
      plain.push(Math.hypot(...gp)); res.push(Math.hypot(...gr));
    }
    ctx.clearRect(0, 0, ctx.W, ctx.H);
    const pad = 40, lo = -8, hi = 3;
    const Y = v => pad / 2 + (ctx.H - pad) * (1 - (T.clamp(Math.log10(Math.max(v, 1e-12)), lo, hi) - lo) / (hi - lo));
    const X = l => pad + (ctx.W - pad - 10) * (l / resL);
    ctx.strokeStyle = "#16213a"; ctx.fillStyle = "#5f6f8f"; ctx.font = "10px JetBrains Mono";
    for (let e = lo; e <= hi; e++) { ctx.beginPath(); ctx.moveTo(pad, Y(10 ** e)); ctx.lineTo(ctx.W, Y(10 ** e)); ctx.stroke(); if (e % 2 === 0) ctx.fillText("1e" + e, 2, Y(10 ** e) + 3); }
    [[plain, "#fb7185"], [res, "#34d399"]].forEach(([a, c]) => { ctx.strokeStyle = c; ctx.lineWidth = 2.2; ctx.beginPath(); a.forEach((v, l) => (l ? ctx.lineTo(X(l), Y(v)) : ctx.moveTo(X(l), Y(v)))); ctx.stroke(); });
    ctx.lineWidth = 1; ctx.fillStyle = "#93a3c0"; ctx.fillText("‖∂L/∂x‖ (log)  ← output layer … input layer →", pad + 4, ctx.H - 4);
    ctx.fillStyle = "#fb7185"; ctx.fillText("no residual: " + plain[resL].toExponential(1), ctx.W - 190, 18);
    ctx.fillStyle = "#34d399"; ctx.fillText("with residual: " + res[resL].toFixed(2), ctx.W - 190, 32);
  }
  T.fitCanvas($("resCanvas"), .32, c => { resCtx = c; drawRes(); }, 240);
  T.slider("resL", v => { resL = v; drawRes(); });
  T.slider("resG", v => { resG = v; drawRes(); });

  /* ======================================================================
     6. LayerNorm
     ====================================================================== */
  const lnBase = [.5, -1.2, 2.1, .3, -.4, 1.6, -2.0, .9];
  const ln = { shift: 2, scale: 3, g: 1, b: 0, mode: "ln" };
  let lnCtx;
  function drawLN() {
    const x = lnBase.map(v => v * ln.scale + ln.shift);
    const d = x.length, mu = T.mean(x), v = T.variance(x), ms = T.mean(x.map(a => a * a));
    const y = ln.mode === "ln" ? x.map(a => ln.g * (a - mu) / Math.sqrt(v + 1e-5) + ln.b) : x.map(a => ln.g * a / Math.sqrt(ms + 1e-5));
    const ctx = lnCtx;
    if (ctx) {
      ctx.clearRect(0, 0, ctx.W, ctx.H);
      const half = ctx.W / 2, mid = ctx.H / 2, lim = Math.max(8, ...x.map(Math.abs)), sc = (ctx.H / 2 - 22) / lim, sc2 = (ctx.H / 2 - 22) / 3.2;
      const bw = (half - 50) / d;
      const panel = (ox, vals, s, hue, title, meanV) => {
        ctx.strokeStyle = "#2d3e63"; ctx.beginPath(); ctx.moveTo(ox, mid); ctx.lineTo(ox + half - 30, mid); ctx.stroke();
        vals.forEach((a, i) => { ctx.fillStyle = T.rgba(hue, .8); const h = a * s; ctx.fillRect(ox + 6 + i * bw, mid - Math.max(h, 0), bw - 5, Math.abs(h)); });
        if (meanV != null) { ctx.strokeStyle = "#f5a524"; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(ox, mid - meanV * s); ctx.lineTo(ox + half - 30, mid - meanV * s); ctx.stroke(); ctx.setLineDash([]); }
        ctx.fillStyle = "#93a3c0"; ctx.font = "11px JetBrains Mono"; ctx.fillText(title, ox + 4, 14);
      };
      panel(10, x, sc, "b", `input x  (μ dashed)`, ln.mode === "ln" ? mu : null);
      panel(half + 10, y, sc2, "o", ln.mode === "ln" ? "LN(x): mean 0, std γ, shifted by β" : "RMSNorm(x): RMS = γ", null);
      ctx.fillStyle = "#e6ecf7"; ctx.font = "16px Inter"; ctx.fillText("→", half - 14, mid + 5);
    }
    $("lnMath").innerHTML = "";
    const tex = ln.mode === "ln"
      ? `\\mu=${T.fmt(mu, 3)},\\;\\sigma=${T.fmt(Math.sqrt(v), 3)}\\;\\Rightarrow\\; \\text{LN}(x)_0=${T.fmt(ln.g, 1)}\\cdot\\frac{${T.fmt(x[0], 2)}-(${T.fmt(mu, 2)})}{${T.fmt(Math.sqrt(v), 3)}}+${T.fmt(ln.b, 1)}=${T.fmt(y[0], 3)}`
      : `\\text{RMS}=\\sqrt{\\tfrac1d\\textstyle\\sum x_j^2}=${T.fmt(Math.sqrt(ms), 3)}\\;\\Rightarrow\\;\\text{RMSNorm}(x)_0=${T.fmt(ln.g, 1)}\\cdot\\frac{${T.fmt(x[0], 2)}}{${T.fmt(Math.sqrt(ms), 3)}}=${T.fmt(y[0], 3)}`;
    T.tex($("lnMath"), tex);
  }
  T.fitCanvas($("lnCanvas"), .32, c => { lnCtx = c; drawLN(); }, 240);
  T.slider("lnShift", v => { ln.shift = v; drawLN(); });
  T.slider("lnScale", v => { ln.scale = v; drawLN(); });
  T.slider("lnGamma", v => { ln.g = v; drawLN(); });
  T.slider("lnBeta", v => { ln.b = v; drawLN(); });
  T.tabs($("lnMode"), v => { ln.mode = v; drawLN(); });
  window.addEventListener("load", drawLN);

  /* ======================================================================
     7. Activation functions
     ====================================================================== */
  const ACTS = { relu: [T.relu, "#fb7185", "ReLU"], gelu: [T.gelu, "#22d3ee", "GELU"], silu: [T.silu, "#a78bfa", "SiLU"], glu: [x => x * T.silu(x), "#f5a524", "x·SiLU(x)"] };
  let actCtx; const actOn = new Set(["relu", "gelu", "silu"]);
  function drawAct() {
    const ctx = actCtx; if (!ctx) return;
    ctx.clearRect(0, 0, ctx.W, ctx.H);
    const X = x => (x + 4) / 8 * ctx.W, Y = y => ctx.H * .75 - y * ctx.H / 7;
    ctx.strokeStyle = "#22304d"; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(ctx.W, Y(0)); ctx.moveTo(X(0), 0); ctx.lineTo(X(0), ctx.H); ctx.stroke();
    let k = 0;
    actOn.forEach(a => {
      const [f, c, name] = ACTS[a];
      ctx.strokeStyle = c; ctx.lineWidth = 2.2; ctx.beginPath();
      for (let px = 0; px <= ctx.W; px += 2) { const x = px / ctx.W * 8 - 4; const y = Y(f(x)); px ? ctx.lineTo(px, y) : ctx.moveTo(px, y); }
      ctx.stroke(); ctx.fillStyle = c; ctx.font = "12px JetBrains Mono"; ctx.fillText(name, 10, 18 + 16 * k++);
    });
    ctx.lineWidth = 1;
  }
  T.fitCanvas($("actCanvas"), .3, c => { actCtx = c; drawAct(); }, 260);
  T.$$("#actPick [data-act]").forEach(b => (b.onclick = () => { const a = b.dataset.act; actOn.has(a) ? actOn.delete(a) : actOn.add(a); b.classList.toggle("active", actOn.has(a)); drawAct(); }));

  /* ======================================================================
     8. MoE router animation
     ====================================================================== */
  (function moe() {
    const cv = $("moeCanvas"); let ctx;
    T.fitCanvas(cv, .4, c => (ctx = c), 280);
    const NE = 8, words = ["The", "cat", "def", "sum(", "Paris", "λx", "7×8", "je", "suis", "{", "photo", "DNA"];
    const bias = words.map((_, i) => Array.from({ length: NE }, (_, e) => Math.sin(i * 3.1 + e * 1.7) * 2));
    const load = new Array(NE).fill(0), toks = [], parts = [];
    let spawn = 0, wi = 0;
    const r = T.rng(5);
    T.animate(cv, dt => {
      if (!ctx) return;
      const W = ctx.W, H = ctx.H, rx = W * .38, ex = W * .78;
      const ey = e => 22 + e * ((H - 40) / (NE - 1));
      spawn -= dt;
      if (spawn <= 0) {
        spawn = .7;
        const i = wi++ % words.length;
        const logits = bias[i].map(b => b + r.normal() * .6);
        const top = logits.map((v, e) => [v, e]).sort((a, b) => b[0] - a[0]).slice(0, 2);
        const g = T.softmax(top.map(t => t[0]));
        toks.push({ w: words[i], x: 10, top: top.map((t, j) => ({ e: t[1], g: g[j] })) });
      }
      ctx.clearRect(0, 0, W, H);
      // router
      T.roundRect(ctx, rx - 34, H / 2 - 40, 68, 80, 10); ctx.fillStyle = "rgba(245,165,36,.12)"; ctx.fill(); ctx.strokeStyle = "#f5a524"; ctx.stroke();
      ctx.fillStyle = "#f5a524"; ctx.font = "600 12px Inter"; ctx.textAlign = "center"; ctx.fillText("Router", rx, H / 2 - 4); ctx.font = "10px JetBrains Mono"; ctx.fillText("top-2", rx, H / 2 + 12);
      // experts
      for (let e = 0; e < NE; e++) {
        const y = ey(e);
        T.roundRect(ctx, ex - 40, y - 11, 80, 22, 6); ctx.fillStyle = "rgba(34,211,238,.1)"; ctx.fill(); ctx.strokeStyle = "#22d3ee"; ctx.stroke();
        ctx.fillStyle = "#e6ecf7"; ctx.font = "11px Inter"; ctx.fillText("FFN " + (e + 1), ex, y + 4);
        load[e] *= Math.pow(.6, dt);
        ctx.fillStyle = T.rgba("o", .8); ctx.fillRect(ex + 50, y - 7, Math.min(W - ex - 60, load[e] * 18), 14);
      }
      ctx.textAlign = "left";
      // tokens moving to router
      for (let i = toks.length - 1; i >= 0; i--) {
        const t = toks[i]; t.x += dt * (rx - 40) / .9;
        const y = H / 2;
        if (t.x >= rx - 34) {
          t.top.forEach(s => parts.push({ e: s.e, g: s.g, p: 0, w: t.w }));
          toks.splice(i, 1); continue;
        }
        ctx.fillStyle = "#16213a"; T.roundRect(ctx, t.x - 4, y - 11, ctx.measureText(t.w).width + 12, 22, 5); ctx.fill();
        ctx.strokeStyle = "#2d3e63"; ctx.stroke(); ctx.fillStyle = "#e6ecf7"; ctx.font = "11px JetBrains Mono"; ctx.fillText(t.w, t.x + 2, y + 4);
      }
      for (let i = parts.length - 1; i >= 0; i--) {
        const p = parts[i]; p.p += dt * 1.4;
        const y1 = H / 2, y2 = ey(p.e), x1 = rx + 34, x2 = ex - 40;
        ctx.strokeStyle = T.rgba("q", .15 + .5 * p.g); ctx.lineWidth = 1 + p.g * 5;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2, y2); ctx.stroke(); ctx.lineWidth = 1;
        const tt = T.clamp(p.p, 0, 1), mx = (x1 + x2) / 2;
        const bx = (1 - tt) ** 3 * x1 + 3 * (1 - tt) ** 2 * tt * mx + 3 * (1 - tt) * tt * tt * mx + tt ** 3 * x2;
        const by = (1 - tt) ** 3 * y1 + 3 * (1 - tt) ** 2 * tt * y1 + 3 * (1 - tt) * tt * tt * y2 + tt ** 3 * y2;
        ctx.fillStyle = "#f5a524"; ctx.beginPath(); ctx.arc(bx, by, 3 + p.g * 3, 0, 7); ctx.fill();
        ctx.fillStyle = "#93a3c0"; ctx.font = "10px JetBrains Mono"; ctx.fillText(p.g.toFixed(2), bx + 6, by - 4);
        if (p.p >= 1) { load[p.e] += 1; parts.splice(i, 1); }
      }
    });
  })();

  /* ======================================================================
     9. Full block walkthrough
     ====================================================================== */
  function buildBlock(seed) {
    const r = T.rng(seed);
    const Etok = r.matrix(3, 4, .8);
    const P = [0, 1, 2].map(p => [0, 1, 2, 3].map(i => +pe(p, i, 4).toFixed(2)));
    const X0 = T.add(Etok, P).map(row => row.map(v => +v.toFixed(2)));
    const Wq = r.matrix(4, 4, .6), Wk = r.matrix(4, 4, .6), Wv = r.matrix(4, 4, .6), Wo = r.matrix(4, 4, .5), W1 = r.matrix(4, 8, .5), W2 = r.matrix(8, 4, .4);
    const Xn = X0.map(row => T.layerNorm(row));
    const Q = T.matmul(Xn, Wq), K = T.matmul(Xn, Wk), V = T.matmul(Xn, Wv);
    const S = T.scale(T.matmul(Q, T.transpose(K)), 1 / 2);
    const A = T.softmaxRows(S);
    const Z = T.matmul(A, V), O = T.matmul(Z, Wo);
    const X1 = T.add(X0, O);
    const X1n = X1.map(row => T.layerNorm(row));
    const Hpre = T.matmul(X1n, W1), H = Hpre.map(row => row.map(T.gelu));
    const F = T.matmul(H, W2), X2 = T.add(X1, F);
    return { Etok, P, X0, Wq, Wk, Wv, Wo, W1, W2, Xn, Q, K, V, S, A, Z, O, X1, X1n, Hpre, H, F, X2 };
  }
  const tl = ["the", "cat", "sat"];
  let B = buildBlock(21), stepper;
  function blockSteps() {
    const m = (M, title, hue = "b", extra = {}) => T.matrix(M, Object.assign({ title, hue, rowLabels: extra.noRows ? null : tl }, extra));
    const put = (st, ...rows) => { st.innerHTML = ""; rows.forEach(r => st.append(r)); };
    return [
      { title: "Embedding + position", html: `Look up each token's row in $E$ and add the sinusoidal position vector. This is the start of the <b>residual stream</b> $X^{(0)}$.`,
        enter: st => put(st, T.row(m(B.Etok, "E[tokens]"), T.op("+"), m(B.P, "PE"), T.op("="), m(B.X0, "X⁽⁰⁾", "o"))) },
      { title: "LayerNorm (pre-norm)", html: `Normalize each row to mean 0 and variance 1. Row "the": mean ${T.fmt(T.mean(B.X0[0]))}, std ${T.fmt(Math.sqrt(T.variance(B.X0[0])))}. We feed $\\text{LN}(X)$ into attention, but keep $X$ for the residual.`,
        enter: st => put(st, T.row(m(B.X0, "X⁽⁰⁾"), T.op("→ LN →"), m(B.Xn, "X̂", "o"))) },
      { title: "Project to Q, K, V", html: `Three learned $4\\times4$ matrices give every token a query, a key and a value: $Q=\\hat XW_Q$, $K=\\hat XW_K$, $V=\\hat XW_V$.`,
        enter: st => put(st, T.row(m(B.Xn, "X̂"), T.op("·"), m(B.Wq, "W_Q", "q", { noRows: true }), T.op("="), m(B.Q, "Q", "q")), T.row(m(B.K, "K", "k"), m(B.V, "V", "v"))) },
      { title: "Scores QKᵀ / √dₖ", html: `Each score is a dot product of one query with one key, divided by $\\sqrt{4}=2$. For example, "sat" → "cat": $(${B.Q[2].map(x => T.fmt(x)).join(",")})\\cdot(${B.K[1].map(x => T.fmt(x)).join(",")})/2 = ${T.fmt(B.S[2][1], 3)}$.`,
        enter: st => { const s = m(B.S, "S = QKᵀ/√dₖ", "b", { colLabels: tl }); put(st, T.row(m(B.Q, "Q", "q"), T.op("·"), m(T.transpose(B.K), "Kᵀ", "k", { noRows: true }), T.op("/ 2 ="), s)); s.cell(2, 1).classList.add("hl"); } },
      { title: "Softmax → attention weights", html: `Each row becomes a probability distribution: $A_{ij}=e^{S_{ij}}/\\sum_k e^{S_{ik}}$. Row "sat": ${B.A[2].map((x, j) => `${tl[j]} ${T.fmt(x, 3)}`).join(", ")} (sum = 1).`,
        enter: st => put(st, T.row(m(B.S, "S", "b", { colLabels: tl }), T.op("softmax →"), m(B.A, "A", "o", { mode: "prob", colLabels: tl, digits: 3 }))) },
      { title: "Weighted sum of values, then W_O", html: `Each output row is a mix of value rows: $Z_i=\\sum_j A_{ij}V_j$. Then $W_O$ maps the result back into the residual space: $O=ZW_O$.`,
        enter: st => put(st, T.row(m(B.A, "A", "o", { mode: "prob", digits: 3 }), T.op("·"), m(B.V, "V", "v"), T.op("="), m(B.Z, "Z", "v"), T.op("·W_O ="), m(B.O, "O"))) },
      { title: "Residual add #1", html: `$X^{(1)} = X^{(0)} + O$. Attention only <i>adds a delta</i> to the stream. Here "the", "cat" and "sat" each absorbed a bit of the others.`,
        enter: st => put(st, T.row(m(B.X0, "X⁽⁰⁾"), T.op("+"), m(B.O, "O"), T.op("="), m(B.X1, "X⁽¹⁾", "o"))) },
      { title: "LayerNorm #2 → FFN up-projection + GELU", html: `Normalize again, expand to $d_\\text{ff}=8$ and apply GELU. Negative pre-activations get squashed near 0 and positive ones pass through.`,
        enter: st => put(st, T.row(m(B.X1n, "LN(X⁽¹⁾)"), T.op("·W₁ →"), m(B.Hpre, "pre-act"), T.op("GELU →"), m(B.H, "H", "k"))) },
      { title: "FFN down-projection + residual add #2", html: `Project back to $d=4$ and add to the stream: $X^{(2)} = X^{(1)} + HW_2$. That's one complete Transformer block. A real model repeats this $L$ times (12 to 120+).`,
        enter: st => put(st, T.row(m(B.H, "H", "k"), T.op("·W₂ ="), m(B.F, "FFN out")), T.row(m(B.X1, "X⁽¹⁾"), T.op("+"), m(B.F, "FFN"), T.op("="), m(B.X2, "X⁽²⁾ (block output)", "o"))) },
    ];
  }
  stepper = new T.Stepper($("blockStepper"), blockSteps(), { autoplayMs: 3500 });
  $("blockReseed").onclick = () => { B = buildBlock(Math.floor(Math.random() * 1e6)); stepper.steps = blockSteps(); stepper.refresh(); };

  /* ======================================================================
     10. Autoregressive generation + KV cache
     ====================================================================== */
  const PROMPT = ["<bos>", "The", "cat"], CONT = ["sat", "on", "the", "warm", "mat", ".", "<eos>"];
  let gen = PROMPT.slice(), gi = 0, genTimer = null, mCtx, kCtx;
  function drawGen() {
    $("genSeq").innerHTML = gen.map((t, i) => `<span class="tok ${i === gen.length - 1 && gi > 0 ? "sel" : ""}">${T.esc(t)}<span class="id">pos ${i}</span></span>`).join("");
    const n = gen.length;
    $("genInfo").textContent = gi === 0 ? "prefill: the prompt's 3 tokens are processed in one parallel pass"
      : `step ${gi}: computed q,k,v for 1 new token · reused ${n - 1} cached K/V pairs · attention cost ∝ ${n}`;
    if (mCtx) {
      const c = mCtx, s = Math.min((c.W - 50) / 10, (c.H - 20) / 10); c.clearRect(0, 0, c.W, c.H);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const future = j > i;
        const w = future ? 0 : Math.exp(-(i - j) * .5) + (j === 1 ? .6 : 0);
        c.fillStyle = future ? "#1a0f19" : T.heat(w / 1.6, i === n - 1 ? "q" : "o");
        c.fillRect(40 + j * s, 10 + i * s, s - 2, s - 2);
      }
      c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.textAlign = "right";
      gen.forEach((t, i) => c.fillText(t.slice(0, 5), 37, 10 + i * s + s / 2 + 3));
      c.textAlign = "left";
    }
    if (kCtx) {
      const c = kCtx, layers = 4, s = Math.min((c.W - 60) / 10, (c.H - 30) / (layers * 2 + 1));
      c.clearRect(0, 0, c.W, c.H); c.font = "10px JetBrains Mono";
      for (let l = 0; l < layers; l++) {
        ["K", "V"].forEach((kv, z) => {
          const y = 10 + (l * 2 + z) * s;
          c.fillStyle = "#93a3c0"; c.fillText(`L${l + 1} ${kv}`, 4, y + s * .7);
          for (let j = 0; j < n; j++) { c.fillStyle = j === n - 1 && gi > 0 ? "#f5a524" : T.rgba(kv === "K" ? "k" : "v", .55); c.fillRect(50 + j * s, y, s - 2, s - 2); }
        });
      }
      c.fillStyle = "#93a3c0";
      c.fillText(`cache entries = 2 × layers × tokens = ${2 * layers * n}`, 4, c.H - 4);
    }
  }
  T.fitCanvas($("genMask"), .62, c => { mCtx = c; drawGen(); }, 240);
  T.fitCanvas($("genKV"), .62, c => { kCtx = c; drawGen(); }, 240);
  const genStep = () => { if (gi < CONT.length) { gen.push(CONT[gi++]); drawGen(); } else { clearInterval(genTimer); genTimer = null; $("genAuto").textContent = "▶ Auto"; } };
  $("genStep").onclick = genStep;
  $("genReset").onclick = () => { gen = PROMPT.slice(); gi = 0; drawGen(); };
  $("genAuto").onclick = () => {
    if (genTimer) { clearInterval(genTimer); genTimer = null; $("genAuto").textContent = "▶ Auto"; return; }
    if (gi >= CONT.length) { gen = PROMPT.slice(); gi = 0; }
    $("genAuto").textContent = "⏸ Pause"; genTimer = setInterval(genStep, 900);
  };
  drawGen();

  /* ======================================================================
     11. Sampler
     ====================================================================== */
  const SV = [["mat", 3.2], ["floor", 2.4], ["couch", 2.2], ["bed", 2.0], ["sofa", 1.8], ["roof", 1.2], ["table", 1.0], ["chair", .9], ["windowsill", .7], ["keyboard", .5], ["dog", -.5], ["quantum", -2]];
  const smp = { T: 1, k: 12, p: 1 };
  function dist() {
    const pr = T.softmax(SV.map(s => s[1]), smp.T);
    const idx = pr.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const keep = new Set(); let cum = 0;
    for (let r = 0; r < idx.length; r++) { if (r >= smp.k) break; keep.add(idx[r][1]); cum += idx[r][0]; if (cum >= smp.p) break; }
    const z = [...keep].reduce((s, i) => s + pr[i], 0);
    return { pr, fin: pr.map((p, i) => (keep.has(i) ? p / z : 0)), keep };
  }
  function drawSampler() {
    const { fin, keep } = dist();
    T.bars($("sBars"), SV.map(([w], i) => ({ label: w, value: fin[i], dim: !keep.has(i), hue: i === 0 ? "q" : "o", text: keep.has(i) ? T.fmt(fin[i], 3) : "cut" })), { max: 1 });
    const H = -fin.reduce((s, p) => s + (p > 0 ? p * Math.log2(p) : 0), 0);
    $("sEnt").textContent = H.toFixed(2) + " bits"; $("sKept").textContent = keep.size + " / " + SV.length;
  }
  T.slider("sT", v => { smp.T = v; drawSampler(); }, v => v.toFixed(2));
  T.slider("sK", v => { smp.k = v; drawSampler(); });
  T.slider("sP", v => { smp.p = v; drawSampler(); }, v => v.toFixed(2));
  $("sDraw").onclick = () => {
    const { fin } = dist(); const out = [];
    for (let s = 0; s < 20; s++) { let u = Math.random(), i = 0; while (i < fin.length - 1 && (u -= fin[i]) > 0) i++; out.push(SV[i][0]); }
    $("sSamples").innerHTML = out.map(w => `<span class="tok ${w === "mat" ? "sel" : ""}">${w}</span>`).join("");
  };

  /* ======================================================================
     12. Cross-entropy
     ====================================================================== */
  let ceCtx, ceP = .25;
  function drawCE() {
    const c = ceCtx; if (!c) return;
    c.clearRect(0, 0, c.W, c.H);
    const X = p => 30 + p * (c.W - 40), Y = l => c.H - 20 - (Math.min(l, 7) / 7) * (c.H - 30);
    c.strokeStyle = "#22304d"; c.beginPath(); c.moveTo(30, Y(0)); c.lineTo(c.W, Y(0)); c.moveTo(30, 0); c.lineTo(30, c.H - 20); c.stroke();
    c.strokeStyle = "#fb7185"; c.lineWidth = 2; c.beginPath();
    for (let p = .001; p <= 1; p += .002) { const x = X(p), y = Y(-Math.log(p)); p < .002 ? c.moveTo(x, y) : c.lineTo(x, y); } c.stroke(); c.lineWidth = 1;
    c.fillStyle = "#f5a524"; c.beginPath(); c.arc(X(ceP), Y(-Math.log(ceP)), 6, 0, 7); c.fill();
    c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("p(correct) →", c.W - 90, c.H - 6); c.fillText("−log p", 34, 12);
    $("ceText").innerHTML = `loss = −ln(${ceP.toFixed(3)}) = <b class="r">${(-Math.log(ceP)).toFixed(3)}</b> nats. That's like being uncertain among <b>${(1 / ceP).toFixed(1)}</b> equally likely tokens (perplexity). A confident wrong answer (p→0) is punished without bound.`;
  }
  T.fitCanvas($("ceCanvas"), .28, c => { ceCtx = c; drawCE(); }, 210);
  T.slider("ceP", v => { ceP = v; drawCE(); }, v => v.toFixed(3));

  /* ======================================================================
     13. Parameter calculator
     ====================================================================== */
  const PRE = {
    gpt2: [50257, 768, 12, 12, 12, 3072, false, true, 1024],
    llama2: [32000, 4096, 32, 32, 32, 11008, true, false, 4096],
    llama3: [128256, 4096, 32, 32, 8, 14336, true, false, 8192],
    llama70: [128256, 8192, 80, 64, 8, 28672, true, false, 8192],
    gpt3: [50257, 12288, 96, 96, 96, 49152, false, true, 2048],
  };
  const ids = ["cV", "cD", "cL", "cH", "cKV", "cF", "cGLU", "cTie", "cN"];
  function calc() {
    const g = id => +$(id).value;
    const V = g("cV"), d = g("cD"), L = g("cL"), h = Math.max(1, g("cH")), kv = Math.max(1, g("cKV")), ff = g("cF"), n = g("cN"), b = g("cB");
    const glu = $("cGLU").checked, tie = $("cTie").checked, dk = d / h;
    const emb = V * d * (tie ? 1 : 2);
    const attn = L * (2 * d * d + 2 * d * kv * dk);
    const ffn = L * (glu ? 3 : 2) * d * ff;
    const norm = L * 2 * d + d;
    const N = emb + attn + ffn + norm, nonEmb = attn + ffn + norm;
    const flops = 2 * nonEmb + 2 * L * n * d;
    const kvBytes = 2 * L * kv * dk * n * b * 2;
    $("calcStats").innerHTML = [
      ["total params", T.fmtBig(N)], ["non-embedding", T.fmtBig(nonEmb)], ["fwd FLOPs / token", T.fmtBig(flops)],
      ["weights (bf16)", T.fmtBytes(N * 2)], ["weights (int4)", T.fmtBytes(N * .5)], ["KV cache (bf16)", T.fmtBytes(kvBytes)],
      ["train mem (Adam, mixed)", T.fmtBytes(N * 16)], ["head dim dₖ", dk.toFixed(0)],
    ].map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
    T.bars($("calcBars"), [
      { label: "embeddings", value: emb, text: (100 * emb / N).toFixed(1) + "%", hue: "b" },
      { label: "attention", value: attn, text: (100 * attn / N).toFixed(1) + "%", hue: "q" },
      { label: "FFN", value: ffn, text: (100 * ffn / N).toFixed(1) + "%", hue: "k" },
      { label: "norms", value: norm, text: (100 * norm / N).toFixed(2) + "%", hue: "o" },
    ], { max: N });
  }
  T.$$("#calcPresets [data-p]").forEach(btn => (btn.onclick = () => {
    T.$$("#calcPresets .btn").forEach(x => x.classList.toggle("active", x === btn));
    PRE[btn.dataset.p].forEach((v, i) => { const el = $(ids[i]); if (el.type === "checkbox") el.checked = v; else el.value = v; });
    calc();
  }));
  T.$$("#s-calc input").forEach(el => el.addEventListener("input", calc));
  calc();
})();

/* ---------- real tokenizer via js-tiktoken (lazy, from a CDN) ---------- */
document.addEventListener("DOMContentLoaded", () => {
  const $ = id => document.getElementById(id); if (!$("tkLoad")) return;
  const cache = {}; let enc = "cl100k_base", lib = null;
  const COLS = ["rgba(245,165,36,.28)", "rgba(34,211,238,.25)", "rgba(167,139,250,.3)", "rgba(52,211,153,.25)", "rgba(251,113,133,.25)", "rgba(96,165,250,.28)"];
  async function get(name) {
    if (cache[name]) return cache[name];
    $("tkStats").textContent = `Loading ${name}…`;
    lib = lib || await import("https://esm.sh/js-tiktoken@1/lite");
    const ranks = (await import(`https://esm.sh/js-tiktoken@1/ranks/${name}`)).default;
    return (cache[name] = new lib.Tiktoken(ranks));
  }
  async function render() {
    try {
      const tk = await get(enc), text = $("tkText").value, ids = tk.encode(text);
      // decode token by token; multi-byte characters split across tokens show as �
      $("tkOut").innerHTML = ids.map((id, i) => { const piece = tk.decode([id]); return `<span class="tok" title="id ${id}" style="background:${COLS[i % COLS.length]}">${T.esc(piece).replace(/ /g, "·").replace(/\n/g, "⏎")}<sub style="opacity:.55;font-size:.65em;margin-left:2px">${id}</sub></span>`; }).join("");
      $("tkStats").innerHTML = `<b>${ids.length}</b> tokens for ${[...text].length} characters (${(([...text].length) / Math.max(1, ids.length)).toFixed(2)} chars/token) with <b>${enc}</b>. "·" marks a space; it usually sticks to the <i>start</i> of the following word.`;
    } catch (e) { $("tkStats").textContent = "Could not load the tokenizer (offline or CDN blocked): " + e.message; }
  }
  T.tabs($("tkEnc"), v => { enc = v; if (Object.keys(cache).length) render(); });
  $("tkLoad").onclick = render;
  let t; $("tkText").addEventListener("input", () => { clearTimeout(t); if (Object.keys(cache).length) t = setTimeout(render, 200); });
});
