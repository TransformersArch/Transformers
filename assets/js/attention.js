/* attention.html — interactive widgets */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);

  /* ======================================================================
     1. Colour-mixing attention
     ====================================================================== */
  const CM = [
    { a: 0, c: [251, 113, 133], n: "red" }, { a: 72, c: [245, 165, 36], n: "amber" }, { a: 144, c: [52, 211, 153], n: "green" },
    { a: 216, c: [34, 211, 238], n: "cyan" }, { a: 288, c: [167, 139, 250], n: "violet" },
  ];
  let cmCtx, cmA = 40, cmL = 1.5;
  function drawCM() {
    const rad = d => (d * Math.PI) / 180;
    const q = [Math.cos(rad(cmA)) * cmL, Math.sin(rad(cmA)) * cmL];
    const s = CM.map(k => 2 * T.dot(q, [Math.cos(rad(k.a)), Math.sin(rad(k.a))]));
    const w = T.softmax(s);
    const mix = [0, 1, 2].map(ch => Math.round(CM.reduce((acc, k, j) => acc + w[j] * k.c[ch], 0)));
    T.bars($("cmBars"), CM.map((k, j) => ({ label: `${k.n} · s=${T.fmt(s[j], 1)}`, value: w[j], color: `rgb(${k.c})`, text: T.fmt(w[j], 3) })), { max: 1 });
    $("cmSwatch").style.background = `rgb(${mix})`;
    $("cmSwatch").style.boxShadow = `0 0 40px rgba(${mix},.55)`;
    $("cmRGB").textContent = `rgb(${mix.join(", ")})`;
    const c = cmCtx; if (!c) return;
    c.clearRect(0, 0, c.W, c.H);
    const cx = c.W / 2, cy = c.H / 2, R = Math.min(cx, cy) - 30;
    c.strokeStyle = "#22304d"; c.beginPath(); c.arc(cx, cy, R, 0, 7); c.stroke();
    CM.forEach((k, j) => {
      const x = cx + Math.cos(rad(k.a)) * R, y = cy - Math.sin(rad(k.a)) * R;
      c.strokeStyle = c.fillStyle = `rgba(${k.c},${.25 + .75 * w[j]})`; c.lineWidth = 1 + 9 * w[j];
      T.arrow(c, cx, cy, x, y, 10);
      c.beginPath(); c.arc(x, y, 10 + 10 * w[j], 0, 7); c.fillStyle = `rgb(${k.c})`; c.fill();
      c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.textAlign = "center";
      c.fillText("k" + (j + 1), x + Math.cos(rad(k.a)) * 30, y - Math.sin(rad(k.a)) * 30 + 4);
    });
    c.lineWidth = 3; c.strokeStyle = c.fillStyle = "#fff";
    T.arrow(c, cx, cy, cx + q[0] * R / 4 * 1.6, cy - q[1] * R / 4 * 1.6, 12);
    c.lineWidth = 1; c.fillStyle = "#f5a524"; c.font = "600 12px Inter"; c.fillText("query", cx + q[0] * R / 4 * 1.6 + 14, cy - q[1] * R / 4 * 1.6 - 8);
    c.beginPath(); c.arc(cx, cy, 16, 0, 7); c.fillStyle = `rgb(${mix})`; c.fill();
  }
  T.fitCanvas($("cmCanvas"), .8, c => { cmCtx = c; drawCM(); }, 320);
  T.slider("cmA", v => { cmA = v; drawCM(); }, v => v + "°");
  T.slider("cmL", v => { cmL = v; drawCM(); });

  /* ======================================================================
     2. Sentence explorer
     ====================================================================== */
  const EX = {
    tired: { w: "The animal didn't cross the street because it was too tired .".split(" "), q: 7,
      sem: { 7: { 1: .72, 5: .07 }, 10: { 7: .38, 1: .35 }, 2: { 1: .5, 3: .3 }, 3: { 5: .45, 1: .3 } },
      note: `<b>Coreference.</b> "it" must refer to something that can be <i>tired</i>. Animals get tired and streets don't, so the head sends most of "it"'s attention to <b>animal</b>. Its value vector is copied into "it", and later layers then know what "it" means.` },
    wide: { w: "The animal didn't cross the street because it was too wide .".split(" "), q: 7,
      sem: { 7: { 5: .7, 1: .08 }, 10: { 7: .35, 5: .4 }, 2: { 1: .5, 3: .3 }, 3: { 5: .45, 1: .3 } },
      note: `<b>Same structure, different answer.</b> Change one word, "tired" → "wide", and "it" now attends to <b>street</b>. Only the context differs, and attention can use the whole sentence, including words <i>after</i> "it" (this is a bidirectional, encoder-style head).` },
    bank1: { w: "We sat on the bank of the river watching the water".split(" "), q: 4,
      sem: { 4: { 7: .5, 10: .18, 1: .1 }, 10: { 7: .4, 4: .2 }, 1: { 0: .4, 4: .3 } },
      note: `<b>Word-sense disambiguation.</b> The embedding of "bank" is the same in both sentences. Attention to <b>river</b> and <b>water</b> pulls its contextual vector towards the "riverside" meaning.` },
    bank2: { w: "I deposited the cash at the bank before noon".split(" "), q: 6,
      sem: { 6: { 1: .45, 3: .33 }, 1: { 0: .3, 3: .45 }, 3: { 1: .5 } },
      note: `<b>Same word, other sense.</b> Here "bank" attends to <b>deposited</b> and <b>cash</b>, so its output vector moves towards the "financial institution" region of the embedding space.` },
    agree: { w: "The keys to the old cabinet are on the table".split(" "), q: 6,
      sem: { 6: { 1: .72, 5: .1 }, 5: { 4: .5, 3: .2 }, 9: { 8: .4, 7: .3 } },
      note: `<b>Long-range syntax.</b> To agree in number, "are" needs its subject, plural <b>keys</b>, and not the nearer singular "cabinet". Attention jumps straight over the distractor. An RNN would have to carry "plural" through every intermediate step.` },
    code: { w: "def add ( a , b ) : return a + b".split(" "), q: 11,
      sem: { 11: { 5: .72, 9: .05 }, 9: { 3: .72 }, 8: { 0: .3, 1: .4 }, 10: { 9: .4, 11: .3 } },
      note: `<b>Variable binding.</b> In code, "b" in <code>return a + b</code> attends to the parameter <b>b</b> in the signature. Models use this kind of copy/lookup head to track variables across long functions.` },
  };
  const HEADS = {
    semantic: "semantic (content) head",
    prev: "previous-token head",
    local: "local / positional head",
    sink: "attention-sink head",
  };
  function headMatrix(ex, head) {
    const n = ex.w.length;
    return ex.w.map((_, i) => {
      let r;
      if (head === "prev") r = ex.w.map((_, j) => (j === i - 1 ? 3 : j === i ? (i === 0 ? 3 : .4) : 0));
      else if (head === "local") r = ex.w.map((_, j) => 2.2 - Math.abs(i - j) * .9);
      else if (head === "sink") r = ex.w.map((_, j) => (j === 0 ? 3.2 : j === i ? 1 : 0));
      else {
        let w = ex.w.map((_, j) => Math.exp(-Math.abs(j - i)) * .25 + .02);
        const d = ex.sem[i];
        if (d) { w = w.map(x => x * .2); for (const j in d) w[j] += d[j]; }
        const s = w.reduce((a, b) => a + b, 0);
        return w.map(x => x / s);
      }
      return T.softmax(r.map(x => x * 1.4));
    });
  }
  let exKey = "tired", exHead = "semantic", exQ = 7, heatCtx;
  const sentSvg = $("sentSvg");
  function drawSent() {
    const ex = EX[exKey], A = headMatrix(ex, exHead), n = ex.w.length;
    sentSvg.innerHTML = "";
    const W = 900, y0 = 175, gap = 8, fs = 15;
    const widths = ex.w.map(w => w.length * fs * .62 + 20), tot = widths.reduce((a, b) => a + b, 0) + gap * (n - 1);
    const sc = Math.min(1, (W - 20) / tot); let x = (W - tot * sc) / 2;
    const cs = widths.map(w => { const c = x + (w * sc) / 2; x += (w + gap) * sc; return c; });
    ex.w.forEach((_, j) => {
      if (j === exQ) return;
      const a = cs[exQ], b = cs[j], h = Math.min(150, Math.abs(b - a) * .5 + 20), wgt = A[exQ][j];
      const p = T.svg("path", { d: `M${a},${y0 - 14} Q${(a + b) / 2},${y0 - 14 - 2 * h} ${b},${y0 - 14}`, fill: "none", stroke: T.rgba("k", .12 + wgt * 1.4), "stroke-width": .6 + wgt * 16, "stroke-linecap": "round" }, sentSvg);
      p.animate([{ strokeDashoffset: 600, strokeDasharray: "600 600" }, { strokeDashoffset: 0, strokeDasharray: "600 600" }], { duration: 650, easing: "ease-out" });
    });
    ex.w.forEach((w, j) => {
      const ww = widths[j] * sc, g = T.svg("g", { style: "cursor:pointer" }, sentSvg);
      const isQ = j === exQ, wt = A[exQ][j];
      T.svg("rect", { x: cs[j] - ww / 2, y: y0 - 12, width: ww, height: 30, rx: 7, fill: isQ ? "#f5a524" : T.rgba("k", .06 + wt * 1.1), stroke: isQ ? "#f5a524" : "#2d3e63" }, g);
      T.svg("text", { x: cs[j], y: y0 + 8, "text-anchor": "middle", fill: isQ ? "#1a1205" : "#e6ecf7", "font-size": fs * sc + 1, "font-family": "JetBrains Mono, monospace", "font-weight": 600 }, g).textContent = w;
      if (!isQ) T.svg("text", { x: cs[j], y: y0 + 38, "text-anchor": "middle", fill: "#93a3c0", "font-size": 11, "font-family": "JetBrains Mono" }, g).textContent = wt.toFixed(2);
      g.addEventListener("click", () => { exQ = j; drawSent(); });
    });
    // heatmap
    const c = heatCtx;
    if (c) {
      c.clearRect(0, 0, c.W, c.H);
      const lab = 78, s = Math.min((c.W - lab - 4) / n, (c.H - lab - 4) / n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        c.fillStyle = T.heat(Math.sqrt(A[i][j]), i === exQ ? "q" : "o");
        c.fillRect(lab + j * s, 4 + i * s, s - 1.5, s - 1.5);
      }
      c.strokeStyle = "#f5a524"; c.lineWidth = 2; c.strokeRect(lab - 1, 4 + exQ * s - 1, n * s + 1, s + 1); c.lineWidth = 1;
      c.font = "10px JetBrains Mono"; c.fillStyle = "#93a3c0"; c.textAlign = "right";
      ex.w.forEach((w, i) => c.fillText(w.slice(0, 9), lab - 4, 4 + i * s + s / 2 + 3));
      c.save(); c.textAlign = "left";
      ex.w.forEach((w, j) => { c.save(); c.translate(lab + j * s + s / 2 + 3, 8 + n * s); c.rotate(Math.PI / 3); c.fillText(w.slice(0, 9), 0, 0); c.restore(); });
      c.restore();
    }
    const top = A[exQ].map((v, j) => [v, j]).filter(x => x[1] !== exQ).sort((a, b) => b[0] - a[0]).slice(0, 3);
    const headNote = {
      semantic: ex.note,
      prev: `<b>Previous-token head.</b> Every token attends to the one just before it. It's simple but vital: it lets the next layer know "what came before me", which is the first half of an <a href="#head-zoo">induction circuit</a>.`,
      local: `<b>Local / positional head.</b> Attention decays with distance regardless of content, building n-gram-like local context. Such heads typically appear in early layers.`,
      sink: `<b>Attention sink.</b> Softmax weights must sum to 1, so when a head has "nothing to do" it parks its attention on the first token. The value there is usually near zero, so this acts as a no-op. That's why streaming LLMs must keep the first token in the KV cache.`,
    }[exHead];
    $("exNote").innerHTML = `<h4>Query: "${T.esc(ex.w[exQ])}" · ${HEADS[exHead]}</h4><p>${headNote}</p><p class="small muted">Top keys: ${top.map(([v, j]) => `<b>${T.esc(ex.w[j])}</b> ${v.toFixed(2)}`).join(" · ")}</p>`;
  }
  $("headPick").innerHTML = Object.entries(HEADS).map(([k, v]) => `<button class="btn" data-v="${k}">${v}</button>`).join("");
  T.fitCanvas($("exHeat"), .9, c => { heatCtx = c; drawSent(); }, 330);
  T.tabs($("headPick"), v => { exHead = v; drawSent(); });
  T.tabs($("exPick"), v => { exKey = v; exQ = EX[v].q; drawSent(); });

  /* ======================================================================
     3. Step-by-step calculator
     ====================================================================== */
  const PRESETS = {
    a: { t: ["I", "love", "tiny", "cats"], X: [[1, 0, 1, 0], [0, 2, 0, 1], [1, 1, 0, 0], [0, 1, 1, 2]],
      note: "Hand-picked small integers so you can check every product in your head." },
    b: { t: ["cat", "sat", "cat", "mat"], X: [[1, .5, 0, 1], [0, 1, 1, 0], [1, .5, 0, 1], [.5, 0, 1, 1]],
      note: "Tokens 0 and 2 are the <b>same word</b> with no position added, so they get identical Q, K and V, and therefore identical attention rows. This is why positional information is needed." },
    c: { t: ["a", "LOUD", "b", "c"], X: [[.3, .2, .1, .2], [3, 2.5, 2, 3], [.2, .1, .3, .1], [.1, .3, .2, .2]],
      note: "Token 1 has a large norm. Its key produces big dot products, so <b>everyone attends to it</b>. That's one reason LayerNorm before attention matters." },
  };
  const tokens = () => cur.t;
  let cur = { t: PRESETS.a.t.slice(), X: PRESETS.a.X.map(r => r.slice()) };
  const WQ = [[1, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, 0]];
  const WK = [[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 1, 0]];
  const WV = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]];
  const DK = 3;
  let C = {};
  function compute() {
    const X = cur.X, causal = $("causal").checked;
    const Q = T.matmul(X, WQ), K = T.matmul(X, WK), V = T.matmul(X, WV);
    const S = T.matmul(Q, T.transpose(K)), Ss = T.scale(S, 1 / Math.sqrt(DK));
    const Sm = Ss.map((r, i) => r.map((x, j) => (causal && j > i ? -Infinity : x)));
    const A = T.softmaxRows(Sm), Z = T.matmul(A, V);
    C = { X, Q, K, V, S, Ss, Sm, A, Z, causal };
  }
  function renderXGrid() {
    const g = $("xGrid");
    g.style.gridTemplateColumns = "auto repeat(4, auto)";
    g.innerHTML = cur.X.map((r, i) => `<span class="mono small muted" style="align-self:center;text-align:right;padding-right:.3rem">${T.esc(cur.t[i])}</span>` +
      r.map((v, j) => `<input type="number" step="0.5" data-i="${i}" data-j="${j}" value="${v}">`).join("")).join("");
    g.querySelectorAll("input").forEach(inp => inp.addEventListener("input", () => {
      const v = parseFloat(inp.value); if (!Number.isFinite(v)) return;
      cur.X[+inp.dataset.i][+inp.dataset.j] = v; compute(); stepper.refresh();
    }));
  }
  const box = $("calcBox");
  const term = (a, b, hueA, hueB) => `<span class="term" style="background:${T.rgba(hueA, .22)}">${T.fmt(a)}</span>×<span class="term" style="background:${T.rgba(hueB, .22)}">${T.fmt(b)}</span>`;
  function prodExplain(name, i, j, rowName, row, colName, col, hA, hB, res, suffix = "") {
    box.innerHTML = `${name}[${T.esc(tokens()[i] || i)}, ${j}] = ${rowName} · ${colName} = ` + row.map((a, k) => term(a, col[k], hA, hB)).join(" + ") + ` = <b class="o">${T.fmt(res, 3)}</b>${suffix}`;
  }
  /** make a matrix whose cells explain themselves */
  function mm(M, title, hue, opts, onCell) {
    const el = T.matrix(M, Object.assign({ title, hue, rowLabels: opts && opts.noRows ? null : tokens().map(T.esc) }, opts));
    if (onCell) el.addEventListener("click", e => {
      const td = e.target.closest("td"); if (!td) return;
      T.$$("#stepper td.hl").forEach(x => x.classList.remove("hl"));
      td.classList.add("hl"); onCell(+td.dataset.i, +td.dataset.j, el);
    });
    return el;
  }
  const hlOperands = (left, li, right, rj, rowMode) => {
    left.clearHL(); right.clearHL(); left.hlRow(li); rowMode ? right.hlRow(rj, "hl-col") : right.hlCol(rj);
  };
  function projStep(name, W, hue) {
    return st => {
      const x = mm(C.X, "X", "b"), w = mm(W, "W_" + name, hue, { noRows: true });
      const R = C[name];
      const r = mm(R, name, hue, {}, (i, j) => { hlOperands(x, i, w, j); prodExplain(name, i, j, `X[${i},:]`, C.X[i], `W_${name}[:,${j}]`, W.map(rw => rw[j]), "b", hue, R[i][j]); });
      st.innerHTML = ""; st.append(T.row(x, T.op("·"), w, T.op("="), r));
      r.cell(0, 0).click();
    };
  }
  function steps() {
    return [
      { title: "Inputs & weights", html: `Each row of $X$ is one token's vector (embedding + position). The three projection matrices are learned during training. Here they're fixed small integers so the arithmetic stays readable.`,
        enter: st => { st.innerHTML = ""; st.append(T.row(mm(C.X, "X", "b"), mm(WQ, "W_Q", "q", { noRows: true }), mm(WK, "W_K", "k", { noRows: true }), mm(WV, "W_V", "v", { noRows: true }))); box.textContent = "Click a cell in any result matrix to see its calculation."; } },
      { title: "Queries Q = X·W_Q", html: `Each query is the token's vector pushed through $W_Q$. Entry $(i,j)$ is the dot product of <span class="q">row i of X</span> with <span class="k">column j of W_Q</span>.`, enter: projStep("Q", WQ, "q") },
      { title: "Keys K = X·W_K", html: `Same input, different matrix, so the same token gets a different vector: its "label" rather than its "question".`, enter: projStep("K", WK, "k") },
      { title: "Values V = X·W_V", html: `The content each token will hand over when attended to.`, enter: projStep("V", WV, "v") },
      { title: "Raw scores S = Q·Kᵀ", html: `$S_{ij}=q_i\\cdot k_j$: how well token $i$'s question matches token $j$'s label. <b>Row = who is asking, column = who is being asked.</b>`,
        enter: st => {
          const q = mm(C.Q, "Q", "q"), k = mm(C.K, "K", "k");
          const s = mm(C.S, "S = QKᵀ", "b", { colLabels: tokens().map(T.esc) }, (i, j) => { hlOperands(q, i, k, j, true); prodExplain("S", i, j, `q_${i}`, C.Q[i], `k_${j}`, C.K[j], "q", "k", C.S[i][j]); });
          st.innerHTML = ""; st.append(T.row(q, T.op("·"), k, T.op("ᵀ ="), s)); s.cell(1, 3).click();
        } },
      { title: "Scale by 1/√dₖ", html: `Divide every score by $\\sqrt{${DK}}\\approx${T.fmt(Math.sqrt(DK), 3)}$ to keep the variance around 1, whatever $d_k$ is.`,
        enter: st => {
          const s = mm(C.S, "S", "b", { colLabels: tokens().map(T.esc) });
          const ss = mm(C.Ss, "S / √3", "b", { colLabels: tokens().map(T.esc) }, (i, j) => { box.innerHTML = `${T.fmt(C.S[i][j], 3)} / √3 = ${T.fmt(C.S[i][j], 3)} / ${T.fmt(Math.sqrt(DK), 4)} = <b class="o">${T.fmt(C.Ss[i][j], 3)}</b>`; });
          st.innerHTML = ""; st.append(T.row(s, T.op("÷ √3 ="), ss)); ss.cell(0, 0).click();
        } },
      { title: C.causal ? "Apply the causal mask" : "Mask (none here; try the checkbox)", html: C.causal ? `Future positions ($j>i$) get $-\\infty$. After softmax their weight becomes exactly 0.` : `With no mask, every token can see every other token (bidirectional, like BERT). Tick <b>causal mask</b> above to see GPT-style attention.`,
        enter: st => { st.innerHTML = ""; st.append(T.row(mm(C.Sm, "S + M", "b", { colLabels: tokens().map(T.esc), masked: (i, j) => C.causal && j > i }))); box.textContent = C.causal ? "−∞ entries contribute e^(−∞) = 0 to the softmax." : "No mask applied."; } },
      { title: "Softmax each row → attention weights A", html: `$A_{ij}=\\dfrac{e^{S_{ij}-\\max_k S_{ik}}}{\\sum_k e^{S_{ik}-\\max_k S_{ik}}}$. Each row is now a probability distribution. Click a cell for the full computation.`,
        enter: st => {
          const sm = mm(C.Sm, "scaled scores", "b", { colLabels: tokens().map(T.esc), masked: (i, j) => C.causal && j > i });
          const a = mm(C.A, "A", "o", { mode: "prob", digits: 3, colLabels: tokens().map(T.esc) }, (i, j) => {
            const row = C.Sm[i], m = Math.max(...row.filter(Number.isFinite)), ex = row.map(x => (Number.isFinite(x) ? Math.exp(x - m) : 0)), Z = ex.reduce((p, q) => p + q, 0);
            sm.clearHL(); sm.hlRow(i);
            box.innerHTML = `row "${T.esc(tokens()[i])}": max = ${T.fmt(m, 3)} → exps: ` + ex.map((e, k) => `<span class="term" style="background:${k === j ? T.rgba("q", .35) : "transparent"}">e^(${T.fmt(row[k], 2)}−${T.fmt(m, 2)})=${T.fmt(e, 3)}</span>`).join(" ") +
              `<br>sum = ${T.fmt(Z, 4)} → A[${i},${j}] = ${T.fmt(ex[j], 4)} / ${T.fmt(Z, 4)} = <b class="o">${T.fmt(C.A[i][j], 4)}</b>`;
          });
          st.innerHTML = ""; st.append(T.row(sm, T.op("softmax →"), a)); a.cell(Math.min(2, tokens().length - 1), 1).click();
        } },
      { title: "Output Z = A·V", html: `Each output row is a weighted average of the value rows: $z_i=\\sum_j A_{ij}v_j$. A token "becomes" a blend of the tokens it attends to.`,
        enter: st => {
          const a = mm(C.A, "A", "o", { mode: "prob", digits: 3 }), v = mm(C.V, "V", "v");
          const z = mm(C.Z, "Z", "o", {}, (i, j) => { hlOperands(a, i, v, j); prodExplain("Z", i, j, `A[${i},:]`, C.A[i], `V[:,${j}]`, C.V.map(r => r[j]), "o", "v", C.Z[i][j], "  (weights × values)"); });
          st.innerHTML = ""; st.append(T.row(a, T.op("·"), v, T.op("="), z)); z.cell(0, 0).click();
        } },
      { title: "Read the result", html: `Look at row ${T.esc(tokens()[0])} of $A$: its largest weight is on <b>${T.esc(tokens()[C.A[0].indexOf(Math.max(...C.A[0]))])}</b>. In a real Transformer, $Z$ from all heads is concatenated, multiplied by $W_O$ and <b>added</b> to the residual stream. Try editing X or switching examples and watch how the weights move.`,
        enter: st => {
          st.innerHTML = "";
          const cv = document.createElement("canvas"); cv.height = 220; st.append(cv);
          T.fitCanvas(cv, .32, c => {
            const n = tokens().length, xs = i => 60 + i * ((c.W - 120) / (n - 1));
            for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
              const w = C.A[i][j]; if (w < .01) continue;
              c.strokeStyle = T.rgba("o", .15 + w * .85); c.lineWidth = 1 + w * 14;
              c.beginPath(); c.moveTo(xs(j), 40); c.bezierCurveTo(xs(j), 110, xs(i), 110, xs(i), c.H - 40); c.stroke();
            }
            c.lineWidth = 1; c.font = "600 13px JetBrains Mono"; c.textAlign = "center";
            tokens().forEach((t, i) => { c.fillStyle = "#22d3ee"; c.fillText(t + " (V)", xs(i), 28); c.fillStyle = "#34d399"; c.fillText(t + " (Z)", xs(i), c.H - 20); });
          }, 230);
          box.textContent = "Lines: how much of each value (top) flows into each output (bottom).";
        } },
    ];
  }
  compute(); renderXGrid();
  const stepper = new T.Stepper($("stepper"), steps(), { autoplayMs: 3800 });
  const origGo = stepper.go.bind(stepper);
  stepper.go = i => { stepper.steps = steps(); origGo(i); };
  T.tabs($("xPreset"), v => {
    if (v === "r") { const r = T.rng(Math.floor(Math.random() * 1e6)); cur = { t: ["w₀", "w₁", "w₂", "w₃"], X: r.matrix(4, 4, 1) }; $("xNote").innerHTML = "Random Gaussian inputs. Try a few and notice how softmax often concentrates on one or two tokens."; }
    else { cur = { t: PRESETS[v].t.slice(), X: PRESETS[v].X.map(r => r.slice()) }; $("xNote").innerHTML = PRESETS[v].note; }
    renderXGrid(); compute(); if (stepper) stepper.refresh();
  });
  $("causal").onchange = () => { compute(); stepper.refresh(); };

  /* ======================================================================
     4. √dk saturation experiment
     ====================================================================== */
  let dkCtx, dkE = 7, dkSeed = 1;
  function drawDK() {
    const dk = 2 ** dkE, scale = $("dkScale").checked, r = T.rng(dkSeed), N = 4000;
    const dots = new Float32Array(N);
    for (let s = 0; s < N; s++) { let acc = 0; for (let i = 0; i < dk; i++) acc += r.normal() * r.normal(); dots[s] = scale ? acc / Math.sqrt(dk) : acc; }
    const c = dkCtx;
    if (c) {
      c.clearRect(0, 0, c.W, c.H);
      const lim = 40, bins = 80, hist = new Array(bins).fill(0);
      dots.forEach(d => { const b = Math.floor(((d + lim) / (2 * lim)) * bins); if (b >= 0 && b < bins) hist[b]++; });
      const mx = Math.max(...hist), bw = c.W / bins;
      hist.forEach((h, b) => { c.fillStyle = scale ? T.rgba("o", .8) : T.rgba("r", .8); const hh = (h / mx) * (c.H - 30); c.fillRect(b * bw, c.H - 20 - hh, bw - 1, hh); });
      c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.textAlign = "center";
      [-40, -20, 0, 20, 40].forEach(v => c.fillText(v, ((v + lim) / (2 * lim)) * c.W, c.H - 6));
      const sd = Math.sqrt(dots.reduce((a, b) => a + b * b, 0) / N);
      c.textAlign = "left"; c.fillStyle = "#e6ecf7"; c.fillText(`dₖ = ${dk}   empirical std = ${sd.toFixed(2)}   (√dₖ = ${Math.sqrt(dk).toFixed(2)})`, 6, 14);
    }
    const s8 = Array.from(dots.slice(0, 8)), p = T.softmax(s8);
    T.bars($("dkBars"), p.map((v, i) => ({ label: "s=" + T.fmt(s8[i], 1), value: v, hue: scale ? "o" : "r", text: T.fmt(v, 3) })), { max: 1 });
    let g = 0; for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) g += Math.abs(p[i] * ((i === j) - p[j]));
    $("dkMax").textContent = Math.max(...p).toFixed(3);
    $("dkGrad").textContent = (g / 64).toExponential(1);
  }
  T.fitCanvas($("dkHist"), .45, c => { dkCtx = c; drawDK(); }, 230);
  T.slider("dkS", v => { dkE = v; drawDK(); }, v => 2 ** v);
  $("dkScale").onchange = drawDK;
  $("dkResample").onclick = () => { dkSeed++; drawDK(); };

  /* ======================================================================
     5. Softmax sliders
     ====================================================================== */
  const smS = [2, 1, .5, -1, 0.1], smN = ["cat", "dog", "mat", "the", "sat"]; let smT = 1;
  $("smSliders").innerHTML = smN.map((n, i) => `<span>${n}</span><input type="range" min="-5" max="5" step="0.1" value="${smS[i]}" data-i="${i}"><output>${smS[i]}</output>`).join("") +
    `<span>temperature</span><input type="range" min="0.1" max="3" step="0.05" value="1" id="smT"><output>1</output>`;
  function drawSM() {
    const p = T.softmax(smS, smT), e = smS.map(s => Math.exp(s / smT)), Z = e.reduce((a, b) => a + b, 0);
    T.bars($("smBars"), smN.map((n, i) => ({ label: n, value: p[i], text: T.fmt(p[i], 3), hue: "o" })), { max: 1 });
    T.tex($("smMath"), `\\textstyle \\sum_j e^{s_j/T}=${e.map(x => T.fmt(x, 2)).join("+")}=${T.fmt(Z, 2)}\\quad\\Rightarrow\\quad p_{\\text{cat}}=\\frac{${T.fmt(e[0], 2)}}{${T.fmt(Z, 2)}}=${T.fmt(p[0], 3)}`);
  }
  T.$$("#smSliders input").forEach(inp => inp.addEventListener("input", () => {
    inp.nextElementSibling.textContent = (+inp.value).toFixed(2);
    if (inp.id === "smT") smT = +inp.value; else smS[+inp.dataset.i] = +inp.value;
    drawSM();
  }));
  drawSM();

  /* ======================================================================
     6. Mask builder
     ====================================================================== */
  const mkTok = ["The", "cat", "sat", "down", "<pad>", "<pad>", "<pad>"];
  const mkS = T.rng(9).matrix(7, 7, 1);
  function drawMask() {
    const pad = +$("mkPad").value, win = +$("mkWin").value, causal = $("mkCausal").checked;
    const n = 4 + pad, toks = mkTok.slice(0, n).map(T.esc);
    const blocked = (i, j) => (causal && j > i) || j >= 4 || (win > 0 && (causal ? i - j >= win : Math.abs(i - j) >= win));
    const M = toks.map((_, i) => toks.map((_, j) => (blocked(i, j) ? -Infinity : 0)));
    const S = mkS.slice(0, n).map((r, i) => r.slice(0, n).map((x, j) => (blocked(i, j) ? -Infinity : x)));
    const A = S.map(r => (r.some(Number.isFinite) ? T.softmax(r) : r.map(() => 0)));
    const row = $("mkRow"); row.innerHTML = "";
    row.append(T.matrix(M, { title: "M", rowLabels: toks, colLabels: toks, masked: blocked, digits: 0 }), T.op("→"),
      T.matrix(A, { title: "softmax(S + M)", mode: "prob", rowLabels: toks, colLabels: toks, masked: blocked, digits: 2 }));
  }
  $("mkCausal").onchange = drawMask;
  T.slider("mkPad", drawMask); T.slider("mkWin", drawMask, v => (v ? v : "off"));

  /* ======================================================================
     7. Multi-head split animation
     ====================================================================== */
  (function mh() {
    const cv = $("mhCanvas"); let ctx, h = 4, t = 4, playing = false;
    const n = 4, d = 8, X = T.rng(4).matrix(n, d, 1);
    const hueOf = k => ["q", "k", "v", "o", "r", "b", "q", "k"][k];
    function draw() {
      if (!ctx) return;
      const c = ctx; c.clearRect(0, 0, c.W, c.H);
      const cs = Math.min(18, c.W / 40), dk = d / h;
      const p1 = T.clamp(t, 0, 1), p2 = T.clamp(t - 1, 0, 1), p3 = T.clamp(t - 2, 0, 1), p4 = T.clamp(t - 3, 0, 1);
      const x0 = 20, y0 = c.H / 2 - (n * cs) / 2;
      // X, splitting apart
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) {
        const k = Math.floor(j / dk), gapX = T.ease(p1) * k * 10;
        c.fillStyle = T.cellColor(X[i][j], 2, hueOf(k));
        c.fillRect(x0 + j * cs + gapX, y0 + i * cs, cs - 2, cs - 2);
      }
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText(`X (${n}×${d}) → ${h} heads of dₖ=${dk}`, x0, y0 - 10);
      // heads
      const hx = x0 + d * cs + 60, hh = Math.min(70, (c.H - 20) / h - 8), hs = hh / n;
      for (let k = 0; k < h; k++) {
        const y = 10 + k * (hh + 8) + (c.H - 20 - h * (hh + 8)) / 2;
        c.globalAlpha = T.ease(p2);
        c.strokeStyle = T.rgba(hueOf(k), .6); c.beginPath(); c.moveTo(x0 + d * cs + 10 + k * 10 * T.ease(p1), y0 + (n * cs) / 2); c.lineTo(hx - 4, y + hh / 2); c.stroke();
        const r = T.rng(100 + k * 7 + h);
        for (let i = 0; i < n; i++) { const row = T.softmax(Array.from({ length: n }, () => r.normal() * 2)); for (let j = 0; j < n; j++) { c.fillStyle = T.heat(row[j], hueOf(k)); c.fillRect(hx + j * hs, y + i * hs, hs - 1, hs - 1); } }
        c.fillStyle = T.rgba(hueOf(k), 1); c.fillText("head " + (k + 1), hx + n * hs + 6, y + hh / 2 + 4);
        c.globalAlpha = 1;
      }
      // concat & output
      const cx = hx + n * hs + 80;
      c.globalAlpha = T.ease(p3);
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) { c.fillStyle = T.rgba(hueOf(Math.floor(j / dk)), .55); c.fillRect(cx + j * cs * .8, y0 + i * cs, cs * .8 - 2, cs - 2); }
      c.fillStyle = "#93a3c0"; c.fillText("Concat", cx, y0 - 10);
      c.globalAlpha = T.ease(p4);
      const ox = cx + d * cs * .8 + 50;
      c.fillStyle = "#e6ecf7"; c.fillText("· W_O →", cx + d * cs * .8 + 4, y0 + (n * cs) / 2 + 4);
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) { c.fillStyle = T.rgba("o", .3 + .5 * Math.abs(Math.sin(i * 3 + j))); c.fillRect(ox + j * cs * .8, y0 + i * cs, cs * .8 - 2, cs - 2); }
      c.fillStyle = "#34d399"; c.fillText("MHA(X)", ox, y0 - 10);
      c.globalAlpha = 1;
    }
    T.fitCanvas(cv, .36, c2 => { ctx = c2; draw(); }, 310);
    T.tabs($("mhH"), v => { h = +v; t = 4; draw(); });
    $("mhPlay").onclick = () => { t = 0; playing = true; };
    T.animate(cv, dt => { if (playing) { t += dt * 1.1; if (t >= 4) { t = 4; playing = false; } draw(); } });
  })();

  /* ======================================================================
     8. Head zoo
     ====================================================================== */
  (function zoo() {
    const w = "The cat sat on the mat . The cat".split(" "), n = w.length;
    const lw = w.map(x => x.toLowerCase());
    const pats = {
      "previous-token": (i, j) => (j === i - 1 ? 4 : j === i && i === 0 ? 4 : 0),
      "duplicate-token": (i, j) => (j < i && lw[j] === lw[i] ? 4 : j === i ? 1 : 0),
      "induction": (i, j) => (j > 0 && j <= i && lw[j - 1] === lw[i] && j - 1 < i ? 4 : j === 0 ? .8 : 0),
      "attention sink": (i, j) => (j === 0 ? 4 : j === i ? 1 : 0),
      "local window": (i, j) => 3 - (i - j) * 1.2,
      "punctuation / delimiter": (i, j) => (w[j] === "." ? 3.5 : j === i ? 1 : 0),
    };
    const notes = {
      "previous-token": "Copies info from position t−1.",
      "duplicate-token": "Finds earlier copies of the same token.",
      "induction": "At “The” (2nd), looks at “cat”, the token that followed the previous “The”.",
      "attention sink": "Parks unused attention on token 0.",
      "local window": "Smooth decay with distance.",
      "punctuation / delimiter": "Attends to sentence boundaries.",
    };
    const grid = $("headZoo");
    Object.entries(pats).forEach(([name, f]) => {
      const div = document.createElement("div"); div.className = "card"; div.style.padding = ".8rem";
      div.innerHTML = `<div class="hname">${name}</div><canvas height="170"></canvas><div class="small muted" style="margin-top:.3rem">${notes[name]}</div>`;
      grid.append(div);
      const cv = div.querySelector("canvas");
      T.fitCanvas(cv, 1, c => {
        const lab = 34, s = (Math.min(c.W, c.H) - lab) / n;
        for (let i = 0; i < n; i++) {
          const row = T.softmax(w.map((_, j) => (j > i ? -Infinity : f(i, j))));
          for (let j = 0; j < n; j++) { c.fillStyle = j > i ? "#1a0f19" : T.heat(row[j], "o"); c.fillRect(lab + j * s, i * s, s - 1, s - 1); }
        }
        c.fillStyle = "#93a3c0"; c.font = "9px JetBrains Mono"; c.textAlign = "right";
        w.forEach((t, i) => c.fillText(t, lab - 3, i * s + s / 2 + 3));
      }, 200);
    });
  })();

  /* ======================================================================
     9. Cross-attention alignment
     ====================================================================== */
  (function cross() {
    const en = ["the", "cat", "sat", "on", "the", "mat"], fr = ["le", "chat", "s'est", "assis", "sur", "le", "tapis", "."];
    const al = [[0, .8], [1, .85], [2, .55, 1, .15], [2, .8], [3, .85], [4, .8], [5, .85], [5, .3, 2, .3]];
    const A = fr.map((_, i) => { const r = en.map(() => .03); for (let k = 0; k < al[i].length; k += 2) r[al[i][k]] += al[i][k + 1]; const s = r.reduce((a, b) => a + b, 0); return r.map(x => x / s); });
    const cv = $("crossCanvas"); let ctx, hov = -1;
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const lab = 70, s = Math.min((c.W - lab - 200) / en.length, (c.H - 40) / fr.length);
      for (let i = 0; i < fr.length; i++) for (let j = 0; j < en.length; j++) { c.fillStyle = T.heat(A[i][j], i === hov ? "q" : "o"); c.fillRect(lab + j * s, 30 + i * s, s - 2, s - 2); }
      c.font = "12px JetBrains Mono"; c.textAlign = "right";
      fr.forEach((t, i) => { c.fillStyle = i === hov ? "#f5a524" : "#e6ecf7"; c.fillText(t, lab - 6, 30 + i * s + s / 2 + 4); });
      c.textAlign = "center"; c.fillStyle = "#22d3ee"; en.forEach((t, j) => c.fillText(t, lab + j * s + s / 2, 20));
      c.textAlign = "left"; c.fillStyle = "#93a3c0"; c.fillText("queries: French (decoder) ↓    keys/values: English (encoder) →", lab, c.H - 4);
      if (hov >= 0) {
        const bx = lab + en.length * s + 20;
        c.fillStyle = "#e6ecf7"; c.fillText(`"${fr[hov]}" attends to:`, bx, 40);
        A[hov].map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, 3).forEach(([v, j], k) => {
          c.fillStyle = T.rgba("o", .85); c.fillRect(bx, 52 + k * 24, v * 150, 16); c.fillStyle = "#e6ecf7"; c.fillText(`${en[j]} ${v.toFixed(2)}`, bx + v * 150 + 6, 64 + k * 24);
        });
      }
      ctx.s = s; ctx.lab = lab;
    }
    T.fitCanvas(cv, .45, c => { ctx = c; draw(); }, 340);
    cv.addEventListener("mousemove", e => { const r = cv.getBoundingClientRect(); const y = e.clientY - r.top; const i = Math.floor((y - 30) / ctx.s); hov = i >= 0 && i < fr.length ? i : -1; draw(); });
    cv.addEventListener("mouseleave", () => { hov = -1; draw(); });
  })();

  /* ======================================================================
     10. Quadratic cost
     ====================================================================== */
  function drawCost() {
    const n = 2 ** +$("nCost").value, h = +$("nHeads").value || 1;
    const per = n * n * h;
    $("nStats").innerHTML = [
      ["tokens", n.toLocaleString()], ["score entries / layer", T.fmtBig(per)], ["naive memory / layer (fp16)", T.fmtBytes(per * 2)],
      ["FlashAttention extra memory", T.fmtBytes(n * h * 4 * 2)], ["vs. 1k tokens", ((n / 1024) ** 2).toFixed(1) + "× compute"],
    ].map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
  }
  T.slider("nCost", drawCost, v => (2 ** v).toLocaleString());
  $("nHeads").oninput = drawCost;

  /* ======================================================================
     11. FlashAttention tiling + online softmax
     ====================================================================== */
  (function flash() {
    const cv = $("faCanvas"); let ctx;
    const NB = 4, BS = 2;                          // 4 key blocks of 2 keys
    const scores = [1.2, -0.3, 2.5, 0.4, -1.0, 3.1, 0.7, 1.9];  // q·k for one query row
    const vals = [1, 4, -2, 0.5, 3, 2, -1, 0];                   // 1-d values for clarity
    let step = 0, timer = null, state;
    const reset = () => { step = 0; state = { m: -Infinity, l: 0, o: 0, log: [] }; };
    reset();
    function advance() {
      if (step >= NB) return false;
      const s = scores.slice(step * BS, step * BS + BS), v = vals.slice(step * BS, step * BS + BS);
      const mt = Math.max(...s), pt = s.map(x => Math.exp(x - mt)), lt = pt.reduce((a, b) => a + b, 0), ot = pt.reduce((a, p, i) => a + p * v[i], 0) / lt;
      const mn = Math.max(state.m, mt), a = Number.isFinite(state.m) ? Math.exp(state.m - mn) : 0, b = Math.exp(mt - mn);
      const ln = a * state.l + b * lt, on = (a * state.l * state.o + b * lt * ot) / ln;
      state.log.push(`block ${step + 1}: scores [${s.map(x => T.fmt(x, 1)).join(", ")}] → m̃=${T.fmt(mt, 2)}, ℓ̃=${T.fmt(lt, 3)} │ m: ${T.fmt(state.m, 2)}→${T.fmt(mn, 2)}, ℓ: ${T.fmt(state.l, 3)}→${T.fmt(ln, 3)}, O: ${T.fmt(state.o, 4)}→<b class="o">${T.fmt(on, 4)}</b>`);
      state.m = mn; state.l = ln; state.o = on; step++;
      return true;
    }
    function draw() {
      const p = T.softmax(scores), exact = p.reduce((a, x, i) => a + x * vals[i], 0);
      $("faLog").innerHTML = (state.log.length ? state.log.join("<br>") : "Press Step. One query, 8 keys, processed 2 at a time.") +
        (step === NB ? `<br>exact softmax(s)·v = <b class="o">${T.fmt(exact, 4)}</b> ✓ identical, and the 8-wide score row was never stored.` : "");
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      // Big tile grid (conceptual Q-blocks × K-blocks)
      const G = 4, gs = Math.min((c.H - 60) / G, c.W * .07), gx = 30, gy = 40;
      c.font = "11px JetBrains Mono"; c.fillStyle = "#93a3c0"; c.fillText("score matrix tiles (never stored in HBM)", gx, 24);
      for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
        const done = i === 0 ? j < step : false, now = i === 0 && j === step - 1;
        c.fillStyle = now ? "#f5a524" : done ? T.rgba("o", .45) : "#111a2c";
        c.fillRect(gx + j * gs, gy + i * gs, gs - 3, gs - 3);
      }
      c.fillStyle = "#93a3c0"; c.fillText("Q-block 1 →", gx, gy + G * gs + 16);
      // HBM and SRAM
      const hx = gx + G * gs + 40, hw = c.W * .25;
      T.roundRect(c, hx, gy, hw, c.H - 70, 10); c.fillStyle = "rgba(96,165,250,.06)"; c.fill(); c.strokeStyle = "#2d3e63"; c.stroke();
      c.fillStyle = "#60a5fa"; c.fillText("HBM (slow, big)", hx + 10, gy + 18);
      for (let b = 0; b < NB; b++) {
        const y = gy + 32 + b * 34;
        c.fillStyle = b === step - 1 ? "#f5a524" : b < step ? T.rgba("o", .4) : T.rgba("k", .35); c.fillRect(hx + 12, y, hw * .35, 26);
        c.fillStyle = b === step - 1 ? "#f5a524" : b < step ? T.rgba("o", .4) : T.rgba("v", .35); c.fillRect(hx + 18 + hw * .35, y, hw * .35, 26);
        c.fillStyle = "#e6ecf7"; c.fillText(`K${b + 1}`, hx + 18, y + 17); c.fillText(`V${b + 1}`, hx + 24 + hw * .35, y + 17);
      }
      const sx = hx + hw + 50, sw = c.W - sx - 20;
      T.roundRect(c, sx, gy, sw, c.H - 70, 10); c.fillStyle = "rgba(245,165,36,.06)"; c.fill(); c.strokeStyle = "#f5a524"; c.stroke();
      c.fillStyle = "#f5a524"; c.fillText("SRAM (fast, tiny)", sx + 10, gy + 18);
      c.fillStyle = "#e6ecf7";
      c.fillText("Q-block 1 (resident)", sx + 12, gy + 44);
      c.fillText(step ? `K${step},V${step} loaded` : "—", sx + 12, gy + 66);
      c.fillStyle = "#34d399";
      c.fillText(`running max m = ${T.fmt(state.m, 2)}`, sx + 12, gy + 100);
      c.fillText(`running sum ℓ = ${T.fmt(state.l, 3)}`, sx + 12, gy + 120);
      c.fillText(`running out O = ${T.fmt(state.o, 4)}`, sx + 12, gy + 140);
      if (step > 0 && step <= NB) { c.strokeStyle = c.fillStyle = "#f5a524"; T.arrow(c, hx + hw, gy + 45 + (step - 1) * 34, sx - 4, gy + 62); }
    }
    T.fitCanvas(cv, .4, c => { ctx = c; draw(); }, 300);
    $("faStep").onclick = () => { advance(); draw(); };
    $("faReset").onclick = () => { clearInterval(timer); reset(); draw(); };
    $("faPlay").onclick = () => { clearInterval(timer); reset(); draw(); timer = setInterval(() => { if (!advance()) clearInterval(timer); draw(); }, 1100); };
  })();

  /* ======================================================================
     12. MHA / GQA / MQA
     ====================================================================== */
  (function gqa() {
    const cv = $("gqaCanvas"); let ctx, mode = "gqa";
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const H = 8, KV = mode === "mha" ? 8 : mode === "gqa" ? 2 : 1, gs = H / KV;
      const xq = i => 40 + i * ((c.W - 80) / (H - 1)), xk = j => KV === 1 ? c.W / 2 : 40 + (j * gs + (gs - 1) / 2) * ((c.W - 80) / (H - 1));
      const hues = ["q", "k", "v", "o", "r", "b", "q", "k"];
      for (let i = 0; i < H; i++) { const j = Math.floor(i / gs); c.strokeStyle = T.rgba(hues[j], .6); c.lineWidth = 2; c.beginPath(); c.moveTo(xq(i), 50); c.lineTo(xk(j), c.H - 60); c.stroke(); }
      c.lineWidth = 1;
      for (let i = 0; i < H; i++) { c.fillStyle = "#f5a524"; T.roundRect(c, xq(i) - 18, 28, 36, 24, 6); c.fill(); c.fillStyle = "#1a1205"; c.font = "600 11px JetBrains Mono"; c.textAlign = "center"; c.fillText("Q" + (i + 1), xq(i), 44); }
      for (let j = 0; j < KV; j++) { c.fillStyle = T.rgba(hues[j], .9); T.roundRect(c, xk(j) - 26, c.H - 62, 52, 28, 6); c.fill(); c.fillStyle = "#0b1222"; c.fillText("K/V" + (j + 1), xk(j), c.H - 44); }
      c.textAlign = "left"; c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono";
      c.fillText(`KV cache size: ${KV}/8 = ${(KV / 8 * 100).toFixed(1)}% of MHA`, 10, c.H - 10);
      $("gqaNote").innerHTML = {
        mha: "<b>Multi-head attention:</b> every query head has its own K and V head. Most expressive, and the largest KV cache.",
        gqa: "<b>Grouped-query attention</b> (Ainslie et al., 2023): query heads share K/V within groups. Llama-3 8B uses 32 query heads with 8 KV heads, a 4× smaller cache with almost no quality loss.",
        mqa: "<b>Multi-query attention</b> (Shazeer, 2019): all query heads share a single K/V head. Smallest cache and fastest decoding, with some quality cost.",
      }[mode];
    }
    T.fitCanvas(cv, .26, c => { ctx = c; draw(); }, 210);
    T.tabs($("gqaPick"), v => { mode = v; draw(); });
  })();

  drawMask();
})();
