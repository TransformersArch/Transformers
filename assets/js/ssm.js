/* State-space models & linear attention page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0", text: "#e6ecf7" };

  /* ---------- 1. memory & compute vs sequence length ---------- */
  function costDemo() {
    const cv = $("costCanvas"); if (!cv) return;
    let L = 32, d = 4096, kvh = 8, hd = 128, N = 16, ssmE = 2;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 60, r: 16, t: 18, b: 34 }, xs = []; for (let e = 10; e <= 20; e++) xs.push(2 ** e);
      const kv = n => 2 * L * kvh * hd * n * 2; // bytes bf16
      const st = () => L * (ssmE * d) * N * 2 + L * ssmE * d * 4 * 2; // state + conv buffer, bf16
      const ys = xs.map(n => [kv(n), st()]), mx = Math.log10(Math.max(...ys.flat()) * 2), mn = Math.log10(Math.min(...ys.flat()) / 2);
      const X = i => pad.l + (W - pad.l - pad.r) * i / (xs.length - 1), Y = v => pad.t + (H - pad.t - pad.b) * (1 - (Math.log10(v) - mn) / (mx - mn));
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let e = Math.ceil(mn); e <= mx; e++) { ctx.beginPath(); ctx.moveTo(pad.l, Y(10 ** e)); ctx.lineTo(W - pad.r, Y(10 ** e)); ctx.stroke(); ctx.fillText(T.fmtBytes(10 ** e), 2, Y(10 ** e) + 4); }
      xs.forEach((n, i) => { if (i % 2 === 0) ctx.fillText(n >= 1048576 ? "1M" : (n / 1024) + "k", X(i) - 8, H - 14); });
      ctx.fillText("context length (tokens)", W / 2 - 70, H - 1);
      [[0, C.k, "Transformer KV cache (grows linearly)"], [1, C.o, "SSM recurrent state (constant)"]].forEach(([j, col, name], si) => {
        ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath(); ys.forEach((y, i) => i ? ctx.lineTo(X(i), Y(y[j])) : ctx.moveTo(X(i), Y(y[j]))); ctx.stroke();
        ctx.fillStyle = col; ctx.fillText(name, pad.l + 10, pad.t + 14 + 16 * si);
      });
      ctx.lineWidth = 1;
      const n = 131072;
      $("costStats").innerHTML = `At 128k tokens, per sequence: KV cache <b>${T.fmtBytes(kv(n))}</b> vs SSM state <b>${T.fmtBytes(st())}</b>. Decode cost per token: attention reads the whole cache, O(n); the SSM updates a fixed state, O(1).`;
    };
    const redraw = T.fitCanvas(cv, .45, draw, 340);
    T.slider("costL", v => { L = v; redraw(); });
    T.slider("costKV", v => { kvh = v; redraw(); });
    T.slider("costN", v => { N = v; redraw(); });
  }

  /* ---------- 2. linear attention associativity ---------- */
  function linAttn() {
    const box = $("laBox"); if (!box) return;
    let seed = 3;
    const go = () => {
      const r = T.rng(seed), n = 5, d = 3;
      const phi = x => x > 0 ? x + 1 : Math.exp(x);           // elu(x)+1 feature map
      const Q = r.matrix(n, d).map(row => row.map(phi)), K = r.matrix(n, d).map(row => row.map(phi)), V = r.matrix(n, d);
      const QK = T.matmul(Q, T.transpose(K));                 // n×n
      const left = T.matmul(QK, V);                           // (QK^T)V
      const KV = T.matmul(T.transpose(K), V);                 // d×d
      const right = T.matmul(Q, KV);                          // Q(K^T V)
      const err = Math.max(...left.flat().map((x, i) => Math.abs(x - right.flat()[i])));
      box.innerHTML = "";
      const row1 = T.row(T.matrix(QK, { title: "φ(Q)φ(K)ᵀ", hue: "q", digits: 1 }), T.op("·"), T.matrix(V, { title: "V", hue: "v", digits: 1 }), T.op("="), T.matrix(left, { title: "(QKᵀ)V", hue: "o", digits: 1 }));
      const row2 = T.row(T.matrix(Q, { title: "φ(Q)", hue: "q", digits: 1 }), T.op("·"), T.matrix(KV, { title: "φ(K)ᵀV", hue: "k", digits: 1 }), T.op("="), T.matrix(right, { title: "Q(KᵀV)", hue: "o", digits: 1 }));
      const lbl = t => { const p = document.createElement("p"); p.className = "small muted"; p.innerHTML = t; return p; };
      box.append(lbl(`<b>Left: quadratic order.</b> Build the n×n matrix first: O(n²d) time and O(n²) memory.`), row1, lbl(`<b>Right: linear order.</b> Build the d×d summary first: O(nd²) time and O(d²) memory. Max difference: <b>${err.toExponential(1)}</b> (identical up to float error).`), row2);
    };
    $("laSeed").onclick = () => { seed++; go(); }; go();
  }

  /* ---------- 3. selective SSM toy ---------- */
  function selDemo() {
    const cv = $("selCanvas"); if (!cv) return;
    let A = -1, dtBase = .3, sel = true;
    // a sequence where a few "important" tokens carry signal and the rest are filler noise
    const r = T.rng(8), n = 60, xs = [], imp = [];
    for (let t = 0; t < n; t++) { const isImp = [6, 22, 41].includes(t); imp.push(isImp); xs.push(isImp ? (t === 22 ? -1 : 1) : .25 * r.normal()); }
    const run = () => {
      const hs = [], dts = []; let h = 0;
      for (let t = 0; t < n; t++) {
        // selective: Δ depends on the input (softplus of a learned projection); here big on "important" tokens, tiny on filler
        const dt = sel ? (imp[t] ? 3 : .02) : dtBase;
        const Abar = Math.exp(dt * A), Bbar = (Abar - 1) / A;   // ZOH: (exp(ΔA)-1)/A · B, B=1
        h = Abar * h + Bbar * xs[t]; hs.push(h); dts.push(dt);
      }
      return { hs, dts };
    };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const { hs, dts } = run(), X = t => 40 + (W - 56) * t / (n - 1);
      const band = (y0, h, label) => { ctx.fillStyle = C.dim; ctx.font = "11px JetBrains Mono"; ctx.fillText(label, 4, y0 + 12); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(40, y0 + h / 2); ctx.lineTo(W - 16, y0 + h / 2); ctx.stroke(); };
      const h1 = H * .3, h2 = H * .2, h3 = H * .42;
      band(0, h1, "x_t"); band(h1, h2, "Δ_t"); band(h1 + h2, h3, "h_t");
      xs.forEach((x, t) => { ctx.fillStyle = imp[t] ? C.q : "rgba(147,163,192,.55)"; const y = h1 / 2, v = -x * h1 * .42; ctx.fillRect(X(t) - 2.5, Math.min(y, y + v), 5, Math.abs(v)); });
      dts.forEach((dt, t) => { ctx.fillStyle = C.v; const v = Math.min(1, dt / 3) * h2 * .45; ctx.fillRect(X(t) - 2.5, h1 + h2 / 2 - v, 5, v); });
      ctx.strokeStyle = C.o; ctx.lineWidth = 2.2; ctx.beginPath();
      const mx = Math.max(.3, ...hs.map(Math.abs));
      hs.forEach((h, t) => { const y = h1 + h2 + h3 / 2 - h / mx * h3 * .45; t ? ctx.lineTo(X(t), y) : ctx.moveTo(X(t), y); }); ctx.stroke(); ctx.lineWidth = 1;
      const end = hs[n - 1];
      $("selStats").innerHTML = sel ? `Selective: Δ is large on the 3 important tokens (write them into the state) and ≈0 on filler (state is <b>held</b>, Ā = exp(ΔA) ≈ 1). Final state = <b>${end.toFixed(2)}</b>, which still remembers the last signal (+1 at t=41).`
        : `LTI (fixed Δ = ${dtBase.toFixed(2)}): every token, including noise, is written with the same weight, and the state <b>decays</b> at rate exp(ΔA) = ${Math.exp(dtBase * A).toFixed(2)} per step. Final state = <b>${end.toFixed(2)}</b>: the signal is washed out by filler.`;
    };
    const redraw = T.fitCanvas(cv, .42, draw, 330);
    T.tabs($("selMode"), v => { sel = v === "sel"; redraw(); });
    T.slider("selA", v => { A = v; redraw(); }, v => v.toFixed(2));
    T.slider("selDt", v => { dtBase = v; redraw(); }, v => v.toFixed(2));
  }

  /* ---------- 4. parallel scan ---------- */
  function scanDemo() {
    const root = $("scanStepper"); if (!root) return;
    const n = 8, r = T.rng(2);
    const a = Array.from({ length: n }, () => +(0.5 + 0.5 * r()).toFixed(2)), b = Array.from({ length: n }, () => +(r() * 2 - 1).toFixed(2));
    const seq = []; let h = 0; for (let t = 0; t < n; t++) { h = a[t] * h + b[t]; seq.push(h); }
    // Hillis–Steele inclusive scan with operator (a1,b1)∘(a2,b2) = (a1·a2, a2·b1 + b2)
    const levels = [a.map((x, i) => [x, b[i]])];
    for (let off = 1; off < n; off *= 2) { const prev = levels[levels.length - 1]; levels.push(prev.map((e, i) => i >= off ? [prev[i - off][0] * e[0], e[0] * prev[i - off][1] + e[1]] : e)); }
    const svgFor = k => {
      const W = 640, Hh = 70 + 64 * k, cx = i => 40 + i * 78;
      let s = `<svg viewBox="0 0 ${W} ${Hh}" style="width:100%;height:auto">`;
      for (let l = 0; l <= k; l++) {
        const y = 30 + l * 64, off = 2 ** (l - 1);
        if (l > 0) for (let i = off; i < n; i++) s += `<line x1="${cx(i - off)}" y1="${y - 64 + 16}" x2="${cx(i)}" y2="${y - 16}" stroke="${l === k ? "#22d3ee" : "#2d3e63"}" stroke-width="${l === k ? 2 : 1}"/>`;
        for (let i = 0; i < n; i++) { const [A, B] = levels[l][i], done = l === levels.length - 1; s += `<rect x="${cx(i) - 34}" y="${y - 16}" width="68" height="32" rx="7" fill="${done ? "rgba(52,211,153,.18)" : "rgba(96,165,250,.12)"}" stroke="${done ? "#34d399" : "#2d3e63"}"/><text x="${cx(i)}" y="${y - 2}" text-anchor="middle" fill="#93a3c0" font-size="10" font-family="JetBrains Mono">a=${A.toFixed(2)}</text><text x="${cx(i)}" y="${y + 11}" text-anchor="middle" fill="#e6ecf7" font-size="11" font-family="JetBrains Mono">b=${B.toFixed(2)}</text>`; }
        s += `<text x="4" y="${y + 4}" fill="#5f6f8f" font-size="10" font-family="JetBrains Mono">${l === 0 ? "in" : "L" + l}</text>`;
      }
      return s + "</svg>";
    };
    const steps = levels.map((_, k) => ({
      title: k === 0 ? "Inputs: one (aₜ, bₜ) pair per token" : `Level ${k}: combine with the element ${2 ** (k - 1)} to the left`,
      html: k === 0 ? `<p>The recurrence \\(h_t = a_t h_{t-1} + b_t\\) looks inherently sequential. But composing two steps is again a step of the same form: \\((a_1,b_1)\\circ(a_2,b_2) = (a_1a_2,\\; a_2b_1 + b_2)\\). This operator is <b>associative</b>, so a parallel prefix scan applies.</p>`
        : k === levels.length - 1 ? `<p>After <b>log₂ ${n} = ${levels.length - 1}</b> levels every position holds the composition of all steps up to it, and its <i>b</i> is exactly \\(h_t\\). Sequential: [${seq.map(x => x.toFixed(2)).join(", ")}]. They match. Work O(n log n) here (O(n) with Blelloch's version), depth O(log n). Mamba's hardware-aware kernel runs this scan in GPU SRAM.</p>`
          : `<p>Each cell combines with the cell ${2 ** (k - 1)} positions to its left (cyan edges). All cells in a level update <b>in parallel</b>.</p>`,
      enter: st => { st.innerHTML = svgFor(k); },
    }));
    new T.Stepper(root, steps);
  }

  /* ---------- 5. associative recall: where fixed state struggles ---------- */
  function recallDemo() {
    const cv = $("recCanvas"); if (!cv) return;
    let state = 16;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 46, r: 16, t: 16, b: 34 }, pairs = [4, 8, 16, 32, 64, 128, 256, 512];
      const X = i => pad.l + (W - pad.l - pad.r) * i / (pairs.length - 1), Y = v => pad.t + (H - pad.t - pad.b) * (1 - v);
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let v = 0; v <= 1.001; v += .25) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText((v * 100 | 0) + "%", 6, Y(v) + 4); }
      pairs.forEach((p, i) => ctx.fillText(p, X(i) - 8, H - 14)); ctx.fillText("key-value pairs to remember", W / 2 - 80, H - 1);
      // capacity model: a state with S "slots" (dims) stores ~S pairs; beyond that, recall degrades like S/p
      const ssm = p => Math.min(1, (state * 2.2) / p) * .98, attn = () => .99;
      [[attn, C.k, "attention (reads the whole context)"], [ssm, C.o, `fixed-state model (state ≈ ${state} slots/channel)`]].forEach(([f, col, name], si) => {
        ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath(); pairs.forEach((p, i) => i ? ctx.lineTo(X(i), Y(f(p))) : ctx.moveTo(X(i), Y(f(p)))); ctx.stroke(); ctx.fillStyle = col; ctx.fillText(name, pad.l + 10, pad.t + 14 + 16 * si);
      });
      ctx.lineWidth = 1; ctx.fillStyle = C.muted; ctx.fillText("schematic capacity model, not measured data", pad.l + 10, pad.t + 48);
    };
    const redraw = T.fitCanvas(cv, .42, draw, 320);
    T.slider("recState", v => { state = v; redraw(); });
  }

  document.addEventListener("DOMContentLoaded", () => { costDemo(); linAttn(); selDemo(); scanDemo(); recallDemo(); });
})();
