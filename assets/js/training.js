/* training.html — fine-tuning, distillation, quantization widgets */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const statHTML = arr => arr.map(([l, v, cls]) => `<div class="stat"><div class="label">${l}</div><div class="value ${cls || ""}">${v}</div></div>`).join("");

  /* ======================================================================
     Lifecycle pipeline
     ====================================================================== */
  const STAGES = [
    ["Pre-training", "trillions of tokens", "Next-token prediction on 10T+ tokens of web, code, books and maths. This builds the knowledge and skills, and is ~99% of total compute. The result is a <b>base model</b> that continues text but doesn't follow instructions."],
    ["Mid-training", "long-context, domain", "Continued pre-training on curated high-quality, long-context, code/maths or domain data, often with a lower learning rate and RoPE scaling to extend the context window."],
    ["SFT", "instruction tuning", "Supervised fine-tuning on 10k–1M (prompt, response) demonstrations in a chat template. Teaches format, tone and following instructions. <a href='#sft'>Details ↓</a>"],
    ["Preference tuning", "RLHF / DPO", "Learn from comparisons (A is better than B) to make answers more helpful, honest and harmless. <a href='#rlhf'>RLHF</a> uses a reward model + PPO, and <a href='#dpo'>DPO</a> optimizes preferences directly."],
    ["Reasoning RL", "verifiable rewards", "Reinforcement learning on problems with checkable answers (maths, code, puzzles) teaches long chains of thought. <a href='#grpo'>GRPO ↓</a>"],
    ["Compress", "distil · quantize", "Make it cheaper: <a href='#distillation'>distil</a> into smaller students, <a href='#quantization'>quantize</a> to FP8/INT4, prune."],
    ["Serve", "vLLM & friends", "PagedAttention, continuous batching, speculative decoding. See <a href='generative.html#vllm'>serving</a>. Domain users then add LoRA adapters on top."],
  ];
  $("pipe").innerHTML = STAGES.map(([t, s], i) => `<div class="stage" data-i="${i}"><b>${i + 1}. ${t}</b><small>${s}</small></div>`).join("");
  const pick = i => { T.$$("#pipe .stage").forEach((e, j) => e.classList.toggle("active", j === i)); $("pipeInfo").innerHTML = `<h4>${STAGES[i][0]}</h4><p>${STAGES[i][2]}</p>`; };
  T.$$("#pipe .stage").forEach(e => (e.onclick = () => pick(+e.dataset.i)));
  pick(2);

  /* ======================================================================
     Memory calculator
     ====================================================================== */
  let ftMethod = "full";
  function ftCalc() {
    const N = +$("ftN").value * 1e9, seq = +$("ftSeq").value || 1, b = +$("ftB").value || 1, ck = $("ftCkpt").checked;
    const d = 4096 * Math.pow(N / 8e9, .4), L = Math.max(1, N / (12 * d * d));
    const lp = .005 * N;  // LoRA params ≈ 0.5%
    let parts;
    if (ftMethod === "full") parts = [["weights (bf16)", 2 * N], ["gradients (bf16)", 2 * N], ["fp32 master copy", 4 * N], ["Adam m, v (fp32)", 8 * N]];
    else if (ftMethod === "full8") parts = [["weights (bf16)", 2 * N], ["gradients (bf16)", 2 * N], ["fp32 master copy", 4 * N], ["Adam m, v (8-bit)", 2 * N]];
    else if (ftMethod === "lora") parts = [["frozen weights (bf16)", 2 * N], ["LoRA params+grads+Adam", 16 * lp]];
    else parts = [["frozen weights (NF4 + DQ)", .516 * N], ["LoRA params+grads+Adam", 16 * lp]];
    const act = ck ? seq * b * d * L * 2 + 34 * seq * b * d : 34 * seq * b * d * L;
    parts.push(["activations (est.)", act]);
    const total = parts.reduce((a, p) => a + p[1], 0);
    const hues = ["b", "q", "v", "k", "o"];
    T.bars($("ftBars"), parts.map((p, i) => ({ label: p[0], value: p[1], text: T.fmtBytes(p[1]), hue: hues[i % 5] })), { max: total });
    T.$$("#ftBars .bar-row").forEach(r => (r.style.gridTemplateColumns = "14em 1fr 6em"));
    $("ftStats").innerHTML = statHTML([["total", T.fmtBytes(total), "q"], ["80 GB GPUs needed (min)", Math.ceil(total / 80e9)], ["fits one 24 GB card?", total < 24e9 ? "yes ✓" : "no", total < 24e9 ? "o" : "r"],
      ["trainable params", T.fmtBig(ftMethod.startsWith("full") ? N : lp)]]);
  }
  T.slider("ftN", ftCalc, v => v + "B");
  T.tabs($("ftMethod"), v => { ftMethod = v; ftCalc(); });
  ["ftSeq", "ftB", "ftCkpt"].forEach(id => $(id).addEventListener("input", ftCalc));

  /* ======================================================================
     LoRA visual
     ====================================================================== */
  let lr = 4, ld = 4096, lctx;
  function drawLora() {
    const c = lctx;
    $("loraStats").innerHTML = statHTML([["full ΔW params", T.fmtBig(ld * ld)], ["LoRA params r(d+k)", T.fmtBig(lr * 2 * ld), "o"], ["fraction", (100 * lr * 2 * ld / (ld * ld)).toFixed(3) + "%", "q"], ["max rank of ΔW", lr]]);
    if (!c) return; c.clearRect(0, 0, c.W, c.H);
    const S = Math.min(c.H - 50, c.W * .26), y = 30, rw = Math.max(4, S * lr / 48);
    const r = T.rng(lr + 3), n = 24, B = r.matrix(n, lr, 1), A = r.matrix(lr, n, 1), D = T.matmul(B, A);
    const mx = Math.max(...D.flat().map(Math.abs));
    let x = 10;
    // W0
    c.fillStyle = "rgba(96,165,250,.14)"; c.fillRect(x, y, S, S); c.strokeStyle = "#60a5fa"; c.strokeRect(x, y, S, S);
    c.fillStyle = "#60a5fa"; c.font = "12px JetBrains Mono"; c.textAlign = "center"; c.fillText("W₀ (frozen ❄)", x + S / 2, y + S / 2); c.fillText(`${ld}×${ld}`, x + S / 2, y + S / 2 + 16);
    x += S + 14; c.fillStyle = "#e6ecf7"; c.font = "20px Inter"; c.fillText("+", x, y + S / 2 + 6); x += 16;
    // B
    c.fillStyle = "rgba(245,165,36,.35)"; c.fillRect(x, y, rw, S); c.strokeStyle = "#f5a524"; c.strokeRect(x, y, rw, S);
    c.fillStyle = "#f5a524"; c.font = "11px JetBrains Mono"; c.fillText("B", x + rw / 2, y - 6); c.fillText(`${ld}×${lr}`, x + rw / 2, y + S + 14);
    x += rw + 10; c.fillStyle = "#e6ecf7"; c.fillText("·", x, y + S / 2); x += 8;
    // A
    c.fillStyle = "rgba(34,211,238,.35)"; c.fillRect(x, y, S, rw); c.strokeStyle = "#22d3ee"; c.strokeRect(x, y, S, rw);
    c.fillStyle = "#22d3ee"; c.fillText("A", x + S / 2, y - 6); c.fillText(`${lr}×${ld}`, x + S / 2, y + rw + 14);
    x += S + 14; c.fillStyle = "#e6ecf7"; c.font = "20px Inter"; c.fillText("=", x, y + S / 2 + 6); x += 16;
    // ΔW heat
    const cs = S / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { c.fillStyle = T.cellColor(D[i][j], mx, "v"); c.fillRect(x + j * cs, y + i * cs, cs, cs); }
    c.fillStyle = "#a78bfa"; c.font = "11px JetBrains Mono"; c.fillText(`ΔW (rank ${lr})`, x + S / 2, y - 6);
    c.textAlign = "left";
  }
  T.fitCanvas($("loraCanvas"), .34, c => { lctx = c; drawLora(); }, 300);
  T.slider("loraR", v => { lr = v; drawLora(); }); T.slider("loraD", v => { ld = v; drawLora(); });

  /* ======================================================================
     Truncated SVD (Jacobi eigen-decomposition of MᵀM)
     ====================================================================== */
  function jacobiEig(S) {
    const n = S.length, A = S.map(r => r.slice()), V = A.map((_, i) => A.map((_, j) => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 40; sweep++) {
      let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] ** 2;
      if (off < 1e-12) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-14) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    const ev = A.map((r, i) => r[i]);
    const order = ev.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    return { vals: order.map(o => Math.max(0, o[0])), vecs: order.map(o => V.map(r => r[o[1]])) };
  }
  const SVD = {};
  function buildSVD(kind) {
    const n = 32, r = T.rng(kind === "struct" ? 5 : 6);
    let M;
    if (kind === "struct") {
      M = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) =>
        Math.sin(i / 5) * Math.cos(j / 7) * 1.2 + .6 * Math.exp(-((i - 20) ** 2 + (j - 10) ** 2) / 60) + .4 * (i > 8 && i < 14 ? Math.sin(j / 3) : 0) + r.normal() * .03));
    } else M = r.matrix(n, n, .5);
    const { vals, vecs } = jacobiEig(T.matmul(T.transpose(M), M));
    const sig = vals.map(Math.sqrt);
    const U = vecs.map((v, k) => { const mv = M.map(row => T.dot(row, v)); return mv.map(x => x / (sig[k] || 1)); });
    SVD[kind] = { M, sig, U, V: vecs };
  }
  let svdKind = "struct", svdR = 3, sctx;
  function drawSVD() {
    if (!SVD[svdKind]) buildSVD(svdKind);
    const { M, sig, U, V } = SVD[svdKind], n = 32;
    const Ar = M.map((_, i) => M.map((_, j) => { let s = 0; for (let k = 0; k < svdR; k++) s += sig[k] * U[k][i] * V[k][j]; return s; }));
    const err = M.map((row, i) => row.map((v, j) => v - Ar[i][j]));
    const fro = A => Math.sqrt(A.flat().reduce((a, x) => a + x * x, 0));
    const rel = fro(err) / fro(M);
    const energy = sig.slice(0, svdR).reduce((a, s) => a + s * s, 0) / sig.reduce((a, s) => a + s * s, 0);
    $("svdNote").innerHTML = `Rank ${svdR}: relative error <b>${(rel * 100).toFixed(1)}%</b>, capturing <b>${(energy * 100).toFixed(1)}%</b> of the energy (Σσ²), with ${svdR * 64} numbers instead of 1024. ${svdKind === "noise" ? "A random matrix has a flat spectrum: no low-rank shortcut exists." : "The spectrum drops quickly, so a few directions explain almost everything."}`;
    const c = sctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
    const S = Math.min(c.H - 30, (c.W - 60) / 4.2), cs = S / n, mx = Math.max(...M.flat().map(Math.abs));
    [[M, "target ΔW"], [Ar, `rank-${svdR} approx`], [err, "error"]].forEach(([A, t], k) => {
      const ox = k * (S + 14);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { c.fillStyle = T.cellColor(A[i][j], mx, "k"); c.fillRect(ox + j * cs, 20 + i * cs, cs, cs); }
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText(t, ox, 12);
    });
    const bx = 3 * (S + 14) + 6, bw = c.W - bx - 4, smax = sig[0];
    c.fillText("singular values σₖ", bx, 12);
    sig.forEach((s, k) => { c.fillStyle = k < svdR ? "#34d399" : "#2d3e63"; const h = (s / smax) * (S - 4); c.fillRect(bx + k * (bw / n), 20 + S - h, bw / n - 1, h); });
  }
  T.fitCanvas($("svdCanvas"), .3, c => { sctx = c; drawSVD(); }, 270);
  T.slider("svdR", v => { svdR = v; drawSVD(); });
  T.tabs($("svdPick"), v => { svdKind = v; drawSVD(); });

  /* ======================================================================
     NF4 vs INT4
     ====================================================================== */
  (function nf4() {
    const NF4 = [-1, -.6962, -.5251, -.3949, -.2844, -.1848, -.0911, 0, .0796, .1609, .2461, .3379, .4407, .5626, .7230, 1];
    const INT4 = Array.from({ length: 15 }, (_, i) => (i - 7) / 7);
    const r = T.rng(9), blocks = 300, bs = 64; let mseN = 0, mseI = 0, cnt = 0; const normed = [];
    for (let b = 0; b < blocks; b++) {
      const w = Array.from({ length: bs }, () => r.normal()), am = Math.max(...w.map(Math.abs));
      w.forEach(x => { const u = x / am; normed.push(u); const qn = NF4.reduce((a, l) => (Math.abs(l - u) < Math.abs(a - u) ? l : a)); const qi = INT4.reduce((a, l) => (Math.abs(l - u) < Math.abs(a - u) ? l : a)); mseN += (qn - u) ** 2 * am * am; mseI += (qi - u) ** 2 * am * am; cnt++; });
    }
    $("nf4Note").innerHTML = `Monte-Carlo over ${blocks} blocks of ${bs} N(0,1) weights (absmax-scaled): MSE <b class="k">NF4 ${(mseN / cnt).toFixed(4)}</b> vs <b class="q">INT4 ${(mseI / cnt).toFixed(4)}</b>. NF4 packs its levels densely where the weights actually are.`;
    T.fitCanvas($("nf4Canvas"), .26, c => {
      const X = u => 20 + (u + 1) / 2 * (c.W - 40), bins = 80, h = new Array(bins).fill(0);
      normed.forEach(u => h[Math.min(bins - 1, Math.floor((u + 1) / 2 * bins))]++);
      const mx = Math.max(...h);
      h.forEach((v, i) => { c.fillStyle = "rgba(96,165,250,.35)"; const hh = v / mx * (c.H - 70); c.fillRect(X(-1 + 2 * i / bins), c.H - 40 - hh, (c.W - 40) / bins - 1, hh); });
      c.lineWidth = 2;
      NF4.forEach(l => { c.strokeStyle = "#22d3ee"; c.beginPath(); c.moveTo(X(l), c.H - 38); c.lineTo(X(l), c.H - 24); c.stroke(); });
      INT4.forEach(l => { c.strokeStyle = "#f5a524"; c.beginPath(); c.moveTo(X(l), c.H - 20); c.lineTo(X(l), c.H - 6); c.stroke(); });
      c.lineWidth = 1; c.font = "11px JetBrains Mono"; c.fillStyle = "#22d3ee"; c.fillText("NF4 levels", 4, 14); c.fillStyle = "#f5a524"; c.fillText("INT4 levels", 100, 14); c.fillStyle = "#93a3c0"; c.fillText("histogram of w / absmax(block)", 200, 14);
    }, 230);
  })();

  /* ======================================================================
     SFT masking
     ====================================================================== */
  const sft = [["<|user|>", 0], ["What", 0], ["is", 0], ["2+2", 0], ["?", 0], ["<|assistant|>", 0], ["2+2", 1], ["equals", 1], ["4", 1], [".", 1], ["<|end|>", 1]];
  $("sftTok").innerHTML = sft.map(([t, m]) => `<span class="tok ${m ? "sel" : "mask"}">${T.esc(t)}<span class="id">${m ? "loss" : "-100"}</span></span>`).join("");

  /* ======================================================================
     DPO
     ====================================================================== */
  let dctx; const dpo = { w: .2, l: .1, b: .1 };
  function drawDPO() {
    const m = dpo.b * (dpo.w - dpo.l), loss = Math.log(1 + Math.exp(-m)), sg = 1 / (1 + Math.exp(m));
    T.tex($("dpoMath"), `\\text{margin}=\\beta(${T.fmt(dpo.w, 1)}-(${T.fmt(dpo.l, 1)}))=${T.fmt(m, 3)},\\quad \\mathcal L=-\\log\\sigma(${T.fmt(m, 3)})=${T.fmt(loss, 3)},\\quad \\hat r_w=${T.fmt(dpo.b * dpo.w, 3)},\\;\\hat r_l=${T.fmt(dpo.b * dpo.l, 3)},\\quad \\text{grad weight }\\sigma(-m)=${T.fmt(sg, 3)}`);
    const c = dctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
    const X = x => 30 + (x + 3) / 6 * (c.W - 40), Y = y => c.H - 20 - y / 3.5 * (c.H - 30);
    c.strokeStyle = "#22304d"; c.beginPath(); c.moveTo(30, Y(0)); c.lineTo(c.W, Y(0)); c.moveTo(X(0), 0); c.lineTo(X(0), c.H - 20); c.stroke();
    c.strokeStyle = "#fb7185"; c.lineWidth = 2; c.beginPath(); for (let x = -3; x <= 3; x += .02) { const y = Math.log(1 + Math.exp(-x)); x === -3 ? c.moveTo(X(x), Y(y)) : c.lineTo(X(x), Y(y)); } c.stroke(); c.lineWidth = 1;
    c.fillStyle = "#f5a524"; c.beginPath(); c.arc(X(T.clamp(m, -3, 3)), Y(loss), 6, 0, 7); c.fill();
    c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("margin β·Δlog-ratio →", c.W - 160, c.H - 6); c.fillText("−log σ(margin)", 34, 12);
    c.fillText("prefer chosen ✓", X(1.5), Y(.5)); c.fillText("prefer rejected ✗", X(-2.8), Y(2.6));
  }
  T.fitCanvas($("dpoCanvas"), .28, c => { dctx = c; drawDPO(); }, 210);
  T.slider("dpoW", v => { dpo.w = v; drawDPO(); }); T.slider("dpoL", v => { dpo.l = v; drawDPO(); }); T.slider("dpoB", v => { dpo.b = v; drawDPO(); });

  /* ======================================================================
     GRPO
     ====================================================================== */
  function grpo() {
    const p = +$("grpoP").value, rw = Array.from({ length: 8 }, () => (Math.random() < p ? 1 : 0) + (Math.random() < .7 ? .1 : 0));
    const mu = T.mean(rw), sd = Math.sqrt(T.variance(rw)) || 0;
    const A = rw.map(r => (sd ? (r - mu) / sd : 0)), mx = Math.max(1, ...A.map(Math.abs));
    $("grpoBars").innerHTML = `<div class="bars">${rw.map((r, i) => `<div class="bar-row" style="grid-template-columns:11em 1fr 4.2em"><span class="lbl">answer ${i + 1} · r=${r.toFixed(1)} ${r >= 1 ? "✓" : "✗"}</span>
      <div class="track" style="position:relative"><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#2d3e63"></div>
      <div class="fill" style="position:absolute;top:0;height:100%;${A[i] >= 0 ? "left:50%" : `right:50%`};width:${50 * Math.abs(A[i]) / mx}%;background:${A[i] >= 0 ? T.rgba("o", .85) : T.rgba("r", .85)}"></div></div>
      <span class="num">${A[i] >= 0 ? "+" : ""}${A[i].toFixed(2)}</span></div>`).join("")}</div>
      <p class="small muted">group mean ${mu.toFixed(2)}, std ${sd.toFixed(2)}${sd ? "" : " → all advantages 0, no learning signal"}. (+0.1 = format reward)</p>`;
  }
  T.slider("grpoP", grpo); $("grpoS").onclick = grpo;

  /* ======================================================================
     Distillation trainer
     ====================================================================== */
  (function kd() {
    const cls = ["cat", "lynx", "tiger", "dog", "fox", "car"], zt = [6, 4, 3.2, 2.5, 2, -3];
    let Tm = 1, mode = "soft", zs, losses = [], run = false, lctx2;
    const reset = () => { const r = T.rng(1); zs = cls.map(() => r.normal() * .3); losses = []; };
    reset();
    function draw() {
      const pt = T.softmax(zt, Tm), ps = T.softmax(zs, Tm);
      T.bars($("kdTeach"), cls.map((c, i) => ({ label: c, value: pt[i], hue: "v", text: T.fmt(pt[i], 3) })), { max: 1 });
      T.bars($("kdStud"), cls.map((c, i) => ({ label: c, value: ps[i], hue: "k", text: T.fmt(ps[i], 3) })), { max: 1 });
      const c = lctx2; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText(`KL(teacher‖student) at T=${Tm}  ·  ${mode === "soft" ? "training on soft targets" : "training on hard label 'cat' only"}`, 4, 12);
      if (losses.length > 1) {
        const mx = Math.max(...losses);
        c.strokeStyle = "#fb7185"; c.lineWidth = 2; c.beginPath();
        losses.forEach((l, i) => { const x = 4 + i / (losses.length - 1) * (c.W - 8), y = c.H - 6 - (l / mx) * (c.H - 24); i ? c.lineTo(x, y) : c.moveTo(x, y); }); c.stroke(); c.lineWidth = 1;
        c.fillStyle = "#e6ecf7"; c.fillText(losses[losses.length - 1].toFixed(4), c.W - 60, 26);
      }
    }
    function step() {
      for (let k = 0; k < 5; k++) {
        const pt = T.softmax(zt, Tm), ps = T.softmax(zs, Tm);
        let g;
        if (mode === "soft") g = ps.map((p, i) => Tm * (p - pt[i]));             // ∂(T²·KL)/∂z_s
        else { const p1 = T.softmax(zs); g = p1.map((p, i) => p - (i === 0 ? 1 : 0)); }  // CE with hard label
        zs = zs.map((z, i) => z - .3 * g[i]);
      }
      const pt = T.softmax(zt, Tm), ps = T.softmax(zs, Tm);
      losses.push(pt.reduce((a, p, i) => a + p * Math.log(p / ps[i]), 0)); if (losses.length > 300) losses.shift();
    }
    T.fitCanvas($("kdLoss"), .16, c => { lctx2 = c; draw(); }, 130);
    T.slider("kdT", v => { Tm = v; draw(); });
    T.tabs($("kdMode"), v => { mode = v; reset(); draw(); });
    $("kdTrain").onclick = () => { run = !run; $("kdTrain").textContent = run ? "⏸ Pause" : "▶ Train student"; };
    $("kdReset").onclick = () => { reset(); draw(); };
    T.animate($("kdLoss"), () => { if (run) { step(); draw(); } });
  })();

  /* ======================================================================
     Forward vs reverse KL
     ====================================================================== */
  (function kl() {
    let sep = 4, wl = .5, ctx;
    const g = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
    const xs = Array.from({ length: 321 }, (_, i) => -8 + i * .05);
    function fit() {
      const m1 = -sep / 2, m2 = sep / 2, s0 = .6, p = xs.map(x => wl * g(x, m1, s0) + (1 - wl) * g(x, m2, s0) + 1e-12);
      const mu = wl * m1 + (1 - wl) * m2, va = wl * (s0 * s0 + m1 * m1) + (1 - wl) * (s0 * s0 + m2 * m2) - mu * mu;
      const fwd = [mu, Math.sqrt(va)];
      let best = [0, 1], bv = 1e9;
      for (let m = -5; m <= 5; m += .1) for (let s = .2; s <= 4; s += .05) {
        let kl = 0; xs.forEach((x, i) => { const q = g(x, m, s); if (q > 1e-12) kl += q * Math.log(q / p[i]) * .05; });
        if (kl < bv) { bv = kl; best = [m, s]; }
      }
      return { p, fwd, rev: best };
    }
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const { p, fwd, rev } = fit(), X = x => (x + 8) / 16 * c.W, ymax = Math.max(...p, g(0, 0, rev[1]), .3) * 1.1, Y = y => c.H - 18 - y / ymax * (c.H - 30);
      const curve = (f, col, fill) => { c.beginPath(); xs.forEach((x, i) => (i ? c.lineTo(X(x), Y(f(x, i))) : c.moveTo(X(x), Y(f(x, i))))); if (fill) { c.lineTo(c.W, Y(0)); c.lineTo(0, Y(0)); c.fillStyle = fill; c.fill(); } else { c.strokeStyle = col; c.lineWidth = 2.5; c.stroke(); c.lineWidth = 1; } };
      curve((x, i) => p[i], null, "rgba(167,139,250,.25)");
      curve(x => g(x, fwd[0], fwd[1]), "#22d3ee");
      curve(x => g(x, rev[0], rev[1]), "#f5a524");
      c.font = "11px JetBrains Mono"; c.fillStyle = "#a78bfa"; c.fillText("teacher p (bimodal)", 8, 14);
      c.fillStyle = "#22d3ee"; c.fillText(`argmin KL(p‖q): μ=${fwd[0].toFixed(2)}, σ=${fwd[1].toFixed(2)}`, 8, 30);
      c.fillStyle = "#f5a524"; c.fillText(`argmin KL(q‖p): μ=${rev[0].toFixed(2)}, σ=${rev[1].toFixed(2)}`, 8, 46);
    }
    T.fitCanvas($("klCanvas"), .3, c => { ctx = c; draw(); }, 250);
    T.slider("klSep", v => { sep = v; draw(); }); T.slider("klW", v => { wl = v; draw(); });
  })();

  /* ======================================================================
     Bit-layout inspector
     ====================================================================== */
  function mini(v, E, M, bias, maxF) {
    const sign = v < 0 || Object.is(v, -0) ? 1 : 0; let a = Math.abs(v), sat = false;
    if (a > maxF) { a = maxF; sat = true; }
    let ef, man;
    if (a === 0) { ef = 0; man = 0; }
    else {
      let e = Math.floor(Math.log2(a));
      if (e < 1 - bias) { ef = 0; man = Math.round(a / 2 ** (1 - bias) * 2 ** M); if (man >= 2 ** M) { ef = 1; man = 0; } }
      else { man = Math.round((a / 2 ** e - 1) * 2 ** M); if (man >= 2 ** M) { man = 0; e++; } ef = e + bias; }
    }
    const dec = (ef === 0 ? man / 2 ** M * 2 ** (1 - bias) : (1 + man / 2 ** M) * 2 ** (ef - bias)) * (sign ? -1 : 1);
    if (Math.abs(dec) > maxF) return mini(sign ? -maxF : maxF, E, M, bias, maxF);
    const bits = [sign, ...ef.toString(2).padStart(E, "0").split("").map(Number), ...man.toString(2).padStart(M, "0").split("").map(Number)];
    const ulp = ef === 0 ? 2 ** (1 - bias - M) : 2 ** (ef - bias - M);
    return { bits, E, M, dec, sat, ulp };
  }
  function fp32(v) {
    const dv = new DataView(new ArrayBuffer(4)); dv.setFloat32(0, v); const u = dv.getUint32(0);
    const bits = u.toString(2).padStart(32, "0").split("").map(Number), ef = (u >>> 23) & 255;
    return { bits, E: 8, M: 23, dec: dv.getFloat32(0), sat: false, ulp: 2 ** ((ef || 1) - 127 - 23) };
  }
  function intq(v, b, s) {
    const lo = -(2 ** (b - 1)), hi = 2 ** (b - 1) - 1, q = T.clamp(Math.round(v / s), lo, hi), u = q < 0 ? q + 2 ** b : q;
    return { bits: u.toString(2).padStart(b, "0").split("").map(Number), int: true, dec: q * s, sat: Math.round(v / s) !== q, ulp: s, q };
  }
  let fmt = "fp32";
  function drawFmt() {
    const v = parseFloat($("fmtV").value) || 0;
    const R = { fp32: () => fp32(v), fp16: () => mini(v, 5, 10, 15, 65504), bf16: () => mini(v, 8, 7, 127, 3.3895e38), e4m3: () => mini(v, 4, 3, 7, 448), e5m2: () => mini(v, 5, 2, 15, 57344), int8: () => intq(v, 8, .05), int4: () => intq(v, 4, .5) }[fmt]();
    $("fmtBits").innerHTML = R.bits.map((b, i) => `<span class="${R.int ? "i" : i === 0 ? "s" : i <= R.E ? "e" : "m"}">${b}</span>`).join("");
    const err = Math.abs(R.dec - v);
    $("fmtStats").innerHTML = statHTML([["stored value", R.dec.toPrecision(7)], ["abs error", err.toExponential(2), err > 0 ? "r" : "o"], ["relative error", v ? (100 * err / Math.abs(v)).toPrecision(3) + "%" : "0%"], ["step size here", R.ulp.toExponential(2)], ["bits", R.bits.length], ["saturated?", R.sat ? "yes (clamped)" : "no", R.sat ? "r" : ""]]);
  }
  T.tabs($("fmtPick"), v => { fmt = v; drawFmt(); });
  $("fmtV").addEventListener("input", drawFmt);

  /* ======================================================================
     Quantize a tensor
     ====================================================================== */
  (function qt() {
    const r = T.rng(13), base = Array.from({ length: 1024 }, () => r.normal() * .02);
    const outIdx = [37, 300, 777]; let bits = 4, gran = "tensor", sym = "sym", ctx;
    function quant(w) {
      const G = gran === "tensor" ? w.length : 32, out = new Array(w.length), levelsSeen = new Set();
      for (let g0 = 0; g0 < w.length; g0 += G) {
        const seg = w.slice(g0, g0 + G);
        if (sym === "sym") {
          const s = Math.max(...seg.map(Math.abs)) / (2 ** (bits - 1) - 1) || 1e-9;
          seg.forEach((x, i) => { const q = T.clamp(Math.round(x / s), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1); out[g0 + i] = q * s; if (g0 === 0 || gran === "tensor") levelsSeen.add(q); });
        } else {
          const mn = Math.min(...seg), mx = Math.max(...seg), s = (mx - mn) / (2 ** bits - 1) || 1e-9, z = Math.round(-mn / s);
          seg.forEach((x, i) => { const q = T.clamp(Math.round(x / s) + z, 0, 2 ** bits - 1); out[g0 + i] = s * (q - z); if (g0 === 0 || gran === "tensor") levelsSeen.add(q); });
        }
      }
      return { out, used: levelsSeen.size };
    }
    function draw() {
      const w = base.slice(); if ($("qOut").checked) outIdx.forEach((i, k) => (w[i] = [.16, -.13, .19][k]));
      const { out, used } = quant(w);
      const mse = T.mean(w.map((x, i) => (x - out[i]) ** 2)), pw = T.mean(w.map(x => x * x));
      const nonOut = w.map((x, i) => (outIdx.includes(i) ? null : (x - out[i]) ** 2)).filter(x => x !== null);
      $("qStats").innerHTML = statHTML([["SQNR", (10 * Math.log10(pw / mse)).toFixed(1) + " dB", "o"], ["MSE (normal weights)", T.mean(nonOut).toExponential(2)], ["levels used (first group)", `${used} / ${2 ** bits}`],
        ["bits / weight incl. fp16 scales", (bits + (gran === "group" ? (sym === "sym" ? 16 : 32) / 32 : 0)).toFixed(2)], ["compression vs bf16", (16 / (bits + (gran === "group" ? (sym === "sym" ? .5 : 1) : 0))).toFixed(1) + "×"]]);
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const lim = .2, X = x => 10 + (x + lim) / (2 * lim) * (c.W - 20), bins = 120, h = new Array(bins).fill(0), hq = new Array(bins).fill(0);
      w.forEach(x => { const b = Math.floor((x + lim) / (2 * lim) * bins); if (b >= 0 && b < bins) h[b]++; });
      out.forEach(x => { const b = Math.floor((x + lim) / (2 * lim) * bins); if (b >= 0 && b < bins) hq[b]++; });
      const mx = Math.max(...h, ...hq.map(v => v / 3)), mid = c.H / 2;
      h.forEach((v, i) => { c.fillStyle = "rgba(96,165,250,.7)"; const hh = v / mx * (mid - 20); c.fillRect(X(-lim + 2 * lim * i / bins), mid - hh, (c.W - 20) / bins - 1, hh); });
      hq.forEach((v, i) => { if (!v) return; c.fillStyle = "rgba(245,165,36,.85)"; const hh = Math.min(mid - 20, v / mx * (mid - 20)); c.fillRect(X(-lim + 2 * lim * i / bins), mid + 4, (c.W - 20) / bins - 1, hh); });
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText("original weight histogram", 12, 14); c.fillText("after quantize → dequantize (bars clipped)", 12, c.H - 6);
      if ($("qOut").checked) outIdx.forEach((i, k) => { const x = X([.16, -.13, .19][k]); c.fillStyle = "#fb7185"; c.beginPath(); c.arc(x, mid - 8, 4, 0, 7); c.fill(); });
    }
    T.fitCanvas($("qCanvas"), .32, c => { ctx = c; draw(); }, 270);
    T.slider("qB", v => { bits = v; draw(); });
    T.tabs($("qGran"), v => { gran = v; draw(); }); T.tabs($("qSym"), v => { sym = v; draw(); });
    $("qOut").onchange = draw;
  })();

  /* ======================================================================
     SmoothQuant
     ====================================================================== */
  (function sq() {
    const C = 16, r = T.rng(4), xm = Array.from({ length: C }, (_, j) => (j === 3 ? 48 : j === 11 ? 70 : 1 + r() * 2)), wm = Array.from({ length: C }, () => .3 + r() * .5);
    let a = 0, ctx;
    function draw() {
      const s = xm.map((x, j) => Math.pow(x, a) / Math.pow(wm[j], 1 - a)), X2 = xm.map((x, j) => x / s[j]), W2 = wm.map((w, j) => w * s[j]);
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const bw = (c.W - 60) / C, half = c.H / 2 - 18;
      const row = (vals, y0, col, name) => {
        const mx = Math.max(...vals), mean = T.mean(vals);
        vals.forEach((v, j) => { const h = v / mx * (half - 16); c.fillStyle = col; c.fillRect(50 + j * bw, y0 + half - h, bw - 3, h); });
        c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.fillText(`${name}  max/mean = ${(mx / mean).toFixed(1)} ${mx / mean > 5 ? "→ hard to quantize" : "→ INT8-friendly"}`, 50, y0 + 10);
      };
      row(X2, 4, "rgba(245,165,36,.85)", "activations X·diag(s)⁻¹");
      row(W2, half + 26, "rgba(34,211,238,.85)", "weights diag(s)·W");
    }
    T.fitCanvas($("sqCanvas"), .3, c => { ctx = c; draw(); }, 240);
    T.slider("sqA", v => { a = v; draw(); });
  })();

  /* ======================================================================
     GPTQ vs RTN
     ====================================================================== */
  (function gptq() {
    const d = 24, n = 256; let seed = 3, bits = 3, ctx, res;
    function inv(A) {
      const m = A.length, M = A.map((r, i) => [...r, ...A.map((_, j) => (i === j ? 1 : 0))]);
      for (let i = 0; i < m; i++) {
        let p = i; for (let k = i + 1; k < m; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;
        [M[i], M[p]] = [M[p], M[i]];
        const piv = M[i][i]; for (let j = 0; j < 2 * m; j++) M[i][j] /= piv;
        for (let k = 0; k < m; k++) if (k !== i) { const f = M[k][i]; if (f) for (let j = 0; j < 2 * m; j++) M[k][j] -= f * M[i][j]; }
      }
      return M.map(r => r.slice(m));
    }
    function run() {
      const r = T.rng(seed), mix = r.matrix(d, d, .5); for (let i = 0; i < d; i++) mix[i][i] += 1;
      const X = T.matmul(r.matrix(n, d, 1), mix), w = Array.from({ length: d }, () => r.normal() * .5);
      const s = Math.max(...w.map(Math.abs)) / (2 ** (bits - 1) - 1), Q = x => T.clamp(Math.round(x / s), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s;
      const rtn = w.map(Q);
      const H = T.matmul(T.transpose(X), X).map(row => row.map(v => 2 * v / n));
      const damp = .01 * T.mean(H.map((row, i) => row[i])); H.forEach((row, i) => (row[i] += damp));
      let Hi = inv(H); const ww = w.slice(), gq = new Array(d);
      for (let i = 0; i < d; i++) {
        gq[i] = Q(ww[i]); const err = (ww[i] - gq[i]) / Hi[i][i];
        for (let j = i + 1; j < d; j++) ww[j] -= err * Hi[i][j];
        const Hn = Hi.map(row => row.slice());
        for (let j = i + 1; j < d; j++) for (let k = i + 1; k < d; k++) Hn[j][k] = Hi[j][k] - Hi[j][i] * Hi[i][k] / Hi[i][i];
        Hi = Hn;
      }
      const outErr = q => T.mean(X.map(x => (T.dot(x, w) - T.dot(x, q)) ** 2));
      res = { w, rtn, gq, eR: outErr(rtn), eG: outErr(gq) };
    }
    function draw() {
      const { w, rtn, gq, eR, eG } = res;
      $("gqStats").innerHTML = statHTML([["RTN output MSE", eR.toExponential(2), "q"], ["GPTQ output MSE", eG.toExponential(2), "o"], ["improvement", (eR / eG).toFixed(1) + "×", "o"],
        ["RTN Σ|ŵ−w|", rtn.reduce((a, q, i) => a + Math.abs(q - w[i]), 0).toFixed(2)], ["GPTQ Σ|ŵ−w|", gq.reduce((a, q, i) => a + Math.abs(q - w[i]), 0).toFixed(2)]]);
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const mx = Math.max(...rtn.map((q, i) => Math.abs(q - w[i])), ...gq.map((q, i) => Math.abs(q - w[i]))), bw = (c.W - 20) / d, mid = c.H / 2;
      c.strokeStyle = "#2d3e63"; c.beginPath(); c.moveTo(10, mid); c.lineTo(c.W - 10, mid); c.stroke();
      for (let i = 0; i < d; i++) {
        const a = (rtn[i] - w[i]) / mx * (mid - 20), b = (gq[i] - w[i]) / mx * (mid - 20);
        c.fillStyle = "rgba(245,165,36,.85)"; c.fillRect(10 + i * bw, mid - Math.max(a, 0), bw / 2 - 1, Math.abs(a));
        c.fillStyle = "rgba(52,211,153,.85)"; c.fillRect(10 + i * bw + bw / 2, mid - Math.max(b, 0), bw / 2 - 1, Math.abs(b));
      }
      c.font = "11px JetBrains Mono"; c.fillStyle = "#f5a524"; c.fillText("RTN ŵ−w", 12, 14); c.fillStyle = "#34d399"; c.fillText("GPTQ ŵ−w", 100, 14); c.fillStyle = "#93a3c0"; c.fillText("weight index (quantized left → right) →", 12, c.H - 4);
    }
    T.fitCanvas($("gqCanvas"), .28, c => { ctx = c; if (res) draw(); }, 230);
    T.slider("gqB", v => { bits = v; run(); draw(); });
    $("gqSeed").onclick = () => { seed++; run(); draw(); };
  })();
})();
