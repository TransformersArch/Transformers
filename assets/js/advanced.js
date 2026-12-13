/* Advanced techniques page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0", text: "#e6ecf7" };

  /* ---------- 1. MoE router simulation ---------- */
  function moe() {
    const cv = $("moeCanvas"); if (!cv) return;
    let E = 8, k = 2, cf = 1.25, bal = "none", skew = 1.2, steps = 0, bias = [];
    const r = T.rng(3), nTok = 256;
    // tokens have "topics"; router logits = token·expert + noise; skew makes some experts popular
    let pref = [];
    const reset = () => { pref = Array.from({ length: E }, (_, e) => skew * Math.exp(-e / 2.2)); bias = new Array(E).fill(0); steps = 0; };
    const route = () => {
      const load = new Array(E).fill(0), probsSum = new Array(E).fill(0), dropped = [0];
      const cap = Math.ceil(cf * nTok * k / E), assigned = new Array(E).fill(0);
      for (let t = 0; t < nTok; t++) {
        const logits = pref.map((p, e) => p + r.normal());
        const probs = T.softmax(logits);
        probs.forEach((p, e) => (probsSum[e] += p / nTok));
        const sel = logits.map((l, e) => ({ e, s: l + (bal === "bias" ? bias[e] : 0) })).sort((a, b) => b.s - a.s).slice(0, k);
        sel.forEach(({ e }) => { load[e]++; if (assigned[e] < cap) assigned[e]++; else dropped[0]++; });
      }
      return { load, probsSum, dropped: dropped[0], cap };
    };
    let last = null;
    const train = () => {
      // emulate the effect of balancing over training
      const res = route();
      if (bal === "aux") { const f = res.load.map(l => l / (nTok * k)); pref = pref.map((p, e) => p - .6 * (f[e] - 1 / E) * E); }
      if (bal === "bias") { const mean = T.mean(res.load); bias = bias.map((b, e) => b - .08 * Math.sign(res.load[e] - mean)); }
      steps++; last = route();
    };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H); if (!last) last = route();
      const { load, cap, dropped } = last, mx = Math.max(cap * 1.6, ...load), bw = (W - 60) / E;
      const Y = v => H - 30 - (H - 50) * v / mx;
      ctx.font = "11px JetBrains Mono";
      load.forEach((l, e) => {
        const x = 40 + e * bw;
        ctx.fillStyle = T.rgba("k", .75); ctx.fillRect(x + 4, Y(Math.min(l, cap)), bw - 8, Y(0) - Y(Math.min(l, cap)));
        if (l > cap) { ctx.fillStyle = T.rgba("r", .85); ctx.fillRect(x + 4, Y(l), bw - 8, Y(cap) - Y(l)); }
        ctx.fillStyle = C.muted; ctx.fillText(`E${e}`, x + bw / 2 - 8, H - 12); ctx.fillText(l, x + bw / 2 - 8, Y(l) - 4);
      });
      ctx.setLineDash([5, 4]); ctx.strokeStyle = C.q; ctx.beginPath(); ctx.moveTo(36, Y(cap)); ctx.lineTo(W - 16, Y(cap)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = C.q; ctx.textAlign = "right"; ctx.fillText(`capacity = ⌈${cf}·${nTok}·${k}/${E}⌉ = ${cap}`, W - 18, Y(cap) - 6); ctx.fillStyle = C.o; ctx.fillText("perfect balance", W - 18, Y(nTok * k / E) + 14); ctx.textAlign = "left";
      const ideal = nTok * k / E; ctx.strokeStyle = C.o; ctx.beginPath(); ctx.moveTo(36, Y(ideal)); ctx.lineTo(W - 16, Y(ideal)); ctx.stroke();
      const cv2 = Math.sqrt(T.variance(load)) / T.mean(load);
      $("moeStats").innerHTML = `balancing steps: <b>${steps}</b> · dropped token-slots: <b class="${dropped ? "r" : "o"}">${dropped}</b> / ${nTok * k} (${(100 * dropped / (nTok * k)).toFixed(1)}%) · load coefficient of variation: <b>${cv2.toFixed(2)}</b> · active params per token ≈ shared + ${k}/${E} of expert params`;
    };
    reset();
    const redraw = T.fitCanvas(cv, .4, draw, 300);
    let running = false;
    T.animate(cv, () => { if (running && steps < 400) { train(); redraw(); } });
    T.slider("moeE", v => { E = v; const ks = $("moeK"); ks.max = Math.min(8, v); if (k > v) { k = v; ks.value = v; } reset(); last = null; redraw(); });
    T.slider("moeK", v => { k = v; last = null; redraw(); });
    T.slider("moeCF", v => { cf = v; last = null; redraw(); }, v => v.toFixed(2));
    T.slider("moeSkew", v => { skew = v; reset(); last = null; redraw(); }, v => v.toFixed(1));
    T.tabs($("moeBal"), v => { bal = v; reset(); last = null; redraw(); });
    $("moeRun").onclick = () => { running = !running; $("moeRun").textContent = running ? "⏸ Pause" : "▶ Train router"; $("moeRun").classList.toggle("active", running); };
  }

  /* ---------- 2. speculative decoding ---------- */
  function spec() {
    const p = [.45, .25, .15, .1, .05], toks = ["the", "a", "this", "our", "my"];
    let q = [.3, .4, .1, .15, .05], alpha = .7, redraw = null, cRatio = .05;
    const go = () => {
      q = [0, 1, 2, 3, 4].map(i => +$(`sq${i}`).value); const z = q.reduce((s, x) => s + x, 0) || 1; q = q.map(x => x / z);
      const acc = p.reduce((s, pi, i) => s + Math.min(pi, q[i]), 0);
      const res = p.map((pi, i) => Math.max(0, pi - q[i])), rz = res.reduce((s, x) => s + x, 0) || 1;
      // Monte-Carlo check that the output distribution equals p
      const r = T.rng(9), cnt = new Array(5).fill(0), Nmc = 20000;
      const samp = d => { let u = r(), j = 0; while (j < 4 && (u -= d[j]) > 0) j++; return j; };
      for (let t = 0; t < Nmc; t++) { const x = samp(q); if (r() < Math.min(1, p[x] / q[x])) cnt[x]++; else cnt[samp(res.map(v => v / rz))]++; }
      $("specTable").innerHTML = `<table class="data"><tr><th>token</th><th>target p</th><th>draft q</th><th>accept prob min(1,p/q)</th><th>residual ∝ max(0,p−q)</th><th>empirical output</th></tr>` +
        toks.map((t, i) => `<tr><td>${t}</td><td>${p[i].toFixed(3)}</td><td>${q[i].toFixed(3)}</td><td>${Math.min(1, p[i] / q[i]).toFixed(3)}</td><td>${(res[i] / rz).toFixed(3)}</td><td><b>${(cnt[i] / Nmc).toFixed(3)}</b></td></tr>`).join("") + `</table>`;
      $("specAcc").innerHTML = `Acceptance rate α = Σ min(p, q) = <b>${acc.toFixed(3)}</b> = 1 − TV(p, q). The empirical output column matches p (up to Monte-Carlo noise, 20k samples), so speculative sampling is <b>exact</b>.`;
      specCurve(acc);
    };
    [0, 1, 2, 3, 4].forEach(i => T.slider(`sq${i}`, go, v => v.toFixed(2)));
    function specCurve(a) { alpha = a; if (redraw) redraw(); }
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 46, r: 16, t: 16, b: 34 }, gmax = 12;
      const X = g => pad.l + (W - pad.l - pad.r) * (g - 1) / (gmax - 1), Y = v => pad.t + (H - pad.t - pad.b) * (1 - v / 5);
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let v = 0; v <= 5; v++) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(v + "×", 14, Y(v) + 4); }
      for (let g = 1; g <= gmax; g++) ctx.fillText(g, X(g) - 4, H - 14); ctx.fillText("draft length γ", W / 2 - 40, H - 1);
      [[.5, C.r], [.7, C.q], [.85, C.o], [alpha, C.k]].forEach(([a, col], i) => {
        ctx.strokeStyle = col; ctx.lineWidth = i === 3 ? 3 : 1.5; ctx.beginPath();
        let best = [0, 1];
        for (let g = 1; g <= gmax; g++) { const tok = (1 - a ** (g + 1)) / (1 - a), sp = tok / (1 + g * cRatio); if (sp > best[1]) best = [g, sp]; g === 1 ? ctx.moveTo(X(g), Y(sp)) : ctx.lineTo(X(g), Y(sp)); }
        ctx.stroke(); ctx.fillStyle = col; ctx.fillText(`α=${a.toFixed(2)}${i === 3 ? " (yours)" : ""} best γ=${best[0]}: ${best[1].toFixed(2)}×`, W - 250, pad.t + 14 + 15 * i);
      });
      ctx.lineWidth = 1;
    };
    redraw = T.fitCanvas($("specCanvas"), .42, draw, 320);
    T.slider("specC", v => { cRatio = v; redraw(); }, v => v.toFixed(2));
    go();
  }

  /* ---------- 3. KV cache per token: MHA / GQA / MQA / MLA ---------- */
  function kvCalc() {
    const go = () => {
      const L = +$("kvL").value, H = +$("kvH").value, dh = +$("kvDh").value, g = +$("kvG").value, dc = +$("kvDc").value, dr = 64, bytes = 2;
      const rows = [["MHA", 2 * L * H * dh], ["GQA", 2 * L * g * dh], ["MQA", 2 * L * dh], ["MLA", L * (dc + dr)]];
      T.bars($("kvBars"), rows.map(([l, v]) => ({ label: l, value: v * bytes / 1024 })), { hue: "k", digits: 1 });
      const ctx = +$("kvCtx").value * 1024;
      $("kvNote").innerHTML = `KB per token (bf16); GQA with ${g} KV heads, MQA with 1, MLA caching a ${dc}-d latent + 64-d RoPE key. At ${ctx / 1024}k context: MHA <b>${T.fmtBytes(rows[0][1] * bytes * ctx)}</b> vs GQA <b>${T.fmtBytes(rows[1][1] * bytes * ctx)}</b> vs MLA <b>${T.fmtBytes(rows[3][1] * bytes * ctx)}</b> per sequence. DeepSeek-V3: 61 layers, 128 heads × 128 dims, latent 512 + 64 → ≈70 KB/token, versus ≈4 MB/token for equivalent full MHA.`;
    };
    ["kvL", "kvH", "kvDh", "kvG", "kvDc", "kvCtx"].forEach(id => T.slider(id, go));
  }

  /* ---------- 4. RoPE scaling: frequencies ---------- */
  function rope() {
    const cv = $("ropeCanvas"); if (!cv) return;
    let s = 4, method = "yarn";
    const d = 128, base = 10000, Ltrain = 4096;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 56, r: 16, t: 16, b: 34 }, n = d / 2;
      const X = i => pad.l + (W - pad.l - pad.r) * i / (n - 1), Y = lw => pad.t + (H - pad.t - pad.b) * (1 - lw / 8);
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let e = 0; e <= 8; e++) { ctx.beginPath(); ctx.moveTo(pad.l, Y(e)); ctx.lineTo(W - pad.r, Y(e)); ctx.stroke(); ctx.fillText("1e" + e, 14, Y(e) + 4); }
      ctx.fillText("dimension pair i →  (high frequency … low frequency)", pad.l + 20, H - 6);
      ctx.fillStyle = C.r; ctx.fillText(`training context ${Ltrain}`, W - 170, Y(Math.log10(Ltrain)) - 5);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = C.r; ctx.beginPath(); ctx.moveTo(pad.l, Y(Math.log10(Ltrain))); ctx.lineTo(W - pad.r, Y(Math.log10(Ltrain))); ctx.stroke(); ctx.setLineDash([]);
      const theta = i => base ** (-2 * i / d);
      const wave = th => 2 * Math.PI / th; // wavelength in tokens
      const methods = {
        orig: i => theta(i),
        pi: i => theta(i) / s,
        ntk: i => (base * s ** (d / (d - 2))) ** (-2 * i / d),
        yarn: i => { const lam = wave(theta(i)), rr = Ltrain / lam, a = 1, b = 32; const g = rr < a ? 0 : rr > b ? 1 : (rr - a) / (b - a); return (1 - g) * theta(i) / s + g * theta(i); },
      };
      [["orig", C.dim, "original RoPE"], [method, C.k, { pi: "position interpolation", ntk: "NTK-aware (base ↑)", yarn: "YaRN (NTK-by-parts)" }[method]]].forEach(([m, col, name], j) => {
        ctx.strokeStyle = col; ctx.lineWidth = j ? 2.6 : 1.5; ctx.beginPath();
        for (let i = 0; i < n; i++) { const y = Y(Math.log10(wave(methods[m](i)))); i ? ctx.lineTo(X(i), y) : ctx.moveTo(X(i), y); }
        ctx.stroke(); ctx.fillStyle = col; ctx.fillText(name, pad.l + 10, pad.t + 14 + 15 * j);
      });
      ctx.lineWidth = 1;
      $("ropeNote").innerHTML = {
        pi: `<b>Position interpolation</b> (Chen et al., 2023) divides every position by s, so all wavelengths stretch ×${s}. Long-range dimensions now cover ${Ltrain * s} tokens, but high-frequency dimensions lose resolution: neighbouring tokens look more alike. It needs some fine-tuning.`,
        ntk: `<b>NTK-aware</b> scaling raises the base (10000 → ${(base * s ** (d / (d - 2))).toExponential(1)}). High frequencies are barely touched (local order is preserved) and low frequencies stretch the most. It works reasonably even without fine-tuning.`,
        yarn: `<b>YaRN</b> (Peng et al., 2023) interpolates <i>by parts</i>: dimensions whose wavelength is ≪ the training context are left alone, those ≳ the context are interpolated by s, with a ramp in between. It also scales attention logits by ≈ 0.1·ln(s)+1 to restore entropy. It extends context with ~0.1% of the pre-training tokens and is used by many open models.`,
      }[method];
    };
    const redraw = T.fitCanvas(cv, .45, draw, 340);
    T.slider("ropeS", v => { s = v; redraw(); });
    T.tabs($("ropeM"), v => { method = v; redraw(); });
  }

  /* ---------- 5. optimizer race ---------- */
  function optim() {
    const cv = $("optCanvas"); if (!cv) return;
    let lr = .02, angle = .5, cond = 25;
    // rotated ill-conditioned quadratic: f = ½ (a u² + b v²) with (u,v) = R(x,y)
    const rot = (x, y) => [Math.cos(angle) * x + Math.sin(angle) * y, -Math.sin(angle) * x + Math.cos(angle) * y];
    const f = (x, y) => { const [u, v] = rot(x, y); return .5 * (cond * u * u + v * v); };
    const grad = (x, y) => { const [u, v] = rot(x, y), gu = cond * u, gv = v; return [Math.cos(angle) * gu - Math.sin(angle) * gv, Math.sin(angle) * gu + Math.cos(angle) * gv]; };
    const OPT = {
      sgd: { col: C.muted, name: "SGD", init: () => ({}), step: (s, x, g) => [x[0] - lr * g[0], x[1] - lr * g[1]] },
      mom: { col: C.b, name: "SGD + momentum 0.9", init: () => ({ m: [0, 0] }), step: (s, x, g) => { s.m = s.m.map((m, i) => .9 * m + g[i]); return x.map((xi, i) => xi - lr * s.m[i]); } },
      adam: { col: C.q, name: "Adam", init: () => ({ m: [0, 0], v: [0, 0], t: 0 }), step: (s, x, g) => { s.t++; s.m = s.m.map((m, i) => .9 * m + .1 * g[i]); s.v = s.v.map((v, i) => .999 * v + .001 * g[i] ** 2); return x.map((xi, i) => xi - lr * 10 * (s.m[i] / (1 - .9 ** s.t)) / (Math.sqrt(s.v[i] / (1 - .999 ** s.t)) + 1e-8)); } },
      lion: { col: C.v, name: "Lion (sign update)", init: () => ({ m: [0, 0] }), step: (s, x, g) => { const c = s.m.map((m, i) => .9 * m + .1 * g[i]); s.m = s.m.map((m, i) => .99 * m + .01 * g[i]); return x.map((xi, i) => xi - lr * 3 * Math.sign(c[i])); } },
      newton: { col: C.o, name: "preconditioned (Shampoo-like, ideal)", init: () => ({}), step: (s, x, g) => { const [gu, gv] = rot(g[0], g[1]), du = gu / cond, dv = gv; const dx = Math.cos(angle) * du - Math.sin(angle) * dv, dy = Math.sin(angle) * du + Math.cos(angle) * dv; return [x[0] - lr * 10 * dx, x[1] - lr * 10 * dy]; } },
    };
    let paths = {};
    const run = () => { paths = {}; Object.entries(OPT).forEach(([k, o]) => { const s = o.init(); let x = [-1.6, 1.1]; const p = [x]; for (let t = 0; t < 120; t++) { x = o.step(s, x, grad(...x)); if (!isFinite(x[0]) || Math.abs(x[0]) > 50) break; p.push(x); } paths[k] = p; }); };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const sx = W / 4, sy = H / 2.6, X = x => W / 2 + x * sx, Y = y => H / 2 - y * sy;
      for (let lv = 0; lv < 10; lv++) { // contours
        const c = .02 * 2.2 ** lv; ctx.strokeStyle = `rgba(96,165,250,${.08 + .02 * lv})`; ctx.beginPath();
        for (let a = 0; a <= 6.3; a += .05) { const u = Math.sqrt(2 * c / cond) * Math.cos(a), v = Math.sqrt(2 * c) * Math.sin(a); const x = Math.cos(angle) * u - Math.sin(angle) * v, y = Math.sin(angle) * u + Math.cos(angle) * v; a ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)); }
        ctx.stroke();
      }
      ctx.font = "11px JetBrains Mono";
      Object.entries(paths).forEach(([k, p], i) => {
        const o = OPT[k]; ctx.strokeStyle = o.col; ctx.lineWidth = 2; ctx.beginPath(); p.forEach(([x, y], j) => j ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))); ctx.stroke();
        const [lx, ly] = p[p.length - 1]; ctx.fillStyle = o.col; ctx.beginPath(); ctx.arc(X(lx), Y(ly), 4, 0, 7); ctx.fill();
        ctx.fillText(`${o.name}: f = ${f(lx, ly).toExponential(1)}`, 10, 16 + 15 * i);
      });
      ctx.lineWidth = 1; ctx.fillStyle = C.r; ctx.beginPath(); ctx.arc(X(0), Y(0), 4, 0, 7); ctx.fill();
    };
    const redraw = T.fitCanvas(cv, .5, draw, 380);
    const go = () => { run(); redraw(); };
    T.slider("optLR", v => { lr = v; go(); }, v => v.toFixed(3));
    T.slider("optCond", v => { cond = v; go(); });
    T.slider("optAng", v => { angle = v; go(); }, v => (v * 180 / Math.PI).toFixed(0) + "°");
  }

  /* ---------- 6. model merging toy ---------- */
  function merging() {
    const box = $("mergeBox"); if (!box) return;
    const go = () => {
      const r = T.rng(+$("mergeSeed").dataset.seed || 1), n = 12;
      const base = Array.from({ length: n }, () => r.normal() * .2);
      const tA = Array.from({ length: n }, (_, i) => (i < 6 ? r.normal() : .15 * r.normal())), tB = Array.from({ length: n }, (_, i) => (i >= 5 ? r.normal() : .15 * r.normal()));
      const lam = +$("mergeLam").value, dens = +$("mergeK").value;
      const avg = tA.map((a, i) => (a + tB[i]) / 2 * lam);
      // TIES: trim to top-k magnitude, elect sign, disjoint mean
      const trim = t => { const th = [...t].map(Math.abs).sort((a, b) => b - a)[Math.max(0, Math.round(dens * n) - 1)]; return t.map(x => (Math.abs(x) >= th ? x : 0)); };
      const a2 = trim(tA), b2 = trim(tB);
      const ties = a2.map((a, i) => { const b = b2[i], sgn = Math.sign(a + b) || 1, keep = [a, b].filter(x => Math.sign(x) === sgn && x !== 0); return keep.length ? lam * keep.reduce((s, x) => s + x, 0) / keep.length : 0; });
      box.innerHTML = "";
      const M = v => [v];
      box.append(T.matrix(M(tA), { title: "task vector A (math FT − base)", hue: "q", digits: 1 }), T.matrix(M(tB), { title: "task vector B (code FT − base)", hue: "k", digits: 1 }), T.matrix(M(avg), { title: `task arithmetic: λ·(A+B)/2`, hue: "v", digits: 1 }), T.matrix(M(ties), { title: `TIES: trim ${Math.round(dens * 100)}% → elect sign → mean`, hue: "o", digits: 1 }));
      const conflicts = tA.filter((a, i) => Math.sign(a) !== Math.sign(tB[i]) && Math.abs(a) > .5 && Math.abs(tB[i]) > .5).length;
      $("mergeNote").innerHTML = `${conflicts} coordinate(s) where A and B pull strongly in opposite directions. Simple averaging cancels them; TIES keeps the dominant sign and drops small, noisy updates.`;
    };
    T.slider("mergeLam", go, v => v.toFixed(2)); T.slider("mergeK", go, v => (v * 100).toFixed(0) + "%");
    $("mergeSeed").onclick = () => { $("mergeSeed").dataset.seed = (+$("mergeSeed").dataset.seed || 1) + 1; go(); };
  }

  document.addEventListener("DOMContentLoaded", () => { moe(); spec(); kvCalc(); rope(); optim(); merging(); });
})();
