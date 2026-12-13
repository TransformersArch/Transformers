/* Scaling laws & distributed training page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0", text: "#e6ecf7" };
  // Chinchilla parametric fit (Hoffmann et al., 2022, approach 3) as re-estimated by Besiroglu et al. (2024)
  const E = 1.8172, A = 482.01, B = 2085.43, al = .3478, be = .3658;
  const loss = (N, D) => E + A / N ** al + B / D ** be;
  const optN = Cf => { // minimise loss(N, C/6N) over N by golden search in log space
    let lo = Math.log(1e6), hi = Math.log(1e13);
    for (let i = 0; i < 80; i++) { const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3; const f = x => loss(Math.exp(x), Cf / (6 * Math.exp(x))); if (f(m1) < f(m2)) hi = m2; else lo = m1; }
    return Math.exp((lo + hi) / 2);
  };

  /* ---------- 1. IsoFLOP curves ---------- */
  function isoflop() {
    const cv = $("isoCanvas"); if (!cv) return;
    let logC = 23;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 50, r: 16, t: 16, b: 34 }, nlo = 7, nhi = 12, ylo = 1.8, yhi = 4;
      const X = lN => pad.l + (W - pad.l - pad.r) * (lN - nlo) / (nhi - nlo), Y = v => pad.t + (H - pad.t - pad.b) * (1 - (v - ylo) / (yhi - ylo));
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let v = 2; v <= yhi; v += .5) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(v.toFixed(1), 14, Y(v) + 4); }
      for (let e = nlo; e <= nhi; e++) ctx.fillText(["10M", "100M", "1B", "10B", "100B", "1T"][e - 7], X(e) - 12, H - 14);
      ctx.fillText("parameters N", W / 2 - 40, H - 1);
      const budgets = [19, 20, 21, 22, 23, 24, 25];
      const opts = [];
      budgets.forEach((lc, bi) => {
        const Cf = 10 ** lc, col = T.viridis(bi / (budgets.length - 1)), sel = Math.abs(lc - logC) < .01;
        ctx.strokeStyle = col; ctx.lineWidth = sel ? 3 : 1.4; ctx.beginPath(); let first = true;
        for (let lN = nlo; lN <= nhi; lN += .02) { const N = 10 ** lN, D = Cf / (6 * N); if (D < 1e7) break; const l = loss(N, D); if (l > yhi) { first = true; continue; } first ? ctx.moveTo(X(lN), Y(l)) : ctx.lineTo(X(lN), Y(l)); first = false; }
        ctx.stroke();
        const No = optN(Cf); opts.push([Math.log10(No), loss(No, Cf / (6 * No))]);
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(Math.log10(No)), Y(loss(No, Cf / (6 * No))), sel ? 6 : 3.5, 0, 7); ctx.fill();
        ctx.fillText(`1e${lc}`, X(Math.log10(No)) - 10, Y(loss(No, Cf / (6 * No))) + 18);
      });
      ctx.setLineDash([5, 4]); ctx.strokeStyle = C.r; ctx.lineWidth = 1.5; ctx.beginPath(); opts.forEach(([x, y], i) => i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
      const Cf = 10 ** logC, No = optN(Cf), Do = Cf / (6 * No);
      $("isoStats").innerHTML = `Budget <b>${Cf.toExponential(0)}</b> FLOPs → compute-optimal <b>N ≈ ${T.fmtBig(No)}</b> params, <b>D ≈ ${T.fmtBig(Do)}</b> tokens (<b>${(Do / No).toFixed(0)}</b> tokens/param), predicted loss ${loss(No, Do).toFixed(3)}. ≈ ${(Cf / (989e12 * .4 * 3600 * 24)).toFixed(Cf > 1e24 ? 0 : 1)} H100-days at 40% MFU.`;
    };
    const redraw = T.fitCanvas(cv, .5, draw, 380);
    T.slider("isoC", v => { logC = v; redraw(); }, v => "1e" + v);
  }

  /* ---------- 2. over-training calculator ---------- */
  function overtrain() {
    const go = () => {
      const N = +$("otN").value * 1e9, D = +$("otD").value * 1e12, Cf = 6 * N * D, No = optN(Cf), Do = Cf / (6 * No);
      const l = loss(N, D), lo = loss(No, Do);
      // compute needed by a chinchilla-optimal model to reach the same loss
      let lo2 = 18, hi2 = 28; for (let i = 0; i < 60; i++) { const m = (lo2 + hi2) / 2, c = 10 ** m, n = optN(c); if (loss(n, c / (6 * n)) > l) lo2 = m; else hi2 = m; }
      const Ceq = 10 ** hi2, Neq = optN(Ceq);
      $("otOut").innerHTML = `<div class="kv">
        <b>training compute</b><span>${Cf.toExponential(2)} FLOPs (${(D / N).toFixed(0)} tokens/param)</span>
        <b>predicted loss</b><span>${l.toFixed(3)} (compute-optimal at same FLOPs: ${lo.toFixed(3)} with ${T.fmtBig(No)} params)</span>
        <b>same loss, Chinchilla-optimal</b><span>${T.fmtBig(Neq)} params, ${Ceq.toExponential(2)} FLOPs: <b>${(Cf / Ceq).toFixed(2)}×</b> less training compute</span>
        <b>inference cost per token</b><span>${T.fmtBig(2 * N)} FLOPs vs ${T.fmtBig(2 * Neq)}: your model is <b>${(Neq / N).toFixed(2)}×</b> cheaper to serve</span></div>`;
    };
    T.slider("otN", go, v => v + "B"); T.slider("otD", go, v => v + "T");
  }

  /* ---------- 3. training time ---------- */
  function trainTime() {
    const go = () => {
      const N = +$("ttN").value * 1e9, D = +$("ttD").value * 1e12, G = +$("ttG").value, mfu = +$("ttM").value / 100, peak = +$("ttGpu").value * 1e12;
      const Cf = 6 * N * D, sec = Cf / (G * peak * mfu), days = sec / 86400, gpuh = G * sec / 3600;
      $("ttOut").innerHTML = `<div class="stat-row">${[["total FLOPs", Cf.toExponential(2)], ["wall-clock", days < 2 ? (days * 24).toFixed(1) + " h" : days.toFixed(1) + " days"], ["GPU-hours", T.fmtBig(gpuh)], ["cost @ $2.5/GPU-h", "$" + T.fmtBig(gpuh * 2.5)], ["tokens / s", T.fmtBig(D / sec)]].map(([k, v]) => `<div class="stat"><div class="value">${v}</div><div class="label">${k}</div></div>`).join("")}</div>`;
    };
    ["ttN", "ttD", "ttG", "ttM"].forEach(id => T.slider(id, go)); $("ttGpu").addEventListener("change", go); go();
  }

  /* ---------- 4. parallelism visualizer ---------- */
  function parallel() {
    const cv = $("parCanvas"); if (!cv) return;
    let mode = "dp", t0 = 0;
    const TXT = {
      dp: "<b>Data parallel (DDP).</b> Every GPU holds a full copy of the model and processes a different slice of the batch. After the backward pass an <b>all-reduce</b> averages gradients so all replicas stay identical. Simple and efficient, but memory per GPU equals the whole model + optimizer state.",
      fsdp: "<b>FSDP / ZeRO-3.</b> Like data parallel, but parameters, gradients and optimizer states are <b>sharded</b>: each GPU stores 1/N. Before each layer's compute an <b>all-gather</b> rebuilds that layer's weights; afterwards they are freed. Gradients are <b>reduce-scattered</b>, so memory scales down with GPU count at the cost of ~1.5× DDP communication.",
      tp: "<b>Tensor parallel (Megatron).</b> Each weight matrix is split across GPUs. The first MLP matrix is split by columns and the second by rows, so the block needs only one <b>all-reduce</b> in the forward pass. Attention splits by heads. Communication happens every layer, so it is kept inside a node on NVLink (typically TP ≤ 8).",
      pp: "<b>Pipeline parallel.</b> Layers are split into stages on different GPUs; micro-batches flow through like an assembly line. Idle time at start-up and drain is the <b>bubble</b>: fraction ≈ (p−1)/(m+p−1) for p stages and m micro-batches. 1F1B and interleaved schedules shrink it.",
      ep: "<b>Expert parallel.</b> In MoE layers, different experts live on different GPUs. Tokens are sent to their experts with an <b>all-to-all</b>, processed, and sent back with another all-to-all. Load imbalance and all-to-all latency are the main costs.",
      cp: "<b>Context / sequence parallel.</b> For very long sequences, the <i>sequence</i> is split across GPUs. <b>Ring attention</b> passes K/V blocks around a ring so each GPU's queries eventually see all keys, overlapping communication with the blockwise attention compute.",
    };
    const draw = (ctx, t) => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const G = 4, gw = (W - 60) / G, gy = 40, gh = H - 100, ph = (t % 4) / 4;
      ctx.font = "11px JetBrains Mono";
      const gpu = i => { const x = 30 + i * gw; ctx.strokeStyle = C.line; ctx.fillStyle = "#0c1220"; T.roundRect(ctx, x + 6, gy, gw - 12, gh, 10); ctx.fill(); ctx.stroke(); ctx.fillStyle = C.muted; ctx.fillText(`GPU ${i}`, x + 14, gy - 8); return x + 6; };
      const layers = 8;
      const block = (x, y, w, h, col, a = .85, label) => { ctx.fillStyle = col; ctx.globalAlpha = a; T.roundRect(ctx, x, y, w, h, 4); ctx.fill(); ctx.globalAlpha = 1; if (label) { ctx.fillStyle = "#070b14"; ctx.fillText(label, x + 4, y + h / 2 + 4); } };
      const lh = (gh - 30) / layers;
      for (let i = 0; i < G; i++) {
        const x = gpu(i), w = gw - 28;
        if (mode === "dp") { for (let l = 0; l < layers; l++) block(x + 8, gy + 10 + l * lh, w, lh - 4, C.b, .7, `L${l + 1}`); block(x + 8, gy + gh - 18, w * .4, 12, C.q, 1); ctx.fillStyle = C.q; ctx.fillText(`batch ${i}`, x + 8 + w * .42, gy + gh - 8); }
        if (mode === "fsdp") { for (let l = 0; l < layers; l++) { const active = l === Math.floor(ph * layers); block(x + 8, gy + 10 + l * lh, active ? w : w / G, lh - 4, active ? C.o : C.b, active ? .95 : .6, active ? `L${l + 1} (gathered)` : ""); } }
        if (mode === "tp") { for (let l = 0; l < layers; l++) block(x + 8, gy + 10 + l * lh, w, lh - 4, C.v, .45 + .1 * (i % 2), `L${l + 1} [:, ${i}/4]`); }
        if (mode === "pp") { for (let l = 0; l < 2; l++) block(x + 8, gy + 10 + l * lh * 3.5, w, lh * 3.3, C.b, .7, `L${i * 2 + l + 1}`); }
        if (mode === "ep") { block(x + 8, gy + 10, w, lh * 2, C.b, .5, "attention (replicated)"); for (let e = 0; e < 2; e++) block(x + 8, gy + 20 + lh * (2.4 + e * 2.6), w, lh * 2.2, [C.q, C.k, C.v, C.o, C.r, C.b, "#facc15", "#f472b6"][i * 2 + e], .85, `expert ${i * 2 + e}`); }
        if (mode === "cp") { for (let s = 0; s < 4; s++) block(x + 8 + s * w / 4, gy + 10, w / 4 - 3, 20, s === i ? C.q : "#1a2440", 1, s === i ? "Q" : ""); const kvb = (i + Math.floor(t * 1.2)) % G; block(x + 8 + kvb * w / 4, gy + 40, w / 4 - 3, 20, C.k, 1, "KV"); ctx.fillStyle = C.muted; ctx.fillText(`seq chunk ${i}`, x + 8, gy + 80); ctx.fillText(`sees KV block ${kvb}`, x + 8, gy + 96); }
      }
      // communication animation
      ctx.strokeStyle = { dp: C.q, fsdp: C.o, tp: C.v, pp: C.k, ep: C.r, cp: C.k }[mode]; ctx.lineWidth = 2;
      const yb = H - 40;
      if (mode === "pp") {
        const k = Math.floor(t * 1.5) % G; ctx.fillStyle = C.k; const x = 30 + k * gw + gw / 2; ctx.beginPath(); ctx.arc(x + ph * gw, yb, 7, 0, 7); ctx.fill(); ctx.fillStyle = C.muted; ctx.fillText("activations → next stage (point-to-point)", 30, H - 12);
      } else if (mode === "ep") {
        for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) if (i !== j) { const x1 = 30 + i * gw + gw / 2, x2 = 30 + j * gw + gw / 2, xm = T.lerp(x1, x2, ph); ctx.fillStyle = [C.q, C.k, C.v, C.o][i]; ctx.beginPath(); ctx.arc(xm, yb - 8 + 4 * (j - i), 3, 0, 7); ctx.fill(); }
        ctx.fillStyle = C.muted; ctx.fillText("all-to-all: tokens travel to their experts and back", 30, H - 12);
      } else if (mode === "cp") {
        ctx.beginPath(); for (let i = 0; i < G; i++) { const x1 = 30 + i * gw + gw / 2, x2 = 30 + ((i + 1) % G) * gw + gw / 2; ctx.moveTo(x1, yb); ctx.quadraticCurveTo((x1 + x2) / 2, yb + (i === G - 1 ? 26 : -14), x2, yb); } ctx.stroke(); ctx.fillStyle = C.muted; ctx.fillText("ring: each GPU forwards its KV block to the next", 30, H - 12);
      } else {
        ctx.beginPath(); ctx.moveTo(30 + gw / 2, yb); ctx.lineTo(30 + (G - .5) * gw, yb); ctx.stroke();
        for (let i = 0; i < G; i++) { ctx.fillStyle = ctx.strokeStyle; ctx.beginPath(); ctx.arc(30 + (i + .5) * gw, yb, 4 + 3 * Math.abs(Math.sin(t * 3 + i)), 0, 7); ctx.fill(); }
        ctx.fillStyle = C.muted; ctx.fillText({ dp: "all-reduce gradients once per step", fsdp: "all-gather params per layer · reduce-scatter grads", tp: "all-reduce activations every layer (needs NVLink)" }[mode], 30, H - 12);
      }
      ctx.lineWidth = 1;
    };
    let ctx = null;
    const redraw = T.fitCanvas(cv, .5, c => { ctx = c; draw(c, t0); }, 360);
    T.animate(cv, dt => { t0 += dt; if (ctx) draw(ctx, t0); });
    T.tabs($("parMode"), v => { mode = v; $("parTxt").innerHTML = TXT[v]; redraw(); });
  }

  /* ---------- 5. pipeline schedule ---------- */
  function pipeline() {
    const cv = $("ppCanvas"); if (!cv) return;
    let p = 4, m = 8, sched = "gpipe";
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      // build schedule: list per stage of [start, kind, mb]; forward = 1 unit, backward = 2 units
      const ev = Array.from({ length: p }, () => []);
      if (sched === "gpipe") {
        for (let s = 0; s < p; s++) for (let i = 0; i < m; i++) ev[s].push([s + i, "F", i]);
        const fEnd = p - 1 + m;
        for (let s = p - 1; s >= 0; s--) for (let i = m - 1; i >= 0; i--) ev[s].push([fEnd + (p - 1 - s) * 2 + (m - 1 - i) * 2, "B", i]);
      } else { // 1F1B simulated with dependencies
        const fDone = Array.from({ length: p }, () => []), bDone = Array.from({ length: p }, () => []), time = new Array(p).fill(0);
        const queue = Array.from({ length: p }, (_, s) => { const warm = Math.min(m, p - s); const q = []; let f = 0, b = 0; for (let i = 0; i < warm; i++) q.push(["F", f++]); while (b < m) { q.push(["B", b++]); if (f < m) q.push(["F", f++]); } return q; });
        let progress = true;
        while (progress) {
          progress = false;
          for (let s = 0; s < p; s++) {
            if (!queue[s].length) continue;
            const [k, i] = queue[s][0];
            let ready = k === "F" ? (s === 0 ? 0 : fDone[s - 1][i]) : (s === p - 1 ? fDone[s][i] : bDone[s + 1][i]);
            if (ready === undefined) continue;
            const st = Math.max(time[s], ready), dur = k === "F" ? 1 : 2;
            ev[s].push([st, k, i]); time[s] = st + dur; (k === "F" ? fDone : bDone)[s][i] = st + dur; queue[s].shift(); progress = true;
          }
        }
      }
      const total = Math.max(...ev.flat().map(([s, k]) => s + (k === "F" ? 1 : 2)));
      const uw = (W - 70) / total, rh = Math.min(34, (H - 40) / p);
      ctx.font = "10px JetBrains Mono";
      for (let s = 0; s < p; s++) {
        ctx.fillStyle = C.muted; ctx.fillText(`stage ${s}`, 2, 20 + s * rh + rh / 2);
        ctx.fillStyle = "rgba(251,113,133,.12)"; ctx.fillRect(60, 14 + s * rh, total * uw, rh - 4);
        ev[s].forEach(([st, k, i]) => { const w = (k === "F" ? 1 : 2) * uw; ctx.fillStyle = k === "F" ? T.rgba("k", .3 + .6 * (i / m)) : T.rgba("v", .3 + .6 * (i / m)); ctx.fillRect(60 + st * uw + 1, 14 + s * rh, w - 2, rh - 4); if (uw > 12) { ctx.fillStyle = "#070b14"; ctx.fillText(i, 60 + st * uw + 3, 14 + s * rh + rh / 2 + 2); } });
      }
      const busy = p * m * 3, bubble = 1 - busy / (p * total);
      ctx.fillStyle = C.muted; ctx.fillText(`time →   cyan = forward, violet = backward (2× cost), red = idle bubble`, 60, H - 6);
      $("ppStats").innerHTML = `bubble = <b>${(bubble * 100).toFixed(1)}%</b> of GPU time (theory (p−1)/(m+p−1) = ${(100 * (p - 1) / (m + p - 1)).toFixed(1)}%) · peak activations stored per stage: <b>${sched === "gpipe" ? m : "≤ " + p}</b> micro-batches`;
    };
    const redraw = T.fitCanvas(cv, .34, draw, 260);
    T.slider("ppP", v => { p = v; redraw(); }); T.slider("ppM", v => { m = v; redraw(); });
    T.tabs($("ppSched"), v => { sched = v; redraw(); });
  }

  /* ---------- 6. ZeRO memory ---------- */
  function zero() {
    const go = () => {
      const psi = +$("zN").value * 1e9, Nd = +$("zG").value, K = 12;
      const rows = [["DDP", 2 * psi + 2 * psi + K * psi], ["ZeRO-1 opt", 2 * psi + 2 * psi + K * psi / Nd], ["ZeRO-2 +grad", 2 * psi + (2 * psi + K * psi) / Nd], ["ZeRO-3 all", (2 * psi + 2 * psi + K * psi) / Nd]];
      T.bars($("zBars"), rows.map(([l, v]) => ({ label: l, value: v / 1e9 })), { hue: "v", digits: 1 });
      $("zNote").innerHTML = `Model states only (bf16 params + bf16 grads + fp32 Adam: master weights, m, v = 12 bytes/param), in GB per GPU across ${Nd} GPUs. Activations come on top and are handled by <b>activation checkpointing</b> (recompute in backward: ≈ +33% compute, much less memory).`;
    };
    T.slider("zN", go, v => v + "B"); T.slider("zG", go);
  }

  /* ---------- 7. roofline ---------- */
  function roofline() {
    const cv = $("roofCanvas"); if (!cv) return;
    let batch = 1, gpu = "h100";
    const G = { h100: [989, 3.35, "H100 SXM (bf16 dense)"], a100: [312, 2.0, "A100 80GB (bf16)"], b200: [2250, 8, "B200 (bf16 dense)"] };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const [peak, bw, name] = G[gpu], pad = { l: 56, r: 16, t: 16, b: 36 };
      const xl = -1, xh = 4, yl = 0, yh = Math.log10(peak * 3);
      const X = ai => pad.l + (W - pad.l - pad.r) * (Math.log10(ai) - xl) / (xh - xl), Y = tf => pad.t + (H - pad.t - pad.b) * (1 - (Math.log10(tf) - yl) / (yh - yl));
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.strokeStyle = C.line;
      for (let e = xl; e <= xh; e++) { ctx.beginPath(); ctx.moveTo(X(10 ** e), pad.t); ctx.lineTo(X(10 ** e), H - pad.b); ctx.stroke(); ctx.fillText(10 ** e, X(10 ** e) - 6, H - 20); }
      for (let e = 0; e <= yh; e++) { ctx.fillText(10 ** e + " TF", 2, Y(10 ** e) + 4); }
      ctx.fillText("arithmetic intensity (FLOPs per byte moved)", W / 2 - 130, H - 4);
      const ridge = peak / bw; // FLOPs/byte where compute-bound starts (TF / (TB/s))
      ctx.strokeStyle = C.o; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(X(.1), Y(.1 * bw)); ctx.lineTo(X(ridge), Y(peak)); ctx.lineTo(X(1e4), Y(peak)); ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = C.o; ctx.fillText(`${name}: ${peak} TFLOP/s, ${bw} TB/s, ridge ≈ ${ridge.toFixed(0)} FLOP/B`, pad.l + 6, pad.t + 12);
      // decode GEMV with batch b, bf16 weights: FLOPs 2*b*N, bytes ≈ 2N → AI ≈ b
      const ai = batch, perf = Math.min(peak, ai * bw);
      ctx.fillStyle = C.q; ctx.beginPath(); ctx.arc(X(ai), Y(perf), 7, 0, 7); ctx.fill(); ctx.fillText(`decode, batch ${batch}`, X(ai) + 10, Y(perf) + 4);
      const pf = 2048; ctx.fillStyle = C.k; ctx.beginPath(); ctx.arc(X(pf), Y(peak), 7, 0, 7); ctx.fill(); ctx.fillText("prefill 2k tokens", X(pf) - 120, Y(peak) + 20);
      $("roofStats").innerHTML = `Decoding at batch ${batch}: arithmetic intensity ≈ ${batch} FLOP/byte (each bf16 weight, 2 bytes, is used for 2·batch FLOPs) → at most <b>${perf.toFixed(0)} TFLOP/s</b> = <b>${(100 * perf / peak).toFixed(1)}%</b> of peak. You need batch ≳ ${ridge.toFixed(0)} to become compute-bound, which is why serving engines batch aggressively.`;
    };
    const redraw = T.fitCanvas(cv, .48, draw, 360);
    T.slider("roofB", v => { batch = 2 ** v; redraw(); }, v => 2 ** v);
    T.tabs($("roofGpu"), v => { gpu = v; redraw(); });
  }

  document.addEventListener("DOMContentLoaded", () => { isoflop(); overtrain(); trainTime(); parallel(); pipeline(); zero(); roofline(); });
})();
