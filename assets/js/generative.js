/* generative.html — multimodal widgets */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);

  /* ---------- a procedural "photo" used by several demos (RGB in 0..1) ---------- */
  function scene(N) {
    const img = new Float32Array(N * N * 3);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const u = x / N, v = y / N; let r, g, b;
      // sky gradient
      r = .95 - v * .5; g = .55 - v * .25; b = .45 + v * .35;
      // sun
      const ds = Math.hypot(u - .68, v - .3); if (ds < .13) { r = 1; g = .85 - ds; b = .35; } else if (ds < .2) { const k = (ds - .13) / .07; r = T.lerp(1, r, k); g = T.lerp(.75, g, k); b = T.lerp(.4, b, k); }
      // mountains
      const m1 = .55 + .12 * Math.sin(u * 7 + 1) + .05 * Math.sin(u * 23); if (v > m1) { r = .25; g = .2 + .1 * (1 - v); b = .45; }
      const m2 = .7 + .06 * Math.sin(u * 11 + 3); if (v > m2) { r = .12; g = .35; b = .3; }
      // a little cat silhouette
      const cx = .3, cy = .78; const body = ((u - cx) / .09) ** 2 + ((v - cy) / .06) ** 2 < 1, head = Math.hypot(u - cx + .07, v - cy + .06) < .045;
      const ear = v < cy - .08 && v > cy - .13 && Math.abs(u - (cx - .07)) < (v - (cy - .13)) * .8 + .005 && Math.abs(Math.abs(u - (cx - .07)) - .025) < .02;
      if (body || head || ear) { r = .06; g = .05; b = .1; }
      img[(y * N + x) * 3] = r; img[(y * N + x) * 3 + 1] = g; img[(y * N + x) * 3 + 2] = b;
    }
    return img;
  }
  function toCanvas(arr, N, map = v => v) {
    const c = document.createElement("canvas"); c.width = c.height = N;
    const ctx = c.getContext("2d"), id = ctx.createImageData(N, N);
    for (let i = 0; i < N * N; i++) for (let ch = 0; ch < 3; ch++) id.data[i * 4 + ch] = T.clamp(map(arr[i * 3 + ch]) * 255, 0, 255);
    for (let i = 0; i < N * N; i++) id.data[i * 4 + 3] = 255;
    ctx.putImageData(id, 0, 0); return c;
  }

  /* ======================================================================
     ViT patchify
     ====================================================================== */
  (function vit() {
    const N = 192, img = toCanvas(scene(N), N), PS = [12, 16, 24, 32];
    let P = 24, ctx, t = 1, playing = false;
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const S = Math.min(c.H - 70, c.W * .38), ox = 10, oy = 10, g = N / P, n = g * g;
      c.imageSmoothingEnabled = false;
      c.globalAlpha = .25; c.drawImage(img, ox, oy, S, S); c.globalAlpha = 1;
      const seqX = ox + S + 40, seqW = c.W - seqX - 10, cols = Math.min(n, Math.max(8, Math.floor(seqW / 22))), cell = Math.min(20, seqW / cols - 2);
      c.font = "10px JetBrains Mono"; c.fillStyle = "#93a3c0";
      c.fillText(`sequence of ${n} patch tokens (+[CLS])`, seqX, oy + 8);
      // CLS
      c.fillStyle = "#f5a524"; c.fillRect(seqX, oy + 16, cell, cell);
      for (let k = 0; k < n; k++) {
        const i = Math.floor(k / g), j = k % g;
        const sx = ox + j * (S / g), sy = oy + i * (S / g), sw = S / g;
        const slot = k + 1, tx = seqX + (slot % cols) * (cell + 2), ty = oy + 16 + Math.floor(slot / cols) * (cell + 2);
        const p = T.ease(T.clamp(t * (n + 10) / 10 - k / 10, 0, 1));
        const x = T.lerp(sx, tx, p), y = T.lerp(sy, ty, p), w = T.lerp(sw, cell, p);
        c.drawImage(img, j * P, i * P, P, P, x, y, w - (p > .5 ? 0 : 1), w - (p > .5 ? 0 : 1));
      }
      c.strokeStyle = "rgba(34,211,238,.6)";
      for (let k = 0; k <= g; k++) { c.beginPath(); c.moveTo(ox + k * S / g, oy); c.lineTo(ox + k * S / g, oy + S); c.moveTo(ox, oy + k * S / g); c.lineTo(ox + S, oy + k * S / g); c.stroke(); }
      c.fillStyle = "#93a3c0"; c.fillText(`${N}×${N}×3 image, P=${P} → ${g}×${g} grid`, ox, oy + S + 18);
      c.fillText(`each patch: ${P}·${P}·3 = ${P * P * 3} numbers → Linear → d`, ox, oy + S + 34);
    }
    T.fitCanvas($("vitCanvas"), .45, c => { ctx = c; draw(); }, 330);
    T.slider("vitP", v => {
      P = PS[v]; t = 1; draw();
      const n = (N / P) ** 2;
      $("vitNote").innerHTML = `With P = ${P}: <b>${n}</b> tokens. Attention cost ∝ N² = ${(n * n).toLocaleString()}. Halving the patch size gives 4× the tokens and 16× the attention cost. A standard ViT-B/16 on 224×224 has 14×14 = 196 tokens.`;
    }, v => PS[v]);
    $("vitPlay").onclick = () => { t = 0; playing = true; };
    T.animate($("vitCanvas"), dt => { if (!playing) return; t += dt * .35; if (t >= 1) { t = 1; playing = false; } draw(); });
  })();

  /* ======================================================================
     CLIP contrastive training (real gradient descent on angles)
     ====================================================================== */
  (function clip() {
    const labs = ["🐱", "🐶", "🚗", "🌲", "🍕", "🎸"], caps = ["a cat", "a dog", "a red car", "a pine tree", "a pizza", "a guitar"], n = 6;
    let th, ph, tau = .1, running = false, ctxA, ctxB, step = 0;
    const reset = () => { const r = T.rng(3); th = labs.map(() => r() * 6.283); ph = labs.map(() => r() * 6.283); step = 0; };
    reset();
    const sim = (i, j) => Math.cos(th[i] - ph[j]);
    function loss(a, b) {
      let L = 0;
      for (let i = 0; i < n; i++) {
        const row = b.map(p => Math.cos(a[i] - p) / tau), col = a.map(q => Math.cos(q - b[i]) / tau);
        const lse = r => { const m = Math.max(...r); return m + Math.log(r.reduce((s, x) => s + Math.exp(x - m), 0)); };
        L += lse(row) - row[i] + lse(col) - col[i];
      }
      return L / (2 * n);
    }
    function sgd() {
      const lr = .05 * tau, h = 1e-4, g1 = [], g2 = [];
      const L0 = loss(th, ph);
      for (let i = 0; i < n; i++) { const a = th.slice(); a[i] += h; g1.push((loss(a, ph) - L0) / h); const b = ph.slice(); b[i] += h; g2.push((loss(th, b) - L0) / h); }
      th = th.map((x, i) => x - lr * T.clamp(g1[i], -50, 50)); ph = ph.map((x, i) => x - lr * T.clamp(g2[i], -50, 50));
      step++; return L0;
    }
    function draw(L) {
      if (ctxA) {
        const c = ctxA; c.clearRect(0, 0, c.W, c.H);
        const lab = 30, s = Math.min((c.W - lab - 10) / n, (c.H - lab - 30) / n);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
          const v = sim(i, j); c.fillStyle = T.cellColor(v, 1, i === j ? "o" : "b"); c.fillRect(lab + j * s, lab + i * s, s - 2, s - 2);
          c.fillStyle = "#e6ecf7"; c.font = "10px JetBrains Mono"; c.textAlign = "center"; c.fillText(v.toFixed(2), lab + j * s + s / 2, lab + i * s + s / 2 + 3);
        }
        c.font = "16px sans-serif"; labs.forEach((l, i) => { c.textAlign = "center"; c.fillText(l, 14, lab + i * s + s / 2 + 6); });
        c.font = "9px JetBrains Mono"; c.fillStyle = "#93a3c0"; caps.forEach((t, j) => c.fillText(t.replace("a ", ""), lab + j * s + s / 2, lab - 6));
        c.textAlign = "left"; c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono";
        c.fillText(`step ${step}   InfoNCE loss ${(L ?? loss(th, ph)).toFixed(3)}`, lab, c.H - 8);
      }
      if (ctxB) {
        const c = ctxB; c.clearRect(0, 0, c.W, c.H); const cx = c.W / 2, cy = c.H / 2, R = Math.min(cx, cy) - 26;
        c.strokeStyle = "#22304d"; c.beginPath(); c.arc(cx, cy, R, 0, 7); c.stroke();
        const hs = ["q", "k", "v", "o", "r", "b"];
        for (let i = 0; i < n; i++) {
          const xi = cx + Math.cos(th[i]) * R, yi = cy - Math.sin(th[i]) * R, xt = cx + Math.cos(ph[i]) * R, yt = cy - Math.sin(ph[i]) * R;
          c.strokeStyle = T.rgba(hs[i], .4); c.beginPath(); c.moveTo(xi, yi); c.lineTo(xt, yt); c.stroke();
          c.fillStyle = T.rgba(hs[i], 1); c.beginPath(); c.arc(xi, yi, 6, 0, 7); c.fill();
          c.save(); c.translate(xt, yt); c.rotate(Math.PI / 4); c.fillRect(-5, -5, 10, 10); c.restore();
          c.font = "14px sans-serif"; c.fillText(labs[i], cx + Math.cos(th[i]) * (R + 16) - 7, cy - Math.sin(th[i]) * (R + 16) + 5);
        }
      }
    }
    T.fitCanvas($("clipCanvas"), .85, c => { ctxA = c; draw(); }, 310);
    T.fitCanvas($("clipEmb"), .85, c => { ctxB = c; draw(); }, 310);
    T.slider("clipTau", v => { tau = v; draw(); });
    $("clipTrain").onclick = () => { running = !running; $("clipTrain").textContent = running ? "⏸ Pause" : "▶ Train"; };
    $("clipReset").onclick = () => { reset(); draw(); };
    T.animate($("clipCanvas"), () => { if (!running) return; let L; for (let k = 0; k < 3; k++) L = sgd(); draw(L); });
  })();

  /* ======================================================================
     VLM pipeline
     ====================================================================== */
  (function vlm() {
    const cv = $("vlmCanvas"), thumb = toCanvas(scene(48), 48); let ctx, t = 3.2, playing = false, tiles = 1;
    const text = "What is the cat sitting on ?".split(" "), answer = "The cat sits on a rock at sunset .".split(" ");
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const W = c.W, H = c.H, ph = k => T.clamp(t - k, 0, 1);
      c.imageSmoothingEnabled = false; c.font = "11px JetBrains Mono";
      // image tiles
      const isz = Math.min(80, H * .3);
      for (let k = 0; k < tiles; k++) c.drawImage(thumb, 14 + (k % 3) * (isz / 3 + 2), 30 + Math.floor(k / 3) * (isz / 3 + 2), tiles === 1 ? isz : isz / 3, tiles === 1 ? isz : isz / 3);
      c.fillStyle = "#93a3c0"; c.fillText(tiles === 1 ? "image" : `${tiles} tiles + thumb`, 14, 22);
      // boxes
      const box = (x, y, w, h, col, label, a) => { c.globalAlpha = .25 + .75 * a; T.roundRect(c, x, y, w, h, 8); c.fillStyle = col + "22"; c.fill(); c.strokeStyle = col; c.stroke(); c.fillStyle = "#e6ecf7"; c.textAlign = "center"; c.fillText(label, x + w / 2, y + h / 2 + 4); c.textAlign = "left"; c.globalAlpha = 1; };
      const vx = 14 + isz + 30;
      box(vx, 24, 110, isz, "#22d3ee", "ViT (SigLIP)", ph(0));
      box(vx + 140, 24, 100, isz, "#a78bfa", "MLP projector", ph(1));
      if (ph(0) > 0) { c.strokeStyle = c.fillStyle = "#22d3ee"; T.arrow(c, 14 + isz + 4, 24 + isz / 2, vx - 4, 24 + isz / 2); }
      if (ph(1) > 0) { c.strokeStyle = c.fillStyle = "#a78bfa"; T.arrow(c, vx + 112, 24 + isz / 2, vx + 136, 24 + isz / 2); }
      // sequence row
      const nV = tiles === 1 ? 576 : (tiles + 1) * 576, shown = Math.min(40, Math.round(nV / 30));
      const sy = H * .55, cell = Math.max(6, Math.min(14, (W - 40) / (shown + text.length * 3 + 6)));
      let x = 14;
      c.fillStyle = "#93a3c0"; c.fillText("LLM input sequence", 14, sy - 8);
      const a2 = ph(2);
      ["<s>", "USER:"].forEach(w => { c.fillStyle = "#16213a"; c.fillRect(x, sy, cell * 3, cell); c.fillStyle = "#e6ecf7"; c.fillText(w, x + 2, sy + cell - 2); x += cell * 3 + 3; });
      for (let k = 0; k < shown; k++) { c.fillStyle = T.rgba("v", .3 + .6 * a2 * ((k * 37) % 10) / 10); c.fillRect(x, sy, cell - 1, cell); x += cell; }
      c.fillStyle = "#a78bfa"; c.fillText(`← ${nV} visual tokens`, 14, sy + cell + 14);
      x += 3;
      text.forEach(w => { const ww = Math.max(cell * 2, w.length * 7 + 6); c.fillStyle = T.rgba("q", .25); c.fillRect(x, sy, ww, cell); c.fillStyle = "#e6ecf7"; c.fillText(w, x + 2, sy + cell - 2); x += ww + 2; });
      // LLM + output
      box(14, H * .72, W - 28, 30, "#34d399", "Decoder-only LLM: causal attention over visual + text tokens", ph(3));
      const nOut = Math.floor(T.clamp((t - 3.2) * 4, 0, answer.length));
      c.fillStyle = "#34d399"; c.font = "600 13px Inter"; c.fillText("→ " + answer.slice(0, nOut).join(" "), 14, H - 10);
      $("vlmNote").innerHTML = `${tiles === 1 ? "One 336×336 image → 24×24 = 576 patch tokens" : `${tiles} tiles + 1 thumbnail → ${nV} visual tokens`}. Visual tokens often outnumber the text 50:1, so token-merging and compression are active research areas.`;
    }
    T.fitCanvas(cv, .38, c => { ctx = c; draw(); }, 310);
    T.slider("vlmTiles", v => { tiles = v; draw(); });
    $("vlmPlay").onclick = () => { t = 0; playing = true; };
    T.animate(cv, dt => { if (!playing) return; t += dt * .8; if (t > 6) { playing = false; } draw(); });
  })();

  /* ======================================================================
     Diffusion: forward + DDIM reverse with oracle x0 (blur ∝ noise)
     ====================================================================== */
  (function diffusion() {
    const N = 64, x0 = scene(N).map(v => v * 2 - 1), r = T.rng(17), eps = new Float32Array(N * N * 3).map(() => r.normal());
    // blur pyramid (box blur) to mimic a denoiser that predicts the posterior mean (blurry at high noise)
    const blur = [x0];
    for (let k = 1; k <= 10; k++) {
      const prev = blur[k - 1], out = new Float32Array(prev.length);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) for (let ch = 0; ch < 3; ch++) {
        let s = 0, c = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const yy = T.clamp(y + dy, 0, N - 1), xx = T.clamp(x + dx, 0, N - 1); s += prev[(yy * N + xx) * 3 + ch]; c++; }
        out[(y * N + x) * 3 + ch] = s / c;
      }
      blur.push(out);
    }
    const TT = 1000;
    const abar = { lin: [], cos: [] };
    let a = 1; for (let t = 0; t < TT; t++) { a *= 1 - (1e-4 + (0.02 - 1e-4) * t / (TT - 1)); abar.lin.push(a); }
    const f = t => Math.cos(((t / TT + .008) / 1.008) * Math.PI / 2) ** 2;
    for (let t = 0; t < TT; t++) abar.cos.push(T.clamp(f(t + 1) / f(0), 1e-5, .9999));
    let sched = "cos", tNow = 0, ictx, pctx, xt = null, x0hat = null, anim = null;
    const ab = t => (t <= 0 ? 1 : abar[sched][Math.min(TT - 1, t - 1)]);
    const fwd = t => { const s = Math.sqrt(ab(t)), n = Math.sqrt(1 - ab(t)); return x0.map((v, i) => s * v + n * eps[i]); };
    function draw() {
      const A = ab(tNow);
      $("dfSig").textContent = Math.sqrt(A).toFixed(3); $("dfNoise").textContent = Math.sqrt(1 - A).toFixed(3);
      $("dfSNR").textContent = (10 * Math.log10(A / Math.max(1e-9, 1 - A))).toFixed(1);
      if (ictx) {
        const c = ictx; c.clearRect(0, 0, c.W, c.H); c.imageSmoothingEnabled = false;
        const S = Math.min(c.H - 30, (c.W - 30) / 2);
        c.drawImage(toCanvas(xt || fwd(tNow), N, v => (v + 1) / 2), 0, 20, S, S);
        c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText(`x_t  (t = ${tNow})`, 0, 12);
        if (x0hat) { c.drawImage(toCanvas(x0hat, N, v => (v + 1) / 2), S + 20, 20, S, S); c.fillText("model's guess x̂₀", S + 20, 12); }
        else { c.drawImage(toCanvas(x0, N, v => (v + 1) / 2), S + 20, 20, S, S); c.fillText("clean x₀", S + 20, 12); }
      }
      if (pctx) {
        const c = pctx; c.clearRect(0, 0, c.W, c.H);
        const X = t => 30 + (t / TT) * (c.W - 40), Y = v => c.H - 20 - v * (c.H - 34);
        c.strokeStyle = "#22304d"; c.strokeRect(30, 14, c.W - 40, c.H - 34);
        [["cos", "#34d399"], ["lin", "#60a5fa"]].forEach(([k, col]) => {
          c.strokeStyle = col; c.lineWidth = k === sched ? 2.5 : 1; c.beginPath();
          abar[k].forEach((v, t) => (t ? c.lineTo(X(t), Y(Math.sqrt(v))) : c.moveTo(X(t), Y(Math.sqrt(v))))); c.stroke();
        });
        c.lineWidth = 1; c.strokeStyle = "#f5a524"; c.beginPath(); c.moveTo(X(tNow), 14); c.lineTo(X(tNow), c.H - 20); c.stroke();
        c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("√ᾱₜ  (green: cosine, blue: linear)", 34, 26); c.fillText("t →", c.W - 30, c.H - 6);
      }
    }
    T.fitCanvas($("dfImg"), .52, c => { ictx = c; draw(); }, 320);
    T.fitCanvas($("dfPlot"), .45, c => { pctx = c; draw(); }, 200);
    const slider = T.slider("dfT", v => { tNow = v; xt = null; x0hat = null; draw(); });
    T.tabs($("dfSched"), v => { sched = v; draw(); });
    const setT = v => { slider.value = v; $("dfT").nextElementSibling.textContent = v; tNow = v; };
    $("dfFwd").onclick = () => {
      cancelAnimationFrame(anim); xt = null; x0hat = null; const t0 = performance.now();
      const go = now => { const p = T.clamp((now - t0) / 2500, 0, 1); setT(Math.round(p * TT)); draw(); if (p < 1) anim = requestAnimationFrame(go); };
      anim = requestAnimationFrame(go);
    };
    $("dfRev").onclick = () => {
      cancelAnimationFrame(anim);
      const steps = 50; let k = 0, x = Float32Array.from(eps);   // start from pure noise
      let last = 0;
      const go = now => {
        if (now - last > 70) {
          last = now;
          const t = Math.round(TT * (1 - k / steps)), tp = Math.round(TT * (1 - (k + 1) / steps));
          const A = ab(t), Ap = ab(tp);
          const lvl = Math.min(10, Math.round(10 * Math.sqrt(1 - A) ** 1.5));
          const xh = blur[lvl];                                         // oracle "posterior mean" prediction
          const eh = x.map((v, i) => (v - Math.sqrt(A) * xh[i]) / Math.sqrt(Math.max(1e-6, 1 - A)));   // implied ε̂
          x = xh.map((v, i) => Math.sqrt(Ap) * v + Math.sqrt(1 - Ap) * eh[i]);                         // DDIM (η = 0)
          xt = x; x0hat = xh; setT(tp); draw(); k++;
        }
        if (k < steps) anim = requestAnimationFrame(go);
      };
      anim = requestAnimationFrame(go);
    };
  })();

  /* ======================================================================
     Classifier-free guidance via annealed Langevin on a 3-Gaussian mixture
     ====================================================================== */
  (function cfg() {
    const MU = [[-1.6, -1], [1.6, -1], [0, 1.6]], SIG = .55, HUE = ["q", "k", "v"];
    let w = 1, cls = 0, pts = [], ctx, run = false, level = 0;
    const LV = Array.from({ length: 40 }, (_, i) => 2.5 * Math.pow(.04 / 2.5, i / 39));
    function score(x, y, s2, only) {
      let num = [0, 0], den = 0;
      MU.forEach((m, k) => {
        if (only != null && k !== only) return;
        const v = SIG * SIG + s2, dx = x - m[0], dy = y - m[1], p = Math.exp(-(dx * dx + dy * dy) / (2 * v));
        num[0] += p * -dx / v; num[1] += p * -dy / v; den += p;
      });
      return den < 1e-300 ? [-x, -y] : [num[0] / den, num[1] / den];
    }
    const r = T.rng(2);
    function start() { pts = Array.from({ length: 400 }, () => [r.normal() * 2.6, r.normal() * 2.6]); level = 0; run = true; }
    function stepAll() {
      if (level >= LV.length) { run = false; return; }
      const s2 = LV[level] ** 2, e = .12 * s2;
      for (let it = 0; it < 4; it++) pts.forEach(p => {
        const su = score(p[0], p[1], s2), sc = score(p[0], p[1], s2, cls);
        const g = [su[0] + w * (sc[0] - su[0]), su[1] + w * (sc[1] - su[1])];
        p[0] += e / 2 * g[0] + Math.sqrt(e) * r.normal(); p[1] += e / 2 * g[1] + Math.sqrt(e) * r.normal();
      });
      level++;
    }
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const sc = Math.min(c.W, c.H) / 8, X = x => c.W / 2 + x * sc, Y = y => c.H / 2 - y * sc;
      MU.forEach((m, k) => { const g = c.createRadialGradient(X(m[0]), Y(m[1]), 0, X(m[0]), Y(m[1]), SIG * sc * 2.2); g.addColorStop(0, T.rgba(HUE[k], .35)); g.addColorStop(1, T.rgba(HUE[k], 0)); c.fillStyle = g; c.beginPath(); c.arc(X(m[0]), Y(m[1]), SIG * sc * 2.2, 0, 7); c.fill(); });
      c.fillStyle = T.rgba(HUE[cls], .95);
      pts.forEach(p => { c.beginPath(); c.arc(X(p[0]), Y(p[1]), 2.2, 0, 7); c.fill(); });
      // diversity stat
      if (pts.length) {
        const mx = T.mean(pts.map(p => p[0])), my = T.mean(pts.map(p => p[1]));
        const sd = Math.sqrt(T.mean(pts.map(p => (p[0] - mx) ** 2 + (p[1] - my) ** 2)));
        const d = pts.map(p => Math.hypot(p[0] - MU[cls][0], p[1] - MU[cls][1]));
        c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono";
        c.fillText(`noise level σ = ${LV[Math.min(level, LV.length - 1)].toFixed(2)}   spread = ${sd.toFixed(2)}   mean dist to class centre = ${T.mean(d).toFixed(2)}`, 10, 16);
      }
    }
    T.fitCanvas($("cfgCanvas"), .5, c => { ctx = c; draw(); }, 330);
    T.slider("cfgW", v => { w = v; });
    T.tabs($("cfgC"), v => { cls = +v; });
    $("cfgRun").onclick = start;
    T.animate($("cfgCanvas"), () => { if (run) { stepAll(); draw(); } });
  })();

  /* ======================================================================
     Flow matching
     ====================================================================== */
  (function flow() {
    const n = 700, r = T.rng(8); let shape = "spiral", X0, X1, t = 0, playing = false, ctx;
    function sample(kind) {
      return Array.from({ length: n }, (_, i) => {
        const u = r();
        if (kind === "spiral") { const a = u * 3.5 * Math.PI, rr = .3 + u * 2.4; return [Math.cos(a) * rr + r.normal() * .08, Math.sin(a) * rr + r.normal() * .08]; }
        if (kind === "moons") { const top = i % 2, a = u * Math.PI; return top ? [Math.cos(a) * 1.6 - .8, Math.sin(a) * 1.6 - .3 + r.normal() * .1] : [.8 - Math.cos(a) * 1.6, -Math.sin(a) * 1.6 + .5 + r.normal() * .1]; }
        if (i % 5 === 0) return [r.normal() * .15, r.normal() * .15];
        const a = u * 2 * Math.PI; return [Math.cos(a) * 2.2 + r.normal() * .07, Math.sin(a) * 2.2 + r.normal() * .07];
      });
    }
    function init() {
      X0 = Array.from({ length: n }, () => [r.normal(), r.normal()]); X1 = sample(shape);
      // cheap approximate OT pairing: sort both by angle, then by radius bucket, for straighter, less-crossing paths
      const key = p => Math.atan2(p[1], p[0]);
      X0.sort((a, b) => key(a) - key(b)); X1.sort((a, b) => key(a) - key(b));
    }
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const sc = Math.min(c.W, c.H) / 7.5, X = x => c.W / 2 + x * sc, Y = y => c.H / 2 - y * sc;
      if ($("fmTrails").checked) {
        c.strokeStyle = "rgba(167,139,250,.07)";
        for (let i = 0; i < n; i += 2) { c.beginPath(); c.moveTo(X(X0[i][0]), Y(X0[i][1])); c.lineTo(X(X1[i][0]), Y(X1[i][1])); c.stroke(); }
      }
      for (let i = 0; i < n; i++) {
        const x = (1 - t) * X0[i][0] + t * X1[i][0], y = (1 - t) * X0[i][1] + t * X1[i][1];
        const col = T.lerp(0, 1, t);
        c.fillStyle = `rgba(${Math.round(T.lerp(251, 52, col))},${Math.round(T.lerp(113, 211, col))},${Math.round(T.lerp(133, 153, col))},.85)`;
        c.fillRect(X(x) - 1.4, Y(y) - 1.4, 2.8, 2.8);
      }
      c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono";
      c.fillText(`t = ${t.toFixed(2)}   x_t = (1−t)·x₀ + t·x₁   target velocity v = x₁ − x₀ (constant along each path)`, 10, 16);
    }
    init();
    T.fitCanvas($("fmCanvas"), .5, c => { ctx = c; draw(); }, 350);
    T.tabs($("fmShape"), v => { shape = v; init(); draw(); });
    $("fmTrails").onchange = draw;
    const sl = T.slider("fmT", v => { t = v; draw(); });
    $("fmPlay").onclick = () => { t = 0; playing = true; };
    T.animate($("fmCanvas"), dt => { if (!playing) return; t = Math.min(1, t + dt * .35); sl.value = t; $("fmT").nextElementSibling.textContent = t.toFixed(2); if (t >= 1) playing = false; draw(); });
  })();

  /* ======================================================================
     Latent diffusion pipeline
     ====================================================================== */
  (function ld() {
    const cv = $("ldCanvas"), img = toCanvas(scene(48), 48); let ctx;
    T.fitCanvas(cv, .26, c => (ctx = c), 230);
    T.animate(cv, (dt, now) => {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const W = c.W, H = c.H, y = H / 2, bw = W / 7.2;
      const nodes = [["“a cat on a rock at sunset”", "#f5a524"], ["Text encoder\n(T5 / CLIP / LLM)", "#f5a524"], ["Noise latent\n64×64×4", "#fb7185"], ["DiT denoiser\n× T steps", "#22d3ee"], ["Clean latent", "#34d399"], ["VAE decoder", "#a78bfa"], ["512×512 image", "#34d399"]];
      nodes.forEach(([l, col], i) => {
        const x = 8 + i * (bw + 4);
        T.roundRect(c, x, y - 34, bw - 6, 68, 9); c.fillStyle = col + "1e"; c.fill(); c.strokeStyle = col; c.stroke();
        c.fillStyle = "#e6ecf7"; c.font = `${Math.max(9, Math.min(11, bw / 11))}px Inter`; c.textAlign = "center";
        l.split("\n").forEach((s, k) => c.fillText(s, x + (bw - 6) / 2, y - 4 + k * 14));
        if (i < nodes.length - 1) { c.strokeStyle = c.fillStyle = "#5f6f8f"; T.arrow(c, x + bw - 6, y, x + bw - 2, y, 5); }
      });
      // denoising loop arrow + latent preview
      const xd = 8 + 3 * (bw + 4), p = (now * .5) % 1;
      c.strokeStyle = "#22d3ee"; c.beginPath(); c.arc(xd + (bw - 6) / 2, y - 46, 12, Math.PI * .2, Math.PI * 1.8 * (.3 + p * .7)); c.stroke();
      c.textAlign = "left"; c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("cross/joint attention to text", 8 + 1 * (bw + 4), y + 52);
      c.imageSmoothingEnabled = true;
      c.globalAlpha = .9; c.drawImage(img, 8 + 6 * (bw + 4) + 8, y + 38, 36, 36); c.globalAlpha = 1;
      c.textAlign = "left";
    });
  })();

  /* ======================================================================
     VQ + raster AR generation
     ====================================================================== */
  (function vq() {
    const r = T.rng(12), pts = Array.from({ length: 300 }, (_, i) => { const k = i % 5, a = k * 1.256; return [Math.cos(a) * 1.8 + r.normal() * .55, Math.sin(a) * 1.8 + r.normal() * .55]; });
    const G = 16, small = scene(G);
    let K = 16, codes = [], pal = [], grid = [], gstep = G * G, ctxA, ctxB, gen = false;
    function kmeans(data, k, dim) {
      let C = data.slice(0, k).map(p => p.slice());
      for (let it = 0; it < 12; it++) {
        const sum = C.map(() => new Array(dim).fill(0)), cnt = new Array(k).fill(0);
        data.forEach(p => { let b = 0, bd = 1e9; C.forEach((cc, j) => { const d = cc.reduce((s, v, q) => s + (v - p[q]) ** 2, 0); if (d < bd) { bd = d; b = j; } }); cnt[b]++; p.forEach((v, q) => (sum[b][q] += v)); });
        C = C.map((cc, j) => (cnt[j] ? sum[j].map(v => v / cnt[j]) : cc));
      }
      return C;
    }
    const nearest = (C, p) => { let b = 0, bd = 1e9; C.forEach((cc, j) => { const d = cc.reduce((s, v, q) => s + (v - p[q]) ** 2, 0); if (d < bd) { bd = d; b = j; } }); return b; };
    function rebuild() {
      const shuffled = pts.slice().sort(() => r() - .5);
      codes = kmeans(shuffled, Math.min(K, pts.length), 2);
      const pix = []; for (let i = 0; i < G * G; i++) pix.push([small[i * 3], small[i * 3 + 1], small[i * 3 + 2]]);
      const ps = pix.slice(); for (let i = ps.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [ps[i], ps[j]] = [ps[j], ps[i]]; }
      pal = kmeans(ps, Math.min(K, 64), 3);
      grid = pix.map(p => nearest(pal, p));
    }
    function draw() {
      if (ctxA) {
        const c = ctxA; c.clearRect(0, 0, c.W, c.H);
        const sc = Math.min(c.W, c.H) / 7, X = x => c.W / 2 + x * sc, Y = y => c.H / 2 - y * sc, step = 6;
        for (let py = 0; py < c.H; py += step) for (let px = 0; px < c.W; px += step) {
          const j = nearest(codes, [(px - c.W / 2) / sc, (c.H / 2 - py) / sc]);
          c.fillStyle = `hsla(${(j * 137) % 360},60%,45%,.18)`; c.fillRect(px, py, step, step);
        }
        pts.forEach(p => { const j = nearest(codes, p); c.fillStyle = `hsl(${(j * 137) % 360},70%,65%)`; c.fillRect(X(p[0]) - 1.5, Y(p[1]) - 1.5, 3, 3); });
        codes.forEach(cc => { c.save(); c.translate(X(cc[0]), Y(cc[1])); c.rotate(Math.PI / 4); c.fillStyle = "#fff"; c.fillRect(-4, -4, 8, 8); c.restore(); });
        c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.fillText(`${K} codes → ${Math.log2(K).toFixed(1)} bits per token`, 8, 14);
      }
      if (ctxB) {
        const c = ctxB; c.clearRect(0, 0, c.W, c.H);
        const s = Math.min(c.W, c.H - 20) / G;
        for (let i = 0; i < G * G; i++) {
          const y = Math.floor(i / G), x = i % G;
          if (i < gstep) { const p = pal[grid[i]]; c.fillStyle = `rgb(${p.map(v => Math.round(T.clamp(v, 0, 1) * 255))})`; }
          else c.fillStyle = "#0f1830";
          c.fillRect(x * s, 18 + y * s, s - 1, s - 1);
          if (i === gstep) { c.strokeStyle = "#f5a524"; c.lineWidth = 2; c.strokeRect(x * s, 18 + y * s, s - 1, s - 1); c.lineWidth = 1; }
        }
        c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.fillText(`token ${Math.min(gstep, G * G)} / ${G * G}  ${gstep < G * G ? "p(z_i | z_<i, text)" : "done → VQ decoder"}`, 0, 12);
      }
    }
    rebuild();
    T.fitCanvas($("vqCanvas"), .85, c => { ctxA = c; draw(); }, 290);
    T.fitCanvas($("vqGrid"), .85, c => { ctxB = c; draw(); }, 290);
    T.slider("vqK", v => { K = v; rebuild(); draw(); });
    $("vqGen").onclick = () => { gstep = 0; gen = true; };
    T.animate($("vqGrid"), dt => { if (!gen) return; gstep += 3; if (gstep >= G * G) { gstep = G * G; gen = false; } draw(); });
  })();

  /* ======================================================================
     Spectrogram (real FFT)
     ====================================================================== */
  (function spectro() {
    const SR = 8000, DUR = 2, NS = SR * DUR;
    function signal(kind) {
      const x = new Float32Array(NS), r = T.rng(4);
      for (let i = 0; i < NS; i++) {
        const t = i / SR; let v = 0;
        if (kind === "chirp") { const f0 = 100, f1 = 3200; v = .6 * Math.sin(2 * Math.PI * (f0 * t + (f1 - f0) * t * t / (2 * DUR))); }
        else if (kind === "chord") { const notes = [261.6, 329.6, 392, 523.3], k = Math.min(3, Math.floor(t / .5)), tt = t - k * .5, f = notes[k]; for (let h = 1; h <= 5; h++) v += Math.sin(2 * Math.PI * f * h * t) / (h * 1.6); v *= Math.exp(-tt * 3) * .5; }
        else if (kind === "vowel") { const F = t < 1 ? [700, 1220, 2600] : [300, 2300, 3000], f0 = 120 + 15 * Math.sin(t * 3); for (let h = 1; h * f0 < 3900; h++) { const fh = h * f0; let a = 0; F.forEach(fm => (a += 1 / (1 + ((fh - fm) / 90) ** 2))); v += a * Math.sin(2 * Math.PI * fh * t + h); } v *= .12; }
        else { const b = t % .5, kick = b < .15 ? Math.sin(2 * Math.PI * (50 + 120 * Math.exp(-b * 30)) * b) * Math.exp(-b * 18) : 0; const hb = (t + .25) % .5, hat = hb < .05 ? (r() * 2 - 1) * Math.exp(-hb * 80) * .5 : 0; v = kick * .9 + hat; }
        x[i] = v;
      }
      return x;
    }
    function fft(re, im) {
      const n = re.length;
      for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
      for (let len = 2; len <= n; len <<= 1) {
        const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
        for (let i = 0; i < n; i += len) { let cr = 1, ci = 0; for (let k = 0; k < len / 2; k++) { const a = i + k, b = a + len / 2, tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr; } }
      }
    }
    let kind = "chirp", win = 512, mel = true, x = signal(kind), wctx, sctx;
    const hz2mel = f => 2595 * Math.log10(1 + f / 700), mel2hz = m => 700 * (10 ** (m / 2595) - 1);
    function draw() {
      if (wctx) {
        const c = wctx; c.clearRect(0, 0, c.W, c.H); c.strokeStyle = "#22d3ee"; c.beginPath();
        for (let px = 0; px < c.W; px++) { const i0 = Math.floor(px / c.W * NS), i1 = Math.floor((px + 1) / c.W * NS); let mn = 1, mx = -1; for (let i = i0; i < i1; i++) { mn = Math.min(mn, x[i]); mx = Math.max(mx, x[i]); } c.moveTo(px, c.H / 2 - mx * c.H / 2.2); c.lineTo(px, c.H / 2 - mn * c.H / 2.2); }
        c.stroke(); c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("waveform (8 kHz, 2 s)", 4, 12);
      }
      if (!sctx) return;
      const hop = win / 4, frames = Math.floor((NS - win) / hop), bins = win / 2, spec = [];
      const hann = Array.from({ length: win }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (win - 1)));
      let mx = -1e9;
      for (let f = 0; f < frames; f++) {
        const re = new Float32Array(win), im = new Float32Array(win);
        for (let i = 0; i < win; i++) re[i] = x[f * hop + i] * hann[i];
        fft(re, im);
        const col = new Float32Array(bins);
        for (let k = 0; k < bins; k++) { col[k] = 10 * Math.log10(re[k] * re[k] + im[k] * im[k] + 1e-10); mx = Math.max(mx, col[k]); }
        spec.push(col);
      }
      const c = sctx; c.clearRect(0, 0, c.W, c.H);
      const rows = Math.floor(c.H - 14), cw = c.W / frames, img = c.createImageData(Math.ceil(c.W), rows);
      const mmax = hz2mel(SR / 2);
      for (let y = 0; y < rows; y++) {
        const frac = 1 - y / rows, hz = mel ? mel2hz(frac * mmax) : frac * SR / 2, k = Math.min(bins - 1, Math.floor(hz / (SR / 2) * bins));
        for (let px = 0; px < img.width; px++) {
          const f = Math.min(frames - 1, Math.floor(px / cw)), v = T.clamp((spec[f][k] - (mx - 80)) / 80, 0, 1), col = T.viridisArr(v), o = (y * img.width + px) * 4;
          img.data[o] = col[0]; img.data[o + 1] = col[1]; img.data[o + 2] = col[2]; img.data[o + 3] = 255;
        }
      }
      c.putImageData(img, 0, 14);
      c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono";
      c.fillText(`${mel ? "log-mel" : "linear-frequency"} spectrogram · window ${win} (${(win / SR * 1000).toFixed(0)} ms) · hop ${hop} · ${frames} frames × ${bins} bins`, 4, 10);
    }
    T.fitCanvas($("spWave"), .1, c => { wctx = c; draw(); }, 90);
    T.fitCanvas($("spSpec"), .3, c => { sctx = c; draw(); }, 250);
    T.tabs($("spSig"), v => { kind = v; x = signal(v); draw(); });
    T.slider("spWin", v => { win = 2 ** v; draw(); }, v => 2 ** v);
    $("spMel").onchange = e => { mel = e.target.checked; draw(); };
    $("spPlay").onclick = () => {
      try { const ac = new (window.AudioContext || window.webkitAudioContext)(); const b = ac.createBuffer(1, NS, SR); b.copyToChannel(x, 0); const s = ac.createBufferSource(); s.buffer = b; s.connect(ac.destination); s.start(); } catch (e) { /* audio unavailable */ }
    };
  })();

  /* ======================================================================
     RVQ
     ====================================================================== */
  (function rvq() {
    const r = T.rng(21), books = Array.from({ length: 6 }, (_, k) => Array.from({ length: 8 }, () => [r.normal() * 1.3 * .42 ** k, r.normal() * 1.3 * .42 ** k]));
    let K = 1, z = [1.3, .8], ctx;
    function run() {
      let res = z.slice(), approx = [0, 0]; const path = [[0, 0]], norms = [Math.hypot(...res)], chosen = [];
      for (let k = 0; k < K; k++) {
        let b = 0, bd = 1e9; books[k].forEach((q, j) => { const d = (q[0] - res[0]) ** 2 + (q[1] - res[1]) ** 2; if (d < bd) { bd = d; b = j; } });
        const q = books[k][b]; chosen.push(b); approx = [approx[0] + q[0], approx[1] + q[1]]; res = [res[0] - q[0], res[1] - q[1]];
        path.push(approx.slice()); norms.push(Math.hypot(...res));
      }
      return { path, norms, chosen };
    }
    function draw() {
      const { path, norms, chosen } = run();
      const c = ctx;
      if (c) {
        c.clearRect(0, 0, c.W, c.H); const sc = Math.min(c.W, c.H) / 5, X = x => c.W / 2 + x * sc, Y = y => c.H / 2 - y * sc;
        c.strokeStyle = "#16213a"; c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(c.W, Y(0)); c.moveTo(X(0), 0); c.lineTo(X(0), c.H); c.stroke();
        const hs = ["q", "k", "v", "o", "r", "b"];
        for (let k = 0; k < K; k++) {
          const base = path[k];
          books[k].forEach(q => { c.fillStyle = T.rgba(hs[k], .35); c.beginPath(); c.arc(X(base[0] + q[0]), Y(base[1] + q[1]), 3, 0, 7); c.fill(); });
          c.strokeStyle = c.fillStyle = T.rgba(hs[k], 1); c.lineWidth = 2; T.arrow(c, X(path[k][0]), Y(path[k][1]), X(path[k + 1][0]), Y(path[k + 1][1]), 8); c.lineWidth = 1;
        }
        c.fillStyle = "#fff"; c.beginPath(); c.arc(X(z[0]), Y(z[1]), 6, 0, 7); c.fill();
        c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.fillText("● target z", X(z[0]) + 9, Y(z[1]) - 6);
        c.fillText(`codes = [${chosen.join(", ")}]`, 8, 14);
      }
      T.bars($("rvqBars"), norms.map((v, k) => ({ label: k ? `after CB${k}` : "‖z‖", value: v, text: v.toFixed(3), hue: k ? "o" : "b" })), { max: norms[0] });
      $("rvqBit").textContent = (K * 10 * 75 / 1000).toFixed(2) + " kbps";
    }
    T.fitCanvas($("rvqCanvas"), .85, c => { ctx = c; draw(); }, 310);
    T.slider("rvqK", v => { K = v; draw(); });
    $("rvqNew").onclick = () => { z = [(Math.random() * 2 - 1) * 1.8, (Math.random() * 2 - 1) * 1.8]; draw(); };
  })();

  /* ======================================================================
     MusicGen delay pattern
     ====================================================================== */
  (function delay() {
    const K = 4, TT = 10; let mode = "delay", s = 99, ctx, timer;
    const total = () => (mode === "flat" ? K * TT : mode === "parallel" ? TT : TT + K - 1);
    const stepOf = (k, t) => (mode === "flat" ? t * K + k : mode === "parallel" ? t : t + k);
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const lab = 60, cw = (c.W - lab - 10) / TT, ch = Math.min(30, (c.H - 50) / K);
      for (let k = 0; k < K; k++) {
        c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText("CB " + (k + 1), 6, 30 + k * ch + ch / 2 + 4);
        for (let t = 0; t < TT; t++) {
          const st = stepOf(k, t), done = st < s, now = st === s;
          c.fillStyle = now ? "#f5a524" : done ? T.rgba(["q", "k", "v", "o"][k], .65) : "#111a2c";
          c.fillRect(lab + t * cw, 30 + k * ch, cw - 3, ch - 3);
          c.fillStyle = done || now ? "#0b1222" : "#5f6f8f"; c.font = "10px JetBrains Mono"; c.textAlign = "center";
          c.fillText(st, lab + t * cw + cw / 2, 30 + k * ch + ch / 2 + 3); c.textAlign = "left";
        }
      }
      c.fillStyle = "#93a3c0"; c.fillText("audio frame (time) →          numbers = decoding step at which each code is produced", lab, 16);
      c.fillStyle = "#e6ecf7"; c.fillText(`total decoding steps: ${total()}`, lab, c.H - 6);
      $("dlyNote").innerHTML = {
        flat: "<b>Flattened:</b> interleave all K codebooks into one long sequence. This is exact AR factorization but K× more steps (4 × 10 = 40).",
        parallel: "<b>Parallel:</b> predict all K codes of a frame at once. Fastest, but it ignores dependencies between codebooks within a frame, which hurts quality.",
        delay: "<b>Delay pattern</b> (MusicGen): codebook k is shifted by k steps. Each step still predicts K codes in parallel, but codebook k for frame t is produced after codebook k−1 of the same frame. Nearly the quality of flattening at roughly the speed of parallel (T + K − 1 steps).",
      }[mode];
    }
    T.fitCanvas($("dlyCanvas"), .26, c => { ctx = c; draw(); }, 210);
    T.tabs($("dlyPick"), v => { mode = v; s = 99; draw(); });
    $("dlyPlay").onclick = () => { clearInterval(timer); s = 0; draw(); timer = setInterval(() => { s++; draw(); if (s >= total()) clearInterval(timer); }, mode === "flat" ? 120 : 380); };
  })();

  /* ======================================================================
     Video tokens
     ====================================================================== */
  (function video() {
    let sec = 5, fps = 24, res = 720, ctx, phase = 0;
    const RES = { 480: [854, 480], 720: [1280, 720], 1080: [1920, 1080] };
    function stats() {
      const [W, H] = RES[res], F = sec * fps, Tl = 1 + Math.floor((F - 1) / 4), hl = Math.ceil(H / 8), wl = Math.ceil(W / 8);
      const tok = Tl * Math.ceil(hl / 2) * Math.ceil(wl / 2);
      $("vdStats").innerHTML = [["frames", F], ["pixels", T.fmtBig(F * W * H * 3)], ["latent", `${Tl}×${hl}×${wl}×16`], ["tokens (1×2×2)", T.fmtBig(tok)], ["attention pairs / layer", T.fmtBig(tok * tok)], ["compression", Math.round((F * W * H * 3) / (Tl * hl * wl * 16)) + "×"]]
        .map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
    }
    T.fitCanvas($("vdCanvas"), .38, c => (ctx = c), 300);
    T.animate($("vdCanvas"), (dt, now) => {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const W = c.W, H = c.H; phase = now;
      // frames stack
      const nf = 8, fw = W * .16, fh = fw * .56;
      for (let i = nf - 1; i >= 0; i--) {
        const x = 20 + i * 10, y = 40 + i * 8;
        c.fillStyle = `hsl(${200 + i * 8},50%,${20 + i * 3}%)`; c.fillRect(x, y, fw, fh); c.strokeStyle = "#2d3e63"; c.strokeRect(x, y, fw, fh);
        const bx = x + fw * (.2 + .6 * ((Math.sin(now + i * .3) + 1) / 2)); c.fillStyle = "#f5a524"; c.beginPath(); c.arc(bx, y + fh * .6, fh * .12, 0, 7); c.fill();
      }
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.textAlign = "left"; c.fillText(`${sec * fps} frames`, 20, 28);
      c.strokeStyle = c.fillStyle = "#a78bfa"; T.arrow(c, 40 + fw + nf * 10, H * .4, W * .42, H * .4); c.fillText("3D VAE", 50 + fw + nf * 10, H * .4 - 8);
      // latent cube
      const cx0 = W * .45, cy0 = H * .25, s = Math.min(W * .16, H * .45), d = s * .45;
      c.strokeStyle = "#34d399"; c.fillStyle = "rgba(52,211,153,.08)";
      c.beginPath(); c.rect(cx0, cy0 + d, s, s); c.fill(); c.stroke();
      c.beginPath(); c.moveTo(cx0, cy0 + d); c.lineTo(cx0 + d, cy0); c.lineTo(cx0 + d + s, cy0); c.lineTo(cx0 + s, cy0 + d); c.closePath(); c.fill(); c.stroke();
      c.beginPath(); c.moveTo(cx0 + s, cy0 + d); c.lineTo(cx0 + s + d, cy0); c.lineTo(cx0 + s + d, cy0 + s); c.lineTo(cx0 + s, cy0 + s + d); c.closePath(); c.fill(); c.stroke();
      for (let k = 1; k < 6; k++) { c.strokeStyle = "rgba(52,211,153,.3)"; c.beginPath(); c.moveTo(cx0 + k * s / 6, cy0 + d); c.lineTo(cx0 + k * s / 6, cy0 + d + s); c.moveTo(cx0, cy0 + d + k * s / 6); c.lineTo(cx0 + s, cy0 + d + k * s / 6); c.stroke(); }
      c.fillStyle = "#34d399"; c.fillText("latent T'×H'×W'", cx0, cy0 + d + s + 18);
      // tubelets to tokens
      c.strokeStyle = c.fillStyle = "#22d3ee"; T.arrow(c, cx0 + s + d + 10, H * .4, W * .76, H * .4); c.fillText("1×2×2 patches", cx0 + s + d + 12, H * .4 - 8);
      const tx = W * .78, n = 48, cs = Math.min(12, (W - tx - 10) / 8);
      for (let i = 0; i < n; i++) { const p = ((now * 8 + i) % n) / n; c.fillStyle = T.rgba(["q", "k", "v", "o"][i % 4], .3 + .6 * p); c.fillRect(tx + (i % 8) * (cs + 1), 40 + Math.floor(i / 8) * (cs + 1), cs, cs); }
      c.fillStyle = "#93a3c0"; c.fillText("token sequence", tx, 28);
    });
    T.slider("vdS", v => { sec = v; stats(); }); T.slider("vdF", v => { fps = v; stats(); });
    T.tabs($("vdR"), v => { res = +v; stats(); });
  })();

  /* ======================================================================
     Video attention patterns
     ====================================================================== */
  (function vattn() {
    let mode = "full", ctx; const F = 4, G = 6, q = { f: 1, y: 2, x: 3 };
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const fw = (c.W - 40) / F, s = Math.min(fw / (G + 1), (c.H - 40) / G);
      let seen = 0;
      for (let f = 0; f < F; f++) for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
        const isQ = f === q.f && y === q.y && x === q.x;
        let vis = mode === "full" || (mode === "spatial" && f === q.f) || (mode === "temporal" && y === q.y && x === q.x) || (mode === "window" && Math.abs(f - q.f) <= 1 && Math.abs(y - q.y) <= 1 && Math.abs(x - q.x) <= 1);
        if (vis) seen++;
        c.fillStyle = isQ ? "#f5a524" : vis ? T.rgba("k", .6) : "#111a2c";
        c.fillRect(20 + f * fw + x * s, 26 + y * s, s - 2, s - 2);
      }
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono";
      for (let f = 0; f < F; f++) c.fillText("latent frame " + f, 20 + f * fw, 16);
      const tot = F * G * G;
      $("vaNote").innerHTML = {
        full: `<b>Full 3D attention:</b> the query (amber) sees all ${tot} tokens. This gives the best consistency and costs O((T·H·W)²). Used by most modern video DiTs.`,
        spatial: `<b>Spatial attention:</b> only its own frame (${seen} tokens). It's cheap, but alone it can't model motion.`,
        temporal: `<b>Temporal attention:</b> the same spatial location across time (${seen} tokens). Interleaving spatial and temporal layers (factorized attention, as in early video models) gives cost O(THW·(HW+T)).`,
        window: `<b>3D window attention:</b> a local spacetime neighbourhood (${seen} tokens), shifted between layers so information propagates.`,
      }[mode];
    }
    T.fitCanvas($("vaCanvas"), .3, c => { ctx = c; draw(); }, 250);
    T.tabs($("vaPick"), v => { mode = v; draw(); });
  })();

  /* ======================================================================
     PagedAttention simulation
     ====================================================================== */
  (function paged() {
    const NB = 40, BS = 4, MAXB = 8, COLORS = ["#f5a524", "#22d3ee", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#facc15", "#f472b6", "#2dd4bf"];
    let mode = "paged", mem, reqs, waiting, nextId, ctx, timer = null, rnd;
    function reset() {
      rnd = T.rng(5); mem = new Array(NB).fill(null); reqs = []; waiting = []; nextId = 0;
      for (let i = 0; i < 5; i++) addReq();
    }
    function addReq() { waiting.push({ id: nextId++, len: 0, target: 6 + Math.floor(rnd() * 24), blocks: [] }); admit(); }
    function admit() {
      for (let w = 0; w < waiting.length; w++) {
        const r = waiting[w];
        if (mode === "naive") {
          // need MAXB contiguous free blocks reserved up-front
          let start = -1; for (let i = 0; i + MAXB <= NB; i++) if (mem.slice(i, i + MAXB).every(x => x === null)) { start = i; break; }
          if (start < 0) continue;
          for (let i = 0; i < MAXB; i++) { mem[start + i] = r.id; r.blocks.push(start + i); }
        } else {
          const free = mem.map((x, i) => (x === null ? i : -1)).filter(i => i >= 0);
          if (!free.length) continue;
          const b = free[Math.floor(rnd() * free.length)]; mem[b] = r.id; r.blocks.push(b);
        }
        reqs.push(r); waiting.splice(w, 1); w--;
      }
    }
    function step() {
      reqs.forEach(r => {
        if (r.len >= r.target) return;
        if (mode === "paged" && r.len > 0 && r.len % BS === 0) {
          const free = mem.map((x, i) => (x === null ? i : -1)).filter(i => i >= 0);
          if (!free.length) return;              // would preempt in real vLLM
          const b = free[Math.floor(rnd() * free.length)]; mem[b] = r.id; r.blocks.push(b);
        }
        if (mode === "naive" && r.len >= MAXB * BS) return;
        r.len++;
      });
      reqs.filter(r => r.len >= r.target).forEach(r => r.blocks.forEach(b => (mem[b] = null)));
      reqs = reqs.filter(r => r.len < r.target);
      if (rnd() < .25) waiting.push({ id: nextId++, len: 0, target: 6 + Math.floor(rnd() * 24), blocks: [] });
      admit();
    }
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const cols = 10, gw = c.W * .58, s = Math.min(gw / cols, (c.H - 30) / (NB / cols));
      const fill = {}; reqs.forEach(r => r.blocks.forEach((b, k) => (fill[b] = T.clamp(r.len - k * BS, 0, BS))));
      for (let b = 0; b < NB; b++) {
        const x = (b % cols) * s, y = 22 + Math.floor(b / cols) * s, owner = mem[b];
        c.fillStyle = "#0f1830"; c.fillRect(x, y, s - 3, s - 3);
        if (owner !== null) {
          const col = COLORS[owner % COLORS.length];
          c.fillStyle = col + "33"; c.fillRect(x, y, s - 3, s - 3);
          const f = fill[b] || 0; c.fillStyle = col; for (let k = 0; k < f; k++) c.fillRect(x + 3, y + 3 + k * (s - 9) / BS, s - 9, (s - 9) / BS - 2);
          c.strokeStyle = col; c.strokeRect(x, y, s - 3, s - 3);
        }
        c.fillStyle = "#5f6f8f"; c.font = "9px JetBrains Mono"; c.fillText(b, x + 2, y + 10);
      }
      c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText(`GPU KV memory: ${NB} physical blocks × ${BS} tokens`, 0, 12);
      const tx = gw + 20; c.fillText("block tables (logical → physical)", tx, 12);
      reqs.slice(0, 10).forEach((r, i) => {
        c.fillStyle = COLORS[r.id % COLORS.length]; c.fillText(`req ${r.id} [${r.len}/${r.target}]: ${mode === "paged" ? r.blocks.join(",") : r.blocks[0] + "…" + r.blocks[r.blocks.length - 1] + " (reserved)"}`, tx, 32 + i * 17);
      });
      c.fillStyle = "#fb7185"; c.fillText(`waiting: ${waiting.length}`, tx, c.H - 8);
      const used = reqs.reduce((a, r) => a + r.len, 0), alloc = mem.filter(x => x !== null).length * BS;
      $("pgStats").innerHTML = [["running", reqs.length], ["waiting", waiting.length], ["tokens stored", used], ["slots allocated", alloc], ["wasted", alloc ? (100 * (alloc - used) / alloc).toFixed(0) + "%" : "0%"]]
        .map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
    }
    reset();
    T.fitCanvas($("pgCanvas"), .4, c => { ctx = c; draw(); }, 330);
    $("pgStep").onclick = () => { step(); draw(); };
    $("pgAdd").onclick = () => { addReq(); draw(); };
    $("pgReset").onclick = () => { reset(); draw(); };
    $("pgAuto").onclick = () => { if (timer) { clearInterval(timer); timer = null; $("pgAuto").textContent = "▶ Auto"; } else { timer = setInterval(() => { step(); draw(); }, 350); $("pgAuto").textContent = "⏸ Pause"; } };
    T.tabs($("pgMode"), v => { mode = v; reset(); draw(); });
  })();

  /* ======================================================================
     Continuous batching
     ====================================================================== */
  (function cbatch() {
    const r = T.rng(31), lens = Array.from({ length: 14 }, () => 3 + Math.floor(r() * 18)), SL = 4;
    function schedule(continuous) {
      const out = [], slotFree = new Array(SL).fill(0); let t = 0, q = 0;
      if (continuous) {
        while (q < lens.length) { let s = slotFree.indexOf(Math.min(...slotFree)); out.push({ id: q, slot: s, start: slotFree[s], end: slotFree[s] + lens[q] }); slotFree[s] += lens[q]; q++; }
      } else {
        while (q < lens.length) { const batch = lens.slice(q, q + SL); batch.forEach((L, k) => out.push({ id: q + k, slot: k, start: t, end: t + L })); t += Math.max(...batch); q += SL; }
      }
      return out;
    }
    const A = schedule(false), B = schedule(true), endA = Math.max(...A.map(x => x.end)), endB = Math.max(...B.map(x => x.end)), work = lens.reduce((a, b) => a + b, 0);
    let ctx, cur = 1e9, playing = false;
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const maxT = endA, X = t => 90 + (t / maxT) * (c.W - 100), rowH = Math.min(22, (c.H - 60) / (2 * SL + 1));
      [[A, "static", 18], [B, "continuous", 30 + SL * rowH + 10]].forEach(([S, name, y0]) => {
        c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono"; c.fillText(name, 4, y0 + (SL * rowH) / 2);
        for (let s = 0; s < SL; s++) { c.fillStyle = "#0f1830"; c.fillRect(X(0), y0 + s * rowH, X(maxT) - X(0), rowH - 3); }
        S.forEach(j => {
          if (j.start > cur) return;
          const e = Math.min(j.end, cur);
          c.fillStyle = `hsla(${(j.id * 47) % 360},65%,55%,.85)`; c.fillRect(X(j.start), y0 + j.slot * rowH, X(e) - X(j.start) - 1, rowH - 3);
          if (X(e) - X(j.start) > 18) { c.fillStyle = "#0b1222"; c.fillText("r" + j.id, X(j.start) + 3, y0 + j.slot * rowH + rowH - 8); }
        });
      });
      if (cur < maxT) { c.strokeStyle = "#f5a524"; c.beginPath(); c.moveTo(X(cur), 10); c.lineTo(X(cur), c.H - 20); c.stroke(); }
      c.fillStyle = "#93a3c0"; c.fillText("decode iterations →", X(0), c.H - 4);
    }
    T.fitCanvas($("cbCanvas"), .36, c => { ctx = c; draw(); }, 290);
    $("cbNote").innerHTML = `Same 14 requests on 4 slots. Static batching finishes in <b>${endA}</b> iterations (${(100 * work / (endA * SL)).toFixed(0)}% slot utilization). Continuous batching finishes in <b>${endB}</b> (${(100 * work / (endB * SL)).toFixed(0)}%). Short requests no longer wait for long ones, which is why vLLM, TGI, TensorRT-LLM and SGLang all do this.`;
    $("cbPlay").onclick = () => { cur = 0; playing = true; };
    T.animate($("cbCanvas"), dt => { if (!playing) return; cur += dt * 14; if (cur >= endA) { cur = 1e9; playing = false; } draw(); });
  })();
})();
