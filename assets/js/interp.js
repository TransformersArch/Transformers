/* Interpretability page: superposition toy model + SAE trained live, logit lens toy, patching walkthrough */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0", text: "#e6ecf7" };
  const FC = ["#f5a524", "#22d3ee", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#facc15", "#f472b6"];

  /* ---------- superposition toy model (Elhage et al., 2022) ----------
     x ∈ R^n sparse, h = W x ∈ R^m (m=2), x̂ = ReLU(Wᵀ h + b). Loss = Σ_i I_i (x_i − x̂_i)², I_i = decay^i. */
  function toy() {
    const cv = $("supCanvas"); if (!cv) return;
    const m = 2; let n = 5, S = .9, decay = .9, W, b, mW, vW, mb, vb, step = 0, running = false, r = T.rng(1), lossEMA = null;
    function init() {
      r = T.rng(1 + Math.floor(Math.random() * 1e4));
      W = Array.from({ length: m }, () => Array.from({ length: n }, () => .3 * r.normal())); b = new Array(n).fill(0);
      mW = W.map(row => row.map(() => 0)); vW = W.map(row => row.map(() => 0)); mb = b.map(() => 0); vb = b.map(() => 0); step = 0; lossEMA = null;
    }
    function trainStep(B = 256, lr = .01) {
      const gW = W.map(row => row.map(() => 0)), gb = b.map(() => 0); let L = 0;
      for (let s = 0; s < B; s++) {
        const x = Array.from({ length: n }, () => (r() < 1 - S ? r() : 0));
        const h = [0, 1].map(j => W[j].reduce((a, w, i) => a + w * x[i], 0));
        for (let i = 0; i < n; i++) {
          const pre = W[0][i] * h[0] + W[1][i] * h[1] + b[i], y = Math.max(0, pre), I = Math.pow(decay, i), e = y - x[i];
          L += I * e * e;
          if (pre > 0) {
            const g = 2 * I * e / B; gb[i] += g;
            // d/dW[j][i] via the decoder path, and via h (encoder path) for every k
            for (let j = 0; j < m; j++) { gW[j][i] += g * h[j]; for (let k = 0; k < n; k++) gW[j][k] += g * W[j][i] * x[k]; }
          }
        }
      }
      step++; const b1 = .9, b2 = .999, c1 = 1 - b1 ** step, c2 = 1 - b2 ** step;
      for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { mW[j][i] = b1 * mW[j][i] + (1 - b1) * gW[j][i]; vW[j][i] = b2 * vW[j][i] + (1 - b2) * gW[j][i] ** 2; W[j][i] -= lr * (mW[j][i] / c1) / (Math.sqrt(vW[j][i] / c2) + 1e-8); }
      for (let i = 0; i < n; i++) { mb[i] = b1 * mb[i] + (1 - b1) * gb[i]; vb[i] = b2 * vb[i] + (1 - b2) * gb[i] ** 2; b[i] -= lr * (mb[i] / c1) / (Math.sqrt(vb[i] / c2) + 1e-8); }
      L /= B; lossEMA = lossEMA == null ? L : .95 * lossEMA + .05 * L;
    }
    const draw = ctx => {
      const { W: Wd, H } = ctx; ctx.clearRect(0, 0, Wd, H);
      const cx = Math.min(Wd * .3, H / 2 + 10), cy = H / 2, R = Math.min(cx, cy) - 26;
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
      const mx = Math.max(1, ...W[0].map((_, i) => Math.hypot(W[0][i], W[1][i])));
      for (let i = 0; i < n; i++) {
        const x = cx + R * W[0][i] / mx, y = cy - R * W[1][i] / mx;
        ctx.strokeStyle = FC[i % 8]; ctx.lineWidth = 3; T.arrow(ctx, cx, cy, x, y, 9);
        ctx.fillStyle = FC[i % 8]; ctx.font = "bold 12px JetBrains Mono"; ctx.fillText(`f${i + 1}`, x + (x > cx ? 6 : -22), y + (y > cy ? 14 : -6));
      }
      ctx.lineWidth = 1;
      // right panel: WᵀW gram matrix + norms
      const ox = cx + R + 50, cell = Math.min(30, (Wd - ox - 70) / n);
      ctx.fillStyle = C.muted; ctx.font = "11px JetBrains Mono"; ctx.fillText("WᵀW (feature interference)", ox, 18);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const g = W[0][i] * W[0][j] + W[1][i] * W[1][j];
        ctx.fillStyle = T.cellColor(g, 1, g >= 0 ? "k" : "r"); ctx.fillRect(ox + j * cell, 28 + i * cell, cell - 2, cell - 2);
      }
      ctx.fillStyle = C.muted; ctx.fillText("‖Wᵢ‖ (is feature i represented?)", ox, 46 + n * cell);
      for (let i = 0; i < n; i++) { const nn = Math.hypot(W[0][i], W[1][i]); ctx.fillStyle = FC[i % 8]; ctx.fillRect(ox, 56 + n * cell + i * 14, Math.min(Wd - ox - 60, 120 * nn), 10); ctx.fillStyle = C.dim; ctx.fillText(nn.toFixed(2), ox + Math.min(Wd - ox - 60, 120 * nn) + 6, 65 + n * cell + i * 14); }
      const rep = W[0].filter((_, i) => Math.hypot(W[0][i], W[1][i]) > .5).length;
      $("supStats").innerHTML = `step <b>${step}</b> · loss ${lossEMA == null ? "—" : lossEMA.toExponential(2)} · features represented: <b>${rep}</b> of ${n} in <b>2</b> dimensions ${rep > 2 ? `→ <b class="o">superposition</b>` : ""}`;
    };
    init();
    const redraw = T.fitCanvas(cv, .5, draw, 380);
    T.animate(cv, () => { if (!running) return; for (let k = 0; k < 6; k++) trainStep(); redraw(); });
    $("supRun").onclick = () => { running = !running; $("supRun").textContent = running ? "⏸ Pause" : "▶ Train"; $("supRun").classList.toggle("active", running); };
    $("supReset").onclick = () => { init(); redraw(); };
    T.slider("supS", v => { S = v; }, v => v.toFixed(3));
    T.slider("supN", v => { n = v; init(); redraw(); });
    T.slider("supDecay", v => { decay = v; }, v => v.toFixed(2));
    toy.sample = () => { const x = Array.from({ length: n }, () => (r() < 1 - S ? r() : 0)); return { x, h: [0, 1].map(j => W[j].reduce((a, w, i) => a + w * x[i], 0)) }; };
    toy.W = () => W; toy.n = () => n;
  }

  /* ---------- sparse autoencoder on the toy model's 2-D activations ---------- */
  function sae() {
    const cv = $("saeCanvas"); if (!cv || !toy.sample) return;
    let k = 6, lam = .05, Wd, We, be, bd, step = 0, running = false, r = T.rng(5), mse = 0, l0 = 0;
    const opt = {};
    function init() {
      Wd = Array.from({ length: k }, () => { const a = r() * 6.283; return [Math.cos(a), Math.sin(a)]; });  // decoder columns (unit norm)
      We = Wd.map(d => d.slice()); be = new Array(k).fill(0); bd = [0, 0]; step = 0;
      ["Wd", "We", "be"].forEach(n => (opt[n] = { m: null, v: null }));
    }
    function adam(name, P, G, lr) {
      const o = opt[name], flat = P.flat ? P.flat() : P; if (!o.m) { o.m = new Float64Array(flat.length); o.v = new Float64Array(flat.length); }
      const g = G.flat ? G.flat() : G, c1 = 1 - .9 ** step, c2 = 1 - .999 ** step; let idx = 0;
      const upd = (arr, i) => { const gi = g[idx]; o.m[idx] = .9 * o.m[idx] + .1 * gi; o.v[idx] = .999 * o.v[idx] + .001 * gi * gi; arr[i] -= lr * (o.m[idx] / c1) / (Math.sqrt(o.v[idx] / c2) + 1e-8); idx++; };
      if (Array.isArray(P[0])) P.forEach(row => row.forEach((_, i) => upd(row, i))); else P.forEach((_, i) => upd(P, i));
    }
    function trainStep(B = 128, lr = .01) {
      step++;
      const gWd = Wd.map(() => [0, 0]), gWe = We.map(() => [0, 0]), gbe = new Array(k).fill(0); let L = 0, nz = 0;
      for (let s = 0; s < B; s++) {
        const { h } = toy.sample(); if (!h[0] && !h[1]) continue;
        const xc = [h[0] - bd[0], h[1] - bd[1]];
        const pre = We.map((w, j) => w[0] * xc[0] + w[1] * xc[1] + be[j]), f = pre.map(p => Math.max(0, p));
        const rec = [bd[0], bd[1]]; f.forEach((a, j) => { rec[0] += a * Wd[j][0]; rec[1] += a * Wd[j][1]; });
        const e = [rec[0] - h[0], rec[1] - h[1]]; L += e[0] ** 2 + e[1] ** 2; nz += f.filter(a => a > 0).length;
        f.forEach((a, j) => {
          gWd[j][0] += 2 * e[0] * a / B; gWd[j][1] += 2 * e[1] * a / B;
          if (pre[j] > 0) { const df = (2 * (e[0] * Wd[j][0] + e[1] * Wd[j][1]) + lam) / B; gbe[j] += df; gWe[j][0] += df * xc[0]; gWe[j][1] += df * xc[1]; }
        });
      }
      adam("Wd", Wd, gWd, lr); adam("We", We, gWe, lr); adam("be", be, gbe, lr);
      Wd.forEach(d => { const nn = Math.hypot(d[0], d[1]) || 1; d[0] /= nn; d[1] /= nn; }); // unit-norm decoder (standard SAE constraint)
      mse = .9 * mse + .1 * L / B; l0 = .9 * l0 + .1 * nz / B;
    }
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 24;
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.stroke();
      // activation cloud
      for (let s = 0; s < 400; s++) { const { h } = toy.sample(); ctx.fillStyle = "rgba(147,163,192,.35)"; ctx.fillRect(cx + R * .55 * h[0] - 1, cy - R * .55 * h[1] - 1, 2, 2); }
      // true feature directions (dashed)
      const TW = toy.W(); for (let i = 0; i < toy.n(); i++) { const nn = Math.hypot(TW[0][i], TW[1][i]); if (nn < .3) continue; ctx.setLineDash([4, 4]); ctx.strokeStyle = FC[i % 8]; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + R * TW[0][i] / nn, cy - R * TW[1][i] / nn); ctx.stroke(); ctx.setLineDash([]); }
      // SAE decoder directions
      Wd.forEach(d => { ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.2; T.arrow(ctx, cx, cy, cx + R * .9 * d[0], cy - R * .9 * d[1], 8); });
      ctx.lineWidth = 1;
      $("saeStats").innerHTML = `SAE step <b>${step}</b> · reconstruction MSE ${mse.toExponential(2)} · L0 (active latents per input) <b>${l0.toFixed(2)}</b> · white arrows = learned dictionary, dashed = true features`;
    };
    init();
    const redraw = T.fitCanvas(cv, .62, draw, 360);
    T.animate(cv, () => { if (!running) return; for (let q = 0; q < 5; q++) trainStep(); redraw(); });
    $("saeRun").onclick = () => { running = !running; $("saeRun").textContent = running ? "⏸ Pause" : "▶ Train SAE"; $("saeRun").classList.toggle("active", running); };
    $("saeReset").onclick = () => { init(); redraw(); };
    T.slider("saeK", v => { k = v; init(); redraw(); });
    T.slider("saeL", v => { lam = v; }, v => v.toFixed(3));
  }

  /* ---------- logit lens toy ---------- */
  function lens() {
    const cv = $("lensCanvas"); if (!cv) return;
    const vocab = ["Paris", "France", "London", "city", "the", "Berlin"];
    // toy unembedding: 6 tokens in a 4-d residual space
    const U = [[1, 0, 0, 0], [.6, .7, 0, 0], [0, 0, 1, 0], [.3, .2, .3, .8], [0, 0, 0, .9], [0, .2, .8, 0]];
    // per-layer writes into the residual stream for the prompt "The capital of France is"
    const writes = [[0, 0, 0, 1.6], [.2, .3, .1, .9], [.4, 1.3, 0, -.4], [.9, .9, -.2, -.6], [1.9, -.7, -.3, -.5], [1.2, -.4, -.4, -.3]];
    const names = ["embed", "L1 (syntax)", "L2 (attend 'France')", "L3 (country→capital MLP)", "L4 (promote answer)", "L5 (sharpen)"];
    let upto = writes.length;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const rows = writes.length, cw = (W - 170) / vocab.length, rh = (H - 30) / rows;
      ctx.font = "11px JetBrains Mono";
      vocab.forEach((v, j) => { ctx.fillStyle = C.muted; ctx.fillText(v, 170 + j * cw + 4, 14); });
      const x = [0, 0, 0, 0];
      for (let l = 0; l < rows; l++) {
        writes[l].forEach((w, i) => (x[i] += w));
        const logits = U.map(u => 2.2 * T.dot(u, x)), p = T.softmax(logits);
        ctx.fillStyle = l < upto ? C.text : C.dim; ctx.fillText(names[l], 4, 22 + l * rh + rh / 2);
        p.forEach((pp, j) => { ctx.fillStyle = l < upto ? T.viridis(pp) : "#0c1220"; ctx.fillRect(170 + j * cw + 2, 22 + l * rh + 2, cw - 4, rh - 4); if (l < upto) { ctx.fillStyle = pp > .5 ? "#070b14" : C.text; ctx.fillText(pp.toFixed(2), 170 + j * cw + 8, 22 + l * rh + rh / 2 + 4); } });
      }
    };
    const redraw = T.fitCanvas(cv, .42, draw, 300);
    T.slider("lensL", v => { upto = v; redraw(); });
  }

  /* ---------- activation patching walkthrough ---------- */
  function patching() {
    const root = $("patchStepper"); if (!root) return;
    const box = (t, c) => `<span style="display:inline-block;padding:.15rem .45rem;margin:.1rem;border-radius:6px;border:1px solid ${c};font-family:var(--mono);font-size:.85rem">${t}</span>`;
    const clean = ["When", "Mary", "and", "John", "went", "to", "the", "store,", "John", "gave", "a", "drink", "to"], corrupt = ["When", "Mary", "and", "John", "went", "to", "the", "store,", "Mary", "gave", "a", "drink", "to"];
    const sent = (toks, hl, col) => toks.map((t, i) => box(t, i === hl ? col : "#22304d")).join("");
    new T.Stepper(root, [
      { title: "1 · Clean run", html: `<p>${sent(clean, 8, "#34d399")} → model says <b class="o">"Mary"</b> (indirect object). Record every activation.</p>` },
      { title: "2 · Corrupted run", html: `<p>${sent(corrupt, 8, "#fb7185")} → now the model says <b class="r">"John"</b>. Only one token changed.</p>` },
      { title: "3 · Patch one component", html: `<p>Re-run the <i>corrupted</i> prompt, but overwrite a single component (one head's output at one position) with its value from the <i>clean</i> run.</p><div class="formula">$$\\text{effect}(c) = \\frac{\\text{LD}_{\\text{patched}(c)} - \\text{LD}_{\\text{corrupt}}}{\\text{LD}_{\\text{clean}} - \\text{LD}_{\\text{corrupt}}},\\qquad \\text{LD} = \\text{logit}(\\text{Mary}) - \\text{logit}(\\text{John})$$</div><p>An effect near 1 means this component alone carries the information that restores the clean behaviour.</p>` },
      { title: "4 · Sweep and map the circuit", html: `<p>Repeat for every layer × head × position. In GPT-2 small, Wang et al. (2022) found the <b>indirect-object identification circuit</b>: <i>duplicate-token</i> and <i>induction</i> heads notice "John" repeats, <i>S-inhibition</i> heads suppress attention to it, and <i>name-mover</i> heads copy the remaining name, "Mary", to the output. They identified 26 heads in 7 functional classes.</p>` },
      { title: "5 · Caveats", html: `<ul><li>Results depend on the corruption choice (and on noise vs. resample ablation).</li><li><b>Backup heads</b> can compensate when a head is ablated, which hides its importance (self-repair).</li><li>Attribution patching approximates patching with gradients, \\(\\Delta \\approx (a_{\\text{clean}}-a_{\\text{corr}})\\cdot \\nabla_a \\text{LD}\\), which makes it cheap at scale but noisier.</li></ul>` },
    ]);
  }

  document.addEventListener("DOMContentLoaded", () => { toy(); sae(); lens(); patching(); });
})();
