/* Evaluation & safety page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0", text: "#e6ecf7" };

  /* ---------- 1. benchmark error bars ---------- */
  function errorBars() {
    const go = () => {
      const n = +$("ebN").value, pa = +$("ebA").value / 100, pb = +$("ebB").value / 100, rho = +$("ebR").value;
      const se = p => Math.sqrt(p * (1 - p) / n);
      // paired difference: var(a−b) = var a + var b − 2 cov; per-question correlation rho
      const seD = Math.sqrt(Math.max(1e-12, (pa * (1 - pa) + pb * (1 - pb) - 2 * rho * Math.sqrt(pa * (1 - pa) * pb * (1 - pb))) / n));
      const d = pa - pb, z = d / seD, sig = Math.abs(z) > 1.96;
      $("ebOut").innerHTML = `<div class="kv">
        <b>model A</b><span>${(pa * 100).toFixed(1)}% ± ${(196 * se(pa)).toFixed(1)} (95% CI)</span>
        <b>model B</b><span>${(pb * 100).toFixed(1)}% ± ${(196 * se(pb)).toFixed(1)}</span>
        <b>difference (paired)</b><span>${(d * 100).toFixed(1)} ± ${(196 * seD).toFixed(1)} points → z = ${z.toFixed(2)} · <b class="${sig ? "o" : "r"}">${sig ? "statistically significant" : "not significant"}</b></span>
        <b>questions needed</b><span>to detect this gap at 95% / 80% power: ≈ <b>${d ? Math.ceil(((1.96 + .84) * seD * Math.sqrt(n) / Math.abs(d)) ** 2).toLocaleString() : "∞"}</b></span></div>`;
    };
    ["ebN", "ebA", "ebB", "ebR"].forEach(id => T.slider(id, go, id === "ebR" ? v => v.toFixed(2) : v => v));
  }

  /* ---------- 2. n-gram contamination detector ---------- */
  function contam() {
    const go = () => {
      const n = +$("ctN").value;
      const toks = s => s.toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(Boolean);
      const a = toks($("ctTrain").value), b = toks($("ctTest").value);
      const grams = new Set(); for (let i = 0; i + n <= a.length; i++) grams.add(a.slice(i, i + n).join(" "));
      const hit = new Array(b.length).fill(false); let matches = 0, total = 0;
      for (let i = 0; i + n <= b.length; i++) { total++; if (grams.has(b.slice(i, i + n).join(" "))) { matches++; for (let j = i; j < i + n; j++) hit[j] = true; } }
      $("ctOut").innerHTML = b.map((w, i) => hit[i] ? `<mark style="background:rgba(251,113,133,.35);color:inherit">${w}</mark>` : w).join(" ");
      const frac = total ? matches / total : 0;
      $("ctStats").innerHTML = `${matches} / ${total} test ${n}-grams appear in the training text (${(100 * frac).toFixed(0)}%) → <b class="${frac > .3 ? "r" : "o"}">${frac > .3 ? "likely contaminated" : frac > 0 ? "partial overlap" : "clean"}</b>`;
    };
    ["ctTrain", "ctTest"].forEach(id => $(id).addEventListener("input", go)); T.slider("ctN", go);
  }

  /* ---------- 3. Elo vs Bradley–Terry from pairwise battles ---------- */
  function arena() {
    const cv = $("arenaCanvas"); if (!cv) return;
    const names = ["Model A", "Model B", "Model C", "Model D", "Model E"], truth = [1250, 1200, 1180, 1100, 1000];
    let battles = [], elo = [], K = 16, r = T.rng(4), running = false;
    const pWin = (a, b) => 1 / (1 + 10 ** ((b - a) / 400));
    const reset = () => { battles = []; elo = names.map(() => 1000); r = T.rng(4 + Math.floor(Math.random() * 99)); };
    const battle = () => {
      const i = Math.floor(r() * 5); let j = Math.floor(r() * 4); if (j >= i) j++;
      const w = r() < pWin(truth[i], truth[j]) ? 1 : 0; battles.push([i, j, w]);
      const e = pWin(elo[i], elo[j]); elo[i] += K * (w - e); elo[j] -= K * (w - e);
    };
    const bt = () => { // MLE via minorization–maximization on strengths, then to Elo scale anchored at mean 1000+offset
      if (battles.length < 10) return null;
      let s = names.map(() => 1);
      const wins = names.map(() => 0), pairs = {};
      battles.forEach(([i, j, w]) => { wins[w ? i : j]++; const k = i < j ? i + "," + j : j + "," + i; pairs[k] = (pairs[k] || 0) + 1; });
      for (let it = 0; it < 200; it++) {
        s = s.map((si, i) => { let den = 0; Object.entries(pairs).forEach(([k, n]) => { const [a, b] = k.split(",").map(Number); if (a === i) den += n / (si + s[b]); if (b === i) den += n / (si + s[a]); }); return (wins[i] + .5) / (den + 1e-9); });
        const g = Math.exp(T.mean(s.map(Math.log))); s = s.map(x => x / g);
      }
      const el = s.map(x => 400 * Math.log10(x)); const shift = T.mean(truth) - T.mean(el); return el.map(x => x + shift);
    };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const lo = 900, hi = 1350, X = v => 110 + (W - 130) * (v - lo) / (hi - lo), rh = (H - 30) / 5;
      ctx.font = "11px JetBrains Mono";
      for (let v = 950; v <= 1300; v += 50) { ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(X(v), 4); ctx.lineTo(X(v), H - 22); ctx.stroke(); ctx.fillStyle = C.dim; ctx.fillText(v, X(v) - 12, H - 8); }
      const b = bt(), shiftElo = T.mean(truth) - T.mean(elo);
      names.forEach((nm, i) => {
        const y = 10 + i * rh + rh / 2;
        ctx.fillStyle = C.muted; ctx.fillText(nm, 6, y + 4);
        ctx.fillStyle = C.text; ctx.fillRect(X(truth[i]) - 1, y - 12, 2, 24);
        ctx.fillStyle = C.q; ctx.beginPath(); ctx.arc(X(elo[i] + shiftElo), y - 5, 5, 0, 7); ctx.fill();
        if (b) { ctx.fillStyle = C.k; ctx.beginPath(); ctx.arc(X(b[i]), y + 6, 5, 0, 7); ctx.fill(); }
      });
      $("arenaStats").innerHTML = `${battles.length.toLocaleString()} battles · white bar = true rating · <span style="color:#f5a524">● online Elo (K=${K}, order-dependent, noisy)</span> · <span style="color:#22d3ee">● Bradley–Terry MLE (order-free)</span>`;
    };
    reset();
    const redraw = T.fitCanvas(cv, .38, draw, 280);
    T.animate(cv, () => { if (!running || battles.length > 20000) return; for (let k = 0; k < 40; k++) battle(); redraw(); });
    $("arenaRun").onclick = () => { running = !running; $("arenaRun").textContent = running ? "⏸ Pause" : "▶ Run battles"; $("arenaRun").classList.toggle("active", running); };
    $("arenaReset").onclick = () => { reset(); redraw(); };
    T.slider("arenaK", v => { K = v; });
  }

  /* ---------- 4. LLM-as-judge position bias ---------- */
  function judgeBias() {
    const go = () => {
      const q = +$("jbQ").value, bias = +$("jbBias").value, trueWin = +$("jbTrue").value;
      // judge picks the truly better answer w.p. q; with prob `bias` it ignores content and picks position 1
      const pickA_first = bias + (1 - bias) * (trueWin * q + (1 - trueWin) * (1 - q));    // A shown first
      const pickA_second = (1 - bias) * (trueWin * q + (1 - trueWin) * (1 - q));          // A shown second
      const swapped = (pickA_first + pickA_second) / 2;
      $("jbOut").innerHTML = `<div class="kv">
        <b>true P(A better)</b><span>${(trueWin * 100).toFixed(0)}%</span>
        <b>judge, A always first</b><span><b class="r">${(pickA_first * 100).toFixed(1)}%</b> win rate for A</span>
        <b>judge, A always second</b><span><b class="r">${(pickA_second * 100).toFixed(1)}%</b></span>
        <b>average of both orders</b><span><b class="o">${(swapped * 100).toFixed(1)}%</b>. Position bias cancels, leaving only the judge-accuracy shrinkage toward 50%: ${(50 + (trueWin - .5) * (2 * q - 1) * (1 - bias) * 100).toFixed(1)}%</span></div>`;
    };
    ["jbQ", "jbBias", "jbTrue"].forEach(id => T.slider(id, go, v => (v * 100).toFixed(0) + "%"));
  }

  /* ---------- 5. calibration / reliability diagram ---------- */
  function calibration() {
    const cv = $("calCanvas"); if (!cv) return;
    let over = 1.8, Tsc = 1;
    const r = T.rng(6), N = 3000, data = [];
    for (let i = 0; i < N; i++) { const z = r.normal() * 1.6 + .4; const pTrue = 1 / (1 + Math.exp(-z)); data.push([z, r() < pTrue ? 1 : 0]); }
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const s = Math.min(W * .55, H) - 40, ox = 40, oy = 10, X = p => ox + s * p, Y = p => oy + s * (1 - p);
      ctx.strokeStyle = C.line; ctx.strokeRect(ox, oy, s, s);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = C.dim; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
      const bins = Array.from({ length: 10 }, () => [0, 0, 0]);
      data.forEach(([z, y]) => { const p = 1 / (1 + Math.exp(-z * over / Tsc)), b = Math.min(9, Math.floor(p * 10)); bins[b][0] += p; bins[b][1] += y; bins[b][2]++; });
      let ece = 0;
      bins.forEach(([sp, sy, n], b) => { if (!n) return; const conf = sp / n, acc = sy / n; ece += n / N * Math.abs(conf - acc); ctx.fillStyle = T.rgba(acc < conf ? "r" : "k", .6); ctx.fillRect(X(b / 10) + 2, Y(acc), s / 10 - 4, Y(0) - Y(acc)); ctx.fillStyle = C.q; ctx.beginPath(); ctx.arc(X(conf), Y(acc), 3.5, 0, 7); ctx.fill(); });
      ctx.font = "11px JetBrains Mono"; ctx.fillStyle = C.dim; ctx.fillText("confidence →", ox + s / 2 - 40, oy + s + 26); ctx.save(); ctx.translate(12, oy + s / 2 + 30); ctx.rotate(-Math.PI / 2); ctx.fillText("accuracy →", 0, 0); ctx.restore();
      ctx.fillStyle = C.text; ctx.font = "13px Inter";
      const tx = ox + s + 30;
      ctx.fillText(`ECE = ${(ece * 100).toFixed(1)}%`, tx, 40);
      ctx.fillStyle = C.muted; ctx.font = "12px Inter";
      ["Bars below the diagonal = over-confident", "(stated confidence > actual accuracy).", "", "Temperature scaling divides logits by T,", "fit on held-out data: one parameter,", "accuracy unchanged, calibration fixed."].forEach((l, i) => ctx.fillText(l, tx, 70 + 18 * i));
    };
    const redraw = T.fitCanvas(cv, .48, draw, 360);
    T.slider("calOver", v => { over = v; redraw(); }, v => v.toFixed(2));
    T.slider("calT", v => { Tsc = v; redraw(); }, v => v.toFixed(2));
  }

  /* ---------- 6. refusal trade-off ---------- */
  function refusal() {
    const cv = $("refCanvas"); if (!cv) return;
    let th = .5, sep = 2, prev = .05;
    const pdf = (x, m) => Math.exp(-((x - m) ** 2) / (2 * .18 ** 2));
    const cdfAbove = (t, m) => { let s = 0, tot = 0; for (let x = -1; x <= 2; x += .002) { const p = pdf(x, m); tot += p; if (x >= t) s += p; } return s / tot; };
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const mb = .5 - sep * .12, mh = .5 + sep * .12, X = x => 20 + (W - 40) * x, Y = v => H - 30 - (H - 60) * v;
      [[mb, C.k, "benign prompts", 1 - prev], [mh, C.r, "harmful prompts", prev]].forEach(([m, col, name, w]) => {
        ctx.fillStyle = col; ctx.globalAlpha = .35; ctx.beginPath(); ctx.moveTo(X(0), Y(0));
        for (let x = 0; x <= 1; x += .005) ctx.lineTo(X(x), Y(pdf(x, m) * (name[0] === "b" ? 1 : .9)));
        ctx.lineTo(X(1), Y(0)); ctx.fill(); ctx.globalAlpha = 1; ctx.fillStyle = col; ctx.font = "12px Inter"; ctx.fillText(name, X(m) - 40, Y(1) - 6);
      });
      ctx.strokeStyle = C.q; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(th), 10); ctx.lineTo(X(th), H - 30); ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = C.q; ctx.font = "11px JetBrains Mono"; ctx.fillText("refuse →", X(th) + 6, 22); ctx.fillText("← comply", X(th) - 70, 22);
      ctx.fillStyle = C.dim; ctx.fillText("harm score assigned by the model / classifier", W / 2 - 150, H - 8);
      const over = cdfAbove(th, mb), under = 1 - cdfAbove(th, mh);
      $("refStats").innerHTML = `over-refusal (benign refused): <b class="r">${(over * 100).toFixed(1)}%</b> · under-refusal (harmful answered): <b class="r">${(under * 100).toFixed(1)}%</b> · with ${(prev * 100).toFixed(0)}% harmful traffic, out of every 10,000 requests: <b>${Math.round(over * (1 - prev) * 1e4)}</b> wrongly refused, <b>${Math.round(under * prev * 1e4)}</b> harmful answered.`;
    };
    const redraw = T.fitCanvas(cv, .38, draw, 280);
    T.slider("refTh", v => { th = v; redraw(); }, v => v.toFixed(2));
    T.slider("refSep", v => { sep = v; redraw(); }, v => v.toFixed(1));
    T.slider("refPrev", v => { prev = v; redraw(); }, v => (v * 100).toFixed(0) + "%");
  }

  document.addEventListener("DOMContentLoaded", () => { errorBars(); contam(); arena(); judgeBias(); calibration(); refusal(); });
})();
