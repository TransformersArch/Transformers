/* Landing page animations */
(function () {
  "use strict";

  /* ---------------- hero: animated attention arcs ---------------------- */
  const words = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "tired", "."];
  // hand-designed "interesting" attention for some queries; others fall back to a locality prior
  const designed = {
    7: { 1: .62, 0: .05, 5: .1, 10: .1, 7: .06 },          // it → animal
    10: { 1: .35, 7: .3, 9: .2, 8: .08 },                    // tired → animal / it
    2: { 1: .45, 3: .35, 0: .08 },                           // didn't → animal, cross
    3: { 5: .45, 1: .3, 2: .15 },                            // cross → street, animal
    5: { 3: .45, 4: .35, 1: .05 },                           // street → cross, the
    6: { 3: .3, 10: .25, 7: .2 },                            // because → cross, tired
  };
  function weightsFor(q) {
    let w = words.map((_, j) => Math.exp(-Math.abs(j - q) * .9) * .5);
    if (designed[q]) { w = w.map(x => x * .15); for (const j in designed[q]) w[j] += designed[q][j]; }
    const s = w.reduce((a, b) => a + b, 0);
    return w.map(x => x / s);
  }
  const cv = document.getElementById("heroCanvas");
  if (cv) {
    let ctx, xs = [], fontPx = 18;
    const order = [7, 10, 3, 2, 5, 6, 7];
    let oi = 0, q = order[0], cur = weightsFor(q), target = cur.slice(), t0 = 0;
    const particles = [];
    T.fitCanvas(cv, .28, c => {
      ctx = c;
      fontPx = T.clamp(ctx.W / 48, 11, 22);
      ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
      const widths = words.map(w => ctx.measureText(w).width + fontPx * 1.1);
      const total = widths.reduce((a, b) => a + b, 0) + (words.length - 1) * 6;
      let x = (ctx.W - total) / 2;
      xs = widths.map(w => { const c = x + w / 2; x += w + 6; return { c, w }; });
    }, 320);
    function arcPoint(a, b, h, t) {
      // quadratic bezier from a to b with control height h
      const mx = (a + b) / 2, y0 = ctx.H * .68;
      const x = (1 - t) * (1 - t) * a + 2 * (1 - t) * t * mx + t * t * b;
      const y = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * (y0 - h) + t * t * y0;
      return [x, y];
    }
    T.animate(cv, (dt, now) => {
      if (!ctx) return;
      if (now - t0 > 2.8) { t0 = now; oi = (oi + 1) % order.length; q = order[oi]; target = weightsFor(q); }
      cur = cur.map((x, i) => x + (target[i] - x) * Math.min(1, dt * 5));
      ctx.clearRect(0, 0, ctx.W, ctx.H);
      const y0 = ctx.H * .68;
      // arcs
      xs.forEach((p, j) => {
        if (j === q) return;
        const w = cur[j], a = xs[q].c, b = p.c;
        const h = Math.min(ctx.H * .55, Math.abs(b - a) * .45 + 18);
        ctx.strokeStyle = T.rgba("k", .1 + w * 1.6);
        ctx.lineWidth = .5 + w * 18;
        ctx.beginPath(); ctx.moveTo(a, y0);
        ctx.quadraticCurveTo((a + b) / 2, y0 - 2 * h, b, y0); ctx.stroke();
        if (Math.random() < w * dt * 25) particles.push({ a: b, b: a, h, t: 0 });
      });
      // particles: information flowing from key → query
      for (let i = particles.length - 1; i >= 0; i--) {
        const p = particles[i]; p.t += dt * .9;
        if (p.t >= 1) { particles.splice(i, 1); continue; }
        const [x, y] = arcPoint(p.a, p.b, p.h, p.t);
        ctx.fillStyle = T.rgba("v", 1 - p.t * .5);
        ctx.beginPath(); ctx.arc(x, y, 2.6, 0, 7); ctx.fill();
      }
      // tokens
      ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      xs.forEach((p, j) => {
        const isQ = j === q;
        T.roundRect(ctx, p.c - p.w / 2, y0 + 6, p.w, fontPx * 1.9, 8);
        ctx.fillStyle = isQ ? "#f5a524" : T.rgba("k", .06 + cur[j] * 1.2);
        ctx.fill();
        ctx.strokeStyle = isQ ? "#f5a524" : "#2d3e63"; ctx.lineWidth = 1; ctx.stroke();
        ctx.fillStyle = isQ ? "#1a1205" : "#e6ecf7";
        ctx.fillText(words[j], p.c, y0 + 6 + fontPx * .95);
        if (!isQ) {
          ctx.fillStyle = "#93a3c0"; ctx.font = `500 ${fontPx * .55}px JetBrains Mono, monospace`;
          ctx.fillText(cur[j].toFixed(2), p.c, y0 + fontPx * 2.65 + 6);
          ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
        }
      });
    });
  }

  /* ---------------- mini canvases on the feature cards ----------------- */
  const minis = {
    arch(ctx, t) {
      const W = ctx.W, H = ctx.H, n = 5, bw = W * .34, bh = (H - 30) / n - 6;
      for (let i = 0; i < n; i++) {
        const y = H - 14 - (i + 1) * (bh + 6), x = (W - bw) / 2;
        const pulse = .5 + .5 * Math.sin(t * 3 - i * .9);
        T.roundRect(ctx, x, y, bw, bh, 5);
        ctx.fillStyle = T.rgba(i % 2 ? "v" : "k", .15 + .35 * pulse); ctx.fill();
        ctx.strokeStyle = T.rgba(i % 2 ? "v" : "k", .7); ctx.stroke();
        ctx.fillStyle = "#e6ecf7"; ctx.font = "600 10px Inter"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(i % 2 ? "Feed-forward" : "Self-attention", W / 2, y + bh / 2);
      }
      // residual stream line
      ctx.strokeStyle = T.rgba("o", .6); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(W * .2, H - 6); ctx.lineTo(W * .2, 8); ctx.stroke(); ctx.lineWidth = 1;
      const py = H - ((t * 40) % H);
      ctx.fillStyle = "#34d399"; ctx.beginPath(); ctx.arc(W * .2, py, 4, 0, 7); ctx.fill();
      ctx.fillStyle = "#5f6f8f"; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "left"; ctx.fillText("residual", 6, 12);
    },
    attn(ctx, t) {
      const W = ctx.W, H = ctx.H, n = 7, cell = Math.min((H - 16) / n, 14), ox = W / 2 - (n * cell) / 2, oy = 8;
      for (let i = 0; i < n; i++) {
        const row = []; for (let j = 0; j <= i; j++) row.push(Math.sin(i * 1.7 + j * 2.3 + t * .8) * 1.6 + (i === j ? .8 : 0));
        const p = T.softmax(row);
        for (let j = 0; j < n; j++) {
          ctx.fillStyle = j > i ? "#1a0f19" : T.heat(p[j] * 1.4, "o");
          ctx.fillRect(ox + j * cell, oy + i * cell, cell - 1.5, cell - 1.5);
        }
      }
      ctx.fillStyle = "#5f6f8f"; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "left";
      ctx.fillText("softmax(QKᵀ/√d + M)", 6, H - 6);
    },
    gen(ctx, t) {
      const W = ctx.W, H = ctx.H;
      if (!this.pts) { const r = T.rng(3); this.pts = Array.from({ length: 220 }, (_, i) => ({ n: [r.normal(), r.normal()], k: i })); }
      const s = (Math.sin(t * .7) + 1) / 2, a = T.ease(s);
      this.pts.forEach(p => {
        const th = (p.k / 220) * Math.PI * 4, rr = .25 + (p.k / 220) * .7;
        const dx = Math.cos(th) * rr, dy = Math.sin(th) * rr;  // spiral = "data"
        const x = W / 2 + (T.lerp(p.n[0] * .6, dx, a)) * H * .45, y = H / 2 + (T.lerp(p.n[1] * .6, dy, a)) * H * .45;
        ctx.fillStyle = T.rgba(a > .5 ? "o" : "r", .8); ctx.fillRect(x, y, 2.5, 2.5);
      });
      ctx.fillStyle = "#5f6f8f"; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "left";
      ctx.fillText(a > .5 ? "data  ← denoise" : "noise → ", 6, H - 6);
    },
    train(ctx, t) {
      const W = ctx.W, H = ctx.H, levels = 2 + Math.floor(((Math.sin(t * .6) + 1) / 2) * 14);
      ctx.strokeStyle = T.rgba("k", .35); ctx.beginPath();
      for (let x = 0; x <= W; x += 2) { const y = H / 2 - Math.sin(x / W * Math.PI * 2 + t) * H * .35; x ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.stroke();
      ctx.strokeStyle = "#f5a524"; ctx.lineWidth = 2; ctx.beginPath();
      for (let x = 0; x <= W; x += 2) { const v = Math.sin(x / W * Math.PI * 2 + t); const qv = Math.round((v + 1) / 2 * (levels - 1)) / (levels - 1) * 2 - 1; const y = H / 2 - qv * H * .35; x ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = "#5f6f8f"; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "left";
      ctx.fillText(`${levels} levels ≈ ${Math.log2(levels).toFixed(1)} bits`, 6, H - 6);
    },
    jepa(ctx, t) {
      const W = ctx.W, H = ctx.H, cols = 12, rows = 5, cw = Math.min(W / cols, 16), ox = 10, oy = (H - rows * cw) / 2;
      const r = T.rng(Math.floor(t / 1.6));
      const bx = Math.floor(r() * 7), by = Math.floor(r() * 2), bw = 3 + Math.floor(r() * 3), bh = 2 + Math.floor(r() * 2);
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
        const m = j >= bx && j < bx + bw && i >= by && i < by + bh;
        ctx.fillStyle = m ? "#2a1424" : T.rgba("k", .25 + .2 * Math.sin(i + j + t * 2));
        ctx.fillRect(ox + j * cw, oy + i * cw, cw - 2, cw - 2);
      }
      const px = ox + cols * cw + 20;
      ctx.strokeStyle = "#a78bfa"; ctx.fillStyle = "#a78bfa"; T.arrow(ctx, ox + cols * cw + 2, H / 2, px + 10, H / 2);
      ctx.fillStyle = "#e6ecf7"; ctx.font = "600 10px Inter"; ctx.textAlign = "left";
      ctx.fillText("predict masked", px + 14, H / 2 - 6);
      ctx.fillText("embeddings ŝ_y", px + 14, H / 2 + 8);
    },
  };
  document.querySelectorAll("canvas[data-mini]").forEach(cv => {
    const kind = cv.dataset.mini; let ctx;
    T.fitCanvas(cv, .32, c => (ctx = c), 120);
    const self = {};
    T.animate(cv, (dt, now) => { if (!ctx) return; ctx.clearRect(0, 0, ctx.W, ctx.H); minis[kind].call(self, ctx, now); });
  });
})();

/* progress tracker */
document.addEventListener("DOMContentLoaded", () => {
  const grid = document.getElementById("progressGrid"); if (!grid) return;
  const render = () => {
    const prog = T.store.get("progress", {});
    const pages = T.NAV.flatMap(([, items]) => items).filter(([h]) => !["glossary.html", "references.html", "notebooks.html"].includes(h));
    grid.innerHTML = pages.map(([h, n]) => {
      const k = h.replace(".html", ""), p = prog[k] || {}, pct = p.total ? Math.round(100 * p.quiz / p.total) : 0;
      return `<a class="progress-item ${p.visited ? "seen" : ""}" href="${h}"><b>${n}</b><br><small>${p.visited ? "visited ✓" : "not visited yet"}${p.total ? ` · quiz ${p.quiz}/${p.total}` : ""}</small><div class="pbar"><i style="width:${p.visited ? Math.max(15, pct) : 0}%"></i></div></a>`;
    }).join("");
  };
  render();
  document.getElementById("progReset").onclick = () => { Object.keys(localStorage).filter(k => k.startsWith("tv:")).forEach(k => localStorage.removeItem(k)); render(); };
});
