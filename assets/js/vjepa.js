/* vjepa.html — V-JEPA widgets */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);

  /* ======================================================================
     1. Why not pixels?
     ====================================================================== */
  (function why() {
    let noise = .6, A, B, C;
    const r = T.rng(1);
    T.fitCanvas($("whyTrue"), .75, c => (A = c), 170);
    T.fitCanvas($("whyPix"), .75, c => (B = c), 170);
    T.fitCanvas($("whyLat"), .75, c => (C = c), 170);
    T.slider("whyN", v => (noise = v));
    const bg = c => { c.fillStyle = "#1a2744"; c.fillRect(0, 0, c.W, c.H); };
    T.animate($("whyTrue"), (dt, t) => {
      if (!A || !B || !C) return;
      const bx = x => x.W * (.2 + .6 * ((Math.sin(t * .9) + 1) / 2)), by = x => x.H * .35, R = x => x.H * .12;
      const reg = x => [x.W * .05, x.H * .62, x.W * .9, x.H * .33];
      // true frame
      bg(A); const [rx, ry, rw, rh] = reg(A), cell = 6;
      for (let y = ry; y < ry + rh; y += cell) for (let x = rx; x < rx + rw; x += cell) { const v = .5 + (r() - .5) * noise; A.fillStyle = `rgb(${40 * v + 30},${160 * v + 40},${60 * v + 30})`; A.fillRect(x, y, cell, cell); }
      A.fillStyle = "#f5a524"; A.beginPath(); A.arc(bx(A), by(A), R(A), 0, 7); A.fill();
      // pixel prediction: blurred ball, mean texture
      bg(B); const [qx, qy, qw, qh] = reg(B);
      B.fillStyle = "rgb(50,120,60)"; B.fillRect(qx, qy, qw, qh);
      const g = B.createRadialGradient(bx(B), by(B), 0, bx(B), by(B), R(B) * 1.8); g.addColorStop(0, "rgba(245,165,36,.85)"); g.addColorStop(1, "rgba(245,165,36,0)");
      B.fillStyle = g; B.beginPath(); B.arc(bx(B), by(B), R(B) * 1.8, 0, 7); B.fill();
      // latent: abstract
      C.fillStyle = "#0b1222"; C.fillRect(0, 0, C.W, C.H);
      const [lx, ly, lw, lh] = reg(C);
      C.strokeStyle = "#34d399"; C.setLineDash([5, 4]); C.strokeRect(lx, ly, lw, lh); C.setLineDash([]);
      C.fillStyle = "#34d399"; C.font = "11px JetBrains Mono"; C.fillText("region: 'foliage', moving gently", lx + 6, ly + lh / 2 + 4);
      C.strokeStyle = "#f5a524"; C.lineWidth = 2; C.beginPath(); C.arc(bx(C), by(C), R(C), 0, 7); C.stroke(); C.lineWidth = 1;
      C.fillStyle = "#f5a524"; C.fillText(`ball @ (${(bx(C) / C.W).toFixed(2)}, ${(by(C) / C.H).toFixed(2)}) →`, 6, 14);
      // error budget
      const area = .9 * .33, eNoise = area * noise * noise / 12, eBall = .004;
      T.bars($("whyBars"), [
        { label: "pixel loss: ball (learnable)", value: eBall, text: eBall.toFixed(4), hue: "q" },
        { label: "pixel loss: noise (irreducible)", value: eNoise, text: eNoise.toFixed(4), hue: "r" },
        { label: "latent loss (after training)", value: eBall * .5, text: "≈ small", hue: "o" },
      ], { max: Math.max(.01, eNoise, eBall) });
      T.$$("#whyBars .bar-row").forEach(x => (x.style.gridTemplateColumns = "17em 1fr 5em"));
    });
  })();

  /* ======================================================================
     2. Paradigm diagrams
     ====================================================================== */
  (function paradigms() {
    const svg = $("paradigmSvg");
    const box = (x, y, w, h, label, col, sub) => {
      T.svg("rect", { x, y, width: w, height: h, rx: 10, fill: col + "22", stroke: col, "stroke-width": 1.6 }, svg);
      T.svg("text", { x: x + w / 2, y: y + h / 2 + (sub ? -2 : 5), fill: "#e6ecf7", "font-size": 14, "text-anchor": "middle", "font-weight": 600 }, svg).textContent = label;
      if (sub) T.svg("text", { x: x + w / 2, y: y + h / 2 + 15, fill: "#93a3c0", "font-size": 11, "text-anchor": "middle" }, svg).textContent = sub;
    };
    const arrow = (x1, y1, x2, y2, col = "#93a3c0", dash) => {
      T.svg("line", { x1, y1, x2, y2, stroke: col, "stroke-width": 1.8, "marker-end": "url(#pa)", "stroke-dasharray": dash || "" }, svg);
    };
    const NOTES = {
      gen: `<h4>Generative / reconstruction</h4><p>Encode the visible context $x$, then <b>decode back to pixel space</b> and compare to the real $y$ (e.g. VideoMAE reconstructs the masked tubelets). The model is graded on every pixel, including unpredictable texture, and the features usually need fine-tuning to shine.</p>`,
      jea: `<h4>Joint-embedding (invariance)</h4><p>Two <b>augmented views</b> go through encoders and their embeddings are pulled together ($D$ = distance), with negatives, centering or variance terms to avoid collapse (SimCLR, MoCo, DINO, VICReg). It works very well, but the hand-crafted augmentations encode human assumptions about what should be invariant, and they're hard to design for video.</p>`,
      jepa: `<h4>JEPA</h4><p>Encode $x$, then use a <b>predictor</b>, conditioned on $z$ (the positions of what to predict), to output $\\hat s_y$. Compare it with the <b>target encoder</b>'s embedding $s_y$ of the real $y$ (EMA weights, stop-grad). The prediction happens in representation space, so details that can't be predicted can simply be left out of $s_y$.</p>`,
    };
    function draw(kind) {
      svg.innerHTML = `<defs><marker id="pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#93a3c0"/></marker></defs>`;
      box(30, 180, 110, 44, "x", "#60a5fa", "context / view 1");
      box(620, 180, 110, 44, "y", "#60a5fa", "target / view 2");
      if (kind === "gen") {
        box(30, 90, 110, 44, "Encoder", "#22d3ee"); box(230, 90, 140, 44, "Decoder", "#a78bfa", "→ pixels ŷ");
        box(450, 20, 140, 44, "D(ŷ, y)", "#fb7185", "pixel loss");
        arrow(85, 180, 85, 136); arrow(142, 112, 228, 112); arrow(372, 100, 448, 50); arrow(675, 178, 590, 64);
        T.svg("text", { x: 300, y: 165, fill: "#5f6f8f", "font-size": 12, "text-anchor": "middle" }, svg).textContent = "z (mask positions)";
      } else if (kind === "jea") {
        box(30, 90, 110, 44, "Encoder", "#22d3ee", "s_x"); box(620, 90, 110, 44, "Encoder", "#22d3ee", "s_y");
        box(310, 20, 140, 44, "D(s_x, s_y)", "#fb7185", "+ anti-collapse term");
        arrow(85, 180, 85, 136); arrow(675, 180, 675, 136); arrow(142, 100, 308, 50); arrow(618, 100, 452, 50);
        T.svg("text", { x: 380, y: 210, fill: "#5f6f8f", "font-size": 12, "text-anchor": "middle" }, svg).textContent = "x, y = two augmentations of the same image";
      } else {
        box(30, 90, 110, 44, "x-Encoder", "#22d3ee", "s_x"); box(230, 90, 140, 44, "Predictor", "#f5a524", "ŝ_y");
        box(620, 90, 110, 44, "y-Encoder", "#a78bfa", "EMA · stop-grad");
        box(420, 20, 140, 44, "D(ŝ_y, s_y)", "#fb7185", "L1 in latent space");
        arrow(85, 180, 85, 136); arrow(142, 112, 228, 112); arrow(372, 100, 418, 50); arrow(675, 180, 675, 136); arrow(618, 96, 562, 50);
        box(230, 190, 140, 34, "z: target positions", "#34d399");
        arrow(300, 188, 300, 136);
        T.svg("path", { d: "M85,90 C85,40 675,40 675,88", fill: "none", stroke: "#a78bfa", "stroke-dasharray": "5 4", "stroke-width": 1.4 }, svg);
        T.svg("text", { x: 380, y: 82, fill: "#a78bfa", "font-size": 11, "text-anchor": "middle" }, svg).textContent = "θ̄ ← τθ̄ + (1−τ)θ";
      }
      $("parNote").innerHTML = NOTES[kind]; T.renderMath($("parNote"));
    }
    T.tabs($("parPick"), draw);
  })();

  /* ======================================================================
     3. Training-step stepper + pipeline canvas
     ====================================================================== */
  (function train() {
    const cv = $("trainCanvas"); let ctx, active = new Set(), flow = [];
    const N = {
      video: [.02, .38, .13, .24, "Video clip\n16×224×224", "#60a5fa"],
      tub: [.19, .38, .13, .24, "Tubelets\n1568 tokens", "#60a5fa"],
      vis: [.37, .12, .13, .2, "Visible\n~10%", "#22d3ee"],
      full: [.37, .7, .13, .2, "Full clip\n100%", "#a78bfa"],
      xenc: [.55, .12, .13, .2, "x-Encoder\nE_θ (ViT)", "#22d3ee"],
      yenc: [.55, .7, .13, .2, "y-Encoder\nĒ (EMA)", "#a78bfa"],
      pred: [.73, .12, .12, .2, "Predictor\nP_φ + [M]", "#f5a524"],
      tgt: [.73, .7, .12, .2, "Targets s_y\n(masked pos.)", "#a78bfa"],
      loss: [.89, .41, .1, .2, "L1\nloss", "#fb7185"],
    };
    const E = { tv: ["tub", "vis"], tf: ["tub", "full"], vt: ["video", "tub"], vx: ["vis", "xenc"], xp: ["xenc", "pred"], fy: ["full", "yenc"], yt: ["yenc", "tgt"], pl: ["pred", "loss"], tl: ["tgt", "loss"] };
    function centre(k, side) { const [x, y, w, h] = N[k]; return side === "r" ? [(x + w) * ctx.W, (y + h / 2) * ctx.H] : side === "l" ? [x * ctx.W, (y + h / 2) * ctx.H] : [(x + w / 2) * ctx.W, (y + h / 2) * ctx.H]; }
    function draw(t) {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      for (const k in E) {
        const [a, b] = E[k], [x1, y1] = centre(a, "r"), [x2, y2] = centre(b, "l"), on = flow.includes(k);
        c.strokeStyle = on ? "#e6ecf7" : "#2d3e63"; c.lineWidth = on ? 2 : 1;
        c.beginPath(); c.moveTo(x1, y1); c.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2, y2); c.stroke();
        if (on) for (let p = 0; p < 3; p++) {
          const u = ((t * .6 + p / 3) % 1), mx = (x1 + x2) / 2;
          const bx = (1 - u) ** 3 * x1 + 3 * (1 - u) ** 2 * u * mx + 3 * (1 - u) * u * u * mx + u ** 3 * x2, by = (1 - u) ** 3 * y1 + 3 * (1 - u) ** 2 * u * y1 + 3 * (1 - u) * u * u * y2 + u ** 3 * y2;
          c.fillStyle = "#f5a524"; c.beginPath(); c.arc(bx, by, 3.5, 0, 7); c.fill();
        }
      }
      c.lineWidth = 1;
      // gradient & EMA arrows
      if (active.has("grad")) {
        c.strokeStyle = c.fillStyle = "#fb7185"; c.setLineDash([6, 4]); c.lineWidth = 2;
        const [lx, ly] = centre("loss"); T.arrow(c, lx, (N.loss[1]) * c.H, (N.pred[0] + N.pred[2] / 2) * c.W, (N.pred[1] + N.pred[3]) * c.H + 4, 9);
        T.arrow(c, N.pred[0] * c.W, (N.pred[1] + N.pred[3] * .8) * c.H, (N.xenc[0] + N.xenc[2]) * c.W, (N.xenc[1] + N.xenc[3] * .8) * c.H, 9);
        c.setLineDash([]); c.lineWidth = 1; c.font = "11px JetBrains Mono"; c.fillText("∇ gradients (only θ, φ)", (N.xenc[0]) * c.W, (N.xenc[1] + N.xenc[3]) * c.H + 18);
        c.fillText("✕ stop-grad", (N.tgt[0]) * c.W, (N.tgt[1]) * c.H - 8); void lx; void ly;
      }
      if (active.has("ema")) {
        c.strokeStyle = c.fillStyle = "#a78bfa"; c.setLineDash([4, 4]); c.lineWidth = 2;
        const x = (N.xenc[0] + N.xenc[2] / 2) * c.W; T.arrow(c, x, (N.xenc[1] + N.xenc[3]) * c.H + 4, x, N.yenc[1] * c.H - 4, 9);
        c.setLineDash([]); c.lineWidth = 1; c.font = "12px JetBrains Mono"; c.fillText("θ̄ ← τθ̄ + (1−τ)θ", x + 8, (N.xenc[1] + N.xenc[3] + N.yenc[1]) / 2 * c.H + 4);
      }
      for (const k in N) {
        const [x, y, w, h, label, col] = N[k], on = active.has(k);
        T.roundRect(c, x * c.W, y * c.H, w * c.W, h * c.H, 10);
        c.fillStyle = col + (on ? "55" : "18"); c.fill(); c.strokeStyle = col; c.lineWidth = on ? 3 : 1; c.stroke(); c.lineWidth = 1;
        if (on) { c.shadowColor = col; c.shadowBlur = 18; c.stroke(); c.shadowBlur = 0; }
        c.fillStyle = "#e6ecf7"; c.textAlign = "center"; c.font = `600 ${Math.max(10, Math.min(13, c.W / 70))}px Inter`;
        label.split("\n").forEach((s, i) => c.fillText(s, (x + w / 2) * c.W, (y + h / 2) * c.H + (i - .3) * 15));
        c.textAlign = "left";
      }
    }
    T.fitCanvas(cv, .42, c => { ctx = c; draw(0); }, 390);
    T.animate(cv, (dt, t) => draw(t));
    const S = (title, html, act, fl) => ({ title, html, enter: () => { active = new Set(act); flow = fl; } });
    new T.Stepper($("trainStepper"), [
      S("Sample a clip & tokenize", "Take 16 frames (stride 4) from an unlabeled video. A 3D convolution with kernel = stride = 2×16×16 turns it into <b>8×14×14 = 1568 tubelet tokens</b> and adds 3D position embeddings.", ["video", "tub"], ["vt"]),
      S("Sample a multi-block mask", "Choose ~90% of spatial positions as <b>targets</b> (tubes through all time). The remaining ~10% (≈157 tokens) are the <b>context</b>. Only their indices are needed; nothing is replaced by mask tokens yet.", ["tub", "vis", "full"], ["tv", "tf"]),
      S("Encode the context", "The x-encoder $E_\\theta$ (a ViT) processes <b>only</b> the visible tokens. Self-attention over 157 tokens instead of 1568 costs about 1% of the full attention.", ["vis", "xenc"], ["vx"]),
      S("Predict the masked representations", "The predictor gets the context features plus one <b>learnable mask token per target position</b>, each tagged with that position's 3D embedding. Its self-attention lets the mask tokens read the context, and it outputs $\\hat s_y$ for every masked token.", ["xenc", "pred"], ["xp"]),
      S("Compute targets (no gradient)", "The y-encoder (EMA weights) sees the <b>full</b> clip. Its outputs at the masked positions, layer-normalized, become the targets $s_y$. Running under <code>torch.no_grad()</code> means no gradient ever flows here.", ["full", "yenc", "tgt"], ["fy", "yt"]),
      S("L1 loss in latent space", "$\\mathcal L=\\frac1{|M|}\\sum_{i\\in M}\\|\\hat s_{y,i}-s_{y,i}\\|_1$. No pixels are involved anywhere.", ["pred", "tgt", "loss"], ["pl", "tl"]),
      S("Backpropagate into θ and φ only", "Gradients update the predictor and the context encoder. The target branch is a constant (stop-grad), so the loss can't be minimized by making the targets trivial.", ["loss", "pred", "xenc", "grad"], []),
      S("EMA update of the target encoder", "$\\bar\\theta\\leftarrow\\tau\\bar\\theta+(1-\\tau)\\theta$ with τ rising from 0.998 to 1.0. The teacher slowly absorbs what the student learned, so the targets get gradually more informative. Then repeat for ~90k iterations.", ["xenc", "yenc", "ema"], []),
    ], { autoplayMs: 4200 });
  })();

  /* ======================================================================
     4. Mask lab
     ====================================================================== */
  (function masks() {
    const TT = 8, G = 14; let kind = "short", mask = null, ctx, playing = true, seed = 1;
    function block(r, scale) {
      const area = scale * G * G, ar = Math.exp(Math.log(.75) + r() * (Math.log(1.5) - Math.log(.75)));
      const h = T.clamp(Math.round(Math.sqrt(area * ar)), 1, G), w = T.clamp(Math.round(Math.sqrt(area / ar)), 1, G);
      const y = Math.floor(r() * (G - h + 1)), x = Math.floor(r() * (G - w + 1));
      return [y, x, h, w];
    }
    function sample() {
      const r = T.rng(seed), m = Array.from({ length: TT }, () => Array.from({ length: G }, () => new Array(G).fill(false)));
      const spatial = Array.from({ length: G }, () => new Array(G).fill(false));
      if (kind === "short" || kind === "long") {
        const [n, sc] = kind === "short" ? [8, .15] : [2, .7];
        for (let k = 0; k < n; k++) { const [y, x, h, w] = block(r, sc); for (let i = y; i < y + h; i++) for (let j = x; j < x + w; j++) spatial[i][j] = true; }
        for (let t = 0; t < TT; t++) for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) m[t][i][j] = spatial[i][j];
      } else if (kind === "random") {
        for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) spatial[i][j] = r() < .9;
        for (let t = 0; t < TT; t++) for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) m[t][i][j] = spatial[i][j];
      } else {
        const hide = new Set(); while (hide.size < 6) hide.add(Math.floor(r() * TT));
        for (let t = 0; t < TT; t++) for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) m[t][i][j] = hide.has(t);
      }
      mask = m;
      const tot = TT * G * G, mk = m.flat(2).filter(Boolean).length;
      $("maskStats").innerHTML = [["masked ratio", (100 * mk / tot).toFixed(1) + "%"], ["context tokens", tot - mk], ["target tokens", mk], ["encoder attention cost vs full", (100 * ((tot - mk) / tot) ** 2).toFixed(2) + "%"]]
        .map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
      $("maskNote").innerHTML = {
        short: "<b>Short-range:</b> many small holes. The model must infer local content (a hand, part of an object) from nearby context.",
        long: "<b>Long-range:</b> two huge blocks cover most of the frame. The model must infer global scene content and motion from a small sliver.",
        random: "<b>Random tubes</b> (VideoMAE-style): hidden spots are scattered, so most hidden tokens have a visible neighbour. That's easier and less semantic; V-JEPA's ablations favoured multi-block masks.",
        frame: "<b>Random frames ✗:</b> whole frames are hidden, but the neighbouring frames are visible and almost identical, so the model can just interpolate. Trivial and uninformative. This is why V-JEPA masks tubes through time.",
      }[kind];
    }
    function frame(c, x0, y0, S, t, time) {
      // synthetic video: background stripes, a moving ball, a rotating bar
      c.fillStyle = "#13203a"; c.fillRect(x0, y0, S, S);
      for (let k = 0; k < 6; k++) { c.fillStyle = k % 2 ? "#182a4a" : "#1b3157"; c.fillRect(x0, y0 + k * S / 6, S, S / 12); }
      const ph = time + t * .25;
      c.fillStyle = "#34d399"; c.fillRect(x0, y0 + S * .8, S, S * .2);
      c.fillStyle = "#f5a524"; c.beginPath(); c.arc(x0 + S * (.15 + .7 * ((Math.sin(ph) + 1) / 2)), y0 + S * (.65 - .35 * Math.abs(Math.sin(ph * 2))), S * .08, 0, 7); c.fill();
      c.save(); c.translate(x0 + S * .3, y0 + S * .3); c.rotate(ph * 1.3); c.fillStyle = "#a78bfa"; c.fillRect(-S * .14, -S * .03, S * .28, S * .06); c.restore();
    }
    let tm = 0;
    function draw() {
      const c = ctx; if (!c || !mask) return; c.clearRect(0, 0, c.W, c.H);
      const cols = 4, gap = 10, S = Math.min((c.W - gap * (cols - 1)) / cols, (c.H - 40) / 2), cs = S / G;
      for (let t = 0; t < TT; t++) {
        const x0 = (t % cols) * (S + gap), y0 = 18 + Math.floor(t / cols) * (S + 18);
        frame(c, x0, y0, S, t, tm);
        for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) if (mask[t][i][j]) { c.fillStyle = "rgba(7,11,20,.82)"; c.fillRect(x0 + j * cs, y0 + i * cs, cs, cs); }
        c.strokeStyle = "rgba(34,211,238,.12)";
        for (let k = 0; k <= G; k++) { c.beginPath(); c.moveTo(x0 + k * cs, y0); c.lineTo(x0 + k * cs, y0 + S); c.moveTo(x0, y0 + k * cs); c.lineTo(x0 + S, y0 + k * cs); c.stroke(); }
        c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText(`tubelet t=${t} (frames ${2 * t},${2 * t + 1})`, x0, y0 - 5);
      }
    }
    T.fitCanvas($("maskCanvas"), .55, c => { ctx = c; draw(); }, 520);
    T.tabs($("maskPick"), v => { kind = v; sample(); draw(); });
    $("maskNew").onclick = () => { seed++; sample(); draw(); };
    $("maskPlay").onchange = e => (playing = e.target.checked);
    T.animate($("maskCanvas"), dt => { if (playing) { tm += dt * 1.2; draw(); } });
  })();

  /* ======================================================================
     5. EMA demo
     ====================================================================== */
  (function ema() {
    let tau = .99, seed = 1, ctx;
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const r = T.rng(seed), n = 600, on = [], tg = []; let th = 0, tb = 0;
      for (let i = 0; i < n; i++) { th += .004 * (2 - th) + r.normal() * .08; tb = tau * tb + (1 - tau) * th; on.push(th); tg.push(tb); }
      const lo = Math.min(...on, ...tg), hi = Math.max(...on, ...tg), X = i => 30 + i / n * (c.W - 40), Y = v => c.H - 20 - (v - lo) / (hi - lo + 1e-9) * (c.H - 34);
      [[on, "#34d399", 1.2], [tg, "#a78bfa", 2.8]].forEach(([a, col, lw]) => { c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); a.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v)))); c.stroke(); });
      c.lineWidth = 1; c.fillStyle = "#93a3c0"; c.font = "11px JetBrains Mono";
      c.fillText(`τ = ${tau}   effective window ≈ ${Math.round(1 / (1 - tau))} steps`, 34, 14); c.fillText("training step →", c.W - 120, c.H - 4);
    }
    T.fitCanvas($("emaCanvas"), .28, c => { ctx = c; draw(); }, 230);
    T.slider("emaT", v => { tau = v; draw(); }, v => v.toFixed(3));
    $("emaNew").onclick = () => { seed++; draw(); };
  })();

  /* ======================================================================
     6. Calculator
     ====================================================================== */
  function vjCalc() {
    const F = +$("vjF").value || 16, R = +$("vjR").value || 224, tt = +$("vjTt").value || 2, p = +$("vjP").value || 16, m = +$("vjM").value;
    const nt = Math.floor(F / tt), ns = Math.floor(R / p), N = nt * ns * ns, vis = Math.round(N * (1 - m));
    $("vjStats").innerHTML = [["token grid", `${nt}×${ns}×${ns}`], ["total tokens", N], ["visible (context)", vis], ["targets", N - vis],
      ["x-encoder attn cost vs full", (100 * (vis / N) ** 2).toFixed(2) + "%"], ["x-encoder MLP cost vs full", (100 * vis / N).toFixed(1) + "%"]]
      .map(([l, v]) => `<div class="stat"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");
  }
  ["vjF", "vjR", "vjTt", "vjP"].forEach(id => $(id).addEventListener("input", vjCalc));
  T.slider("vjM", vjCalc, v => Math.round(v * 100) + "%");

  /* ======================================================================
     7. Attentive probe
     ====================================================================== */
  (function probe() {
    let task = "motion", ctx;
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const F = 4, G = 7, fw = (c.W - 140) / F, s = Math.min(fw / (G + 1), (c.H - 40) / G), qx = 50, qy = c.H / 2;
      const objPos = f => [1 + f * 1.4, 3];          // object moving left→right
      const W = [];
      for (let f = 0; f < F; f++) for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
        const [ox, oy] = objPos(f), d = Math.hypot(j - ox, i - oy);
        let w = task === "motion" ? Math.exp(-d * d / 1.2) * (f === 0 || f === F - 1 ? 1.4 : 1) : Math.exp(-d * d / 2.5) * (f === 1 ? 1.5 : .6);
        W.push({ f, i, j, w });
      }
      const sum = W.reduce((a, x) => a + x.w, 0); W.forEach(x => (x.w /= sum));
      const mx = Math.max(...W.map(x => x.w));
      W.sort((a, b) => a.w - b.w).forEach(({ f, i, j, w }) => {
        const x = 120 + f * fw + j * s, y = 20 + i * s;
        c.fillStyle = T.heat(w / mx, "o"); c.fillRect(x, y, s - 2, s - 2);
        if (w / mx > .45) { c.strokeStyle = T.rgba("q", .15 + .6 * w / mx); c.lineWidth = 1 + 3 * w / mx; c.beginPath(); c.moveTo(qx + 14, qy); c.lineTo(x + s / 2, y + s / 2); c.stroke(); c.lineWidth = 1; }
      });
      for (let f = 0; f < F; f++) { c.fillStyle = "#93a3c0"; c.font = "10px JetBrains Mono"; c.fillText("frame " + f, 120 + f * fw, 14); }
      c.fillStyle = "#f5a524"; c.beginPath(); c.arc(qx, qy, 14, 0, 7); c.fill(); c.fillStyle = "#1a1205"; c.font = "600 12px Inter"; c.textAlign = "center"; c.fillText("q", qx, qy + 4); c.textAlign = "left";
      c.fillStyle = "#93a3c0"; c.fillText("learned query", qx - 40, qy + 32);
      $("probeNote").innerHTML = task === "motion"
        ? "For a motion question, the learned query attends to the object's tokens <b>across all frames</b>, especially the first and last, which is exactly the evidence for 'left → right'. Average pooling would dilute this signal with 190 irrelevant background tokens."
        : "For an appearance question, one clear view of the object is enough, so attention concentrates on the object in a single frame. The same frozen features serve both tasks, and only the 1-layer probe changes.";
    }
    T.fitCanvas($("probeCanvas"), .32, c => { ctx = c; draw(); }, 270);
    T.tabs($("probePick"), v => { task = v; draw(); });
  })();

  /* ======================================================================
     8. CEM planning in a toy latent space
     ====================================================================== */
  (function cem() {
    const H = 10, AMAX = .12, wall = { x: 0, y: 0, r: .55 }; let ctx, s, goal, mu, sig, samples = [], elites = [], trail = [], running = false, tAcc = 0;
    const r = T.rng(7);
    function resetGoal() { s = [-1.6, -.2 + (r() - .5)]; goal = [1.5, (r() - .5) * 1.6]; trail = [s.slice()]; mu = Array.from({ length: H }, () => [0, 0]); sig = Array.from({ length: H }, () => [.1, .1]); samples = []; elites = []; }
    const pred = (z, a) => [z[0] + T.clamp(a[0], -AMAX, AMAX), z[1] + T.clamp(a[1], -AMAX, AMAX)];   // learned predictor stand-in
    function energy(path) {
      const e = path[path.length - 1]; let cost = Math.abs(e[0] - goal[0]) + Math.abs(e[1] - goal[1]);
      path.forEach(p => { const d = Math.hypot(p[0] - wall.x, p[1] - wall.y); if (d < wall.r) cost += 3 * (wall.r - d) + 1; });
      return cost;
    }
    function planIter() {
      const N = +$("cemN").value, cand = [];
      for (let k = 0; k < N; k++) {
        const acts = mu.map((m, h) => [m[0] + sig[h][0] * r.normal(), m[1] + sig[h][1] * r.normal()]);
        let z = s.slice(); const path = [z];
        acts.forEach(a => { z = pred(z, a); path.push(z); });
        cand.push({ acts, path, e: energy(path) });
      }
      cand.sort((a, b) => a.e - b.e);
      elites = cand.slice(0, Math.max(4, Math.round(N * .1))); samples = cand;
      mu = mu.map((_, h) => [T.mean(elites.map(c => c.acts[h][0])), T.mean(elites.map(c => c.acts[h][1]))]);
      sig = sig.map((_, h) => [Math.sqrt(T.variance(elites.map(c => c.acts[h][0]))) + .01, Math.sqrt(T.variance(elites.map(c => c.acts[h][1]))) + .01]);
    }
    function act() {
      s = pred(s, mu[0]); trail.push(s.slice());
      mu = mu.slice(1).concat([[0, 0]]); sig = sig.map(x => [Math.max(x[0], .06), Math.max(x[1], .06)]);
      if (Math.hypot(s[0] - goal[0], s[1] - goal[1]) < .08 || trail.length > 80) running = false;
    }
    function draw() {
      const c = ctx; if (!c) return; c.clearRect(0, 0, c.W, c.H);
      const sc = Math.min(c.W / 4.4, c.H / 3), X = x => c.W / 2 + x * sc, Y = y => c.H / 2 - y * sc;
      const g = c.createRadialGradient(X(wall.x), Y(wall.y), 0, X(wall.x), Y(wall.y), wall.r * sc);
      g.addColorStop(0, "rgba(251,113,133,.5)"); g.addColorStop(1, "rgba(251,113,133,.05)");
      c.fillStyle = g; c.beginPath(); c.arc(X(wall.x), Y(wall.y), wall.r * sc, 0, 7); c.fill();
      samples.forEach(cd => { c.strokeStyle = "rgba(147,163,192,.08)"; c.beginPath(); cd.path.forEach((p, i) => (i ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1])))); c.stroke(); });
      elites.forEach(cd => { c.strokeStyle = "rgba(52,211,153,.45)"; c.beginPath(); cd.path.forEach((p, i) => (i ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1])))); c.stroke(); });
      c.strokeStyle = "#f5a524"; c.lineWidth = 2.5; c.beginPath(); trail.forEach((p, i) => (i ? c.lineTo(X(p[0]), Y(p[1])) : c.moveTo(X(p[0]), Y(p[1])))); c.stroke(); c.lineWidth = 1;
      c.fillStyle = "#34d399"; c.beginPath(); c.arc(X(goal[0]), Y(goal[1]), 9, 0, 7); c.fill();
      c.fillStyle = "#e6ecf7"; c.font = "11px JetBrains Mono"; c.fillText("goal embedding s_g", X(goal[0]) - 50, Y(goal[1]) - 14);
      c.fillStyle = "#f5a524"; c.beginPath(); c.arc(X(s[0]), Y(s[1]), 7, 0, 7); c.fill();
      c.fillStyle = "#93a3c0"; c.fillText(`step ${trail.length - 1}   ‖s − s_g‖₁ = ${(Math.abs(s[0] - goal[0]) + Math.abs(s[1] - goal[1])).toFixed(3)}   horizon H = ${H}`, 10, 16);
    }
    resetGoal();
    T.fitCanvas($("cemCanvas"), .5, c => { ctx = c; draw(); }, 350);
    T.slider("cemN", () => {});
    $("cemRun").onclick = () => { if (!running) { if (Math.hypot(s[0] - goal[0], s[1] - goal[1]) < .08) resetGoal(); running = true; } };
    $("cemGoal").onclick = () => { running = false; resetGoal(); draw(); };
    T.animate($("cemCanvas"), dt => {
      if (!running) return; tAcc += dt;
      if (tAcc > .12) { tAcc = 0; for (let k = 0; k < 3; k++) planIter(); act(); draw(); }
    });
  })();
})();
