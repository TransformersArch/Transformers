/* Tiny GPT trainer core.
 * Runs as a Web Worker (preferred) or, if workers are unavailable (e.g. file://), on the main thread.
 * Protocol (messages in):  init {text, cfg, lr, B, wd, seed} · start · pause · step {n} · set {lr,B}
 *                           sample {prompt, n, temp, id} · probe {prompt, temp} · attn {text} · emb
 * Messages out: ready {params, vocab, chars} · progress {step, loss, val, gn, ms, tokens} · sample {text, id}
 *               probe {probs, chars} · attn {maps, L, H, Tn, chars} · emb {wte, d, chars} · error {msg}
 */
(function (root) {
  function createCore(post) {
    let model = null, data = null, split = 0, running = false, step = 0, lr = 3e-3, B = 8, tokens = 0;
    let r = Math.random, emaLoss = null, timer = 0;

    function valLoss() {
      if (!model) return null;
      const T = model.cfg.ctx, n = data.ids.length, vb = 8;
      if (n - split < T + 2) return null;
      const x = new Int32Array(vb * T), y = new Int32Array(vb * T);
      const vr = tinyRng(12345);           // fixed validation windows -> smooth curve
      for (let b = 0; b < vb; b++) { const s = split + Math.floor(vr() * (n - split - T - 1)); for (let t = 0; t < T; t++) { x[b * T + t] = data.ids[s + t]; y[b * T + t] = data.ids[s + t + 1]; } }
      const logits = model.forward(x, vb, T, false);
      return TinyGPT.crossEntropy(logits, y, vb * T, model.cfg.vocab).loss;
    }
    function trainBatch() {
      const T = model.cfg.ctx, x = new Int32Array(B * T), y = new Int32Array(B * T), hi = Math.max(T + 2, split);
      for (let b = 0; b < B; b++) { const s = Math.floor(r() * (hi - T - 1)); for (let t = 0; t < T; t++) { x[b * T + t] = data.ids[s + t]; y[b * T + t] = data.ids[s + t + 1]; } }
      return { x, y };
    }
    function doSteps(n) {
      const t0 = performance.now(); let last = null;
      for (let i = 0; i < n; i++) {
        const { x, y } = trainBatch();
        // cosine-free simple schedule: short warm-up, then constant
        const lrNow = lr * Math.min(1, (step + 1) / 30);
        last = model.trainStep(x, y, B, model.cfg.ctx, lrNow);
        step++; tokens += B * model.cfg.ctx;
        emaLoss = emaLoss == null ? last.loss : .9 * emaLoss + .1 * last.loss;
      }
      const ms = (performance.now() - t0) / n;
      post({ type: "progress", step, loss: last.loss, ema: emaLoss, gn: last.gradNorm, ms, tokens, val: step % 20 === 0 || n > 1 ? valLoss() : null });
    }
    function loop() {
      if (!running) return;
      const t0 = performance.now(); let k = 0;
      // do as many steps as fit in ~60ms, then yield
      while (performance.now() - t0 < 60 && k < 40) { doSteps(1); k++; }
      timer = setTimeout(loop, 0);
    }
    const H = {
      init(m) {
        running = false; clearTimeout(timer);
        data = new CharData(m.text);
        split = Math.floor(data.ids.length * 0.9);
        lr = m.lr; B = m.B; step = 0; tokens = 0; emaLoss = null; r = tinyRng(m.seed || 7);
        model = new TinyGPT(Object.assign({}, m.cfg, { vocab: data.vocab, seed: m.seed || 1 }));
        post({ type: "ready", params: model.numParams(), vocab: data.vocab, chars: data.chars, n: data.ids.length, val0: valLoss() });
      },
      start() { if (model && !running) { running = true; loop(); } },
      pause() { running = false; clearTimeout(timer); },
      step(m) { if (model) doSteps(m.n || 1); },
      set(m) { if (m.lr) lr = m.lr; if (m.B) B = m.B; },
      sample(m) {
        if (!model) return;
        let ids = data.encode(m.prompt || "");
        if (!ids.length) ids = [data.ids[Math.floor(Math.random() * split)]];
        const out = model.generate(ids, m.n || 200, m.temp || 0.8);
        post({ type: "sample", text: data.decode(out), promptLen: ids.length, id: m.id });
      },
      probe(m) {
        if (!model) return;
        let ids = data.encode(m.prompt || ""); if (!ids.length) ids = [0];
        const p = model.nextProbs(ids, m.temp || 1);
        post({ type: "probe", probs: Array.from(p), chars: data.chars });
      },
      attn(m) {
        if (!model) return;
        const ids = data.encode(m.text || "").slice(0, model.cfg.ctx); if (ids.length < 2) return;
        model.forward(Int32Array.from(ids), 1, ids.length, true);
        post({ type: "attn", maps: model.attnMaps.map(a => Array.from(a)), L: model.cfg.layers, H: model.cfg.heads, Tn: ids.length, text: data.decode(ids) });
      },
      emb() {
        if (!model) return;
        post({ type: "emb", wte: Array.from(model.params.wte), d: model.cfg.d, chars: data.chars });
      },
    };
    return function handle(m) {
      try { H[m.type] && H[m.type](m); } catch (e) { post({ type: "error", msg: String(e && e.message || e) }); }
    };
  }

  const isWorker = typeof WorkerGlobalScope !== "undefined" && root instanceof WorkerGlobalScope;
  if (isWorker) {
    importScripts("tinygpt-engine.js");
    const handle = createCore(m => root.postMessage(m));
    root.onmessage = e => handle(e.data);
  } else {
    root.createTinyCore = createCore;
  }
})(typeof self !== "undefined" ? self : this);
