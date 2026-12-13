/* capacity.js — capacity-planning calculators. Mount with <div data-cap="serve|train|kv|gen"></div> */
(function () {
  "use strict";
  const GPUS = {
    h100: { n: "H100 SXM 80GB", mem: 80, bw: 3.35, tf: 989 },
    h200: { n: "H200 141GB", mem: 141, bw: 4.8, tf: 989 },
    b200: { n: "B200 192GB", mem: 192, bw: 8, tf: 2250 },
    a100: { n: "A100 80GB", mem: 80, bw: 2.0, tf: 312 },
    l40s: { n: "L40S 48GB", mem: 48, bw: .864, tf: 362 },
    r4090: { n: "RTX 4090 24GB", mem: 24, bw: 1.0, tf: 165 },
  };
  const gpuOpts = sel => Object.entries(GPUS).map(([k, g]) => `<option value="${k}" ${k === sel ? "selected" : ""}>${g.n}</option>`).join("");
  const stat = (l, v, c = "") => `<div class="stat"><div class="label">${l}</div><div class="value ${c}">${v}</div></div>`;
  const GB = 1e9;
  const fmtT = s => (s < 1 ? (s * 1000).toFixed(0) + " ms" : s < 120 ? s.toFixed(1) + " s" : s < 7200 ? (s / 60).toFixed(1) + " min" : s < 172800 ? (s / 3600).toFixed(1) + " h" : (s / 86400).toFixed(1) + " days");

  const MODELS = {
    "8b": { N: 8, L: 32, kv: 8, hd: 128, label: "Llama-3 8B" },
    "70b": { N: 70.6, L: 80, kv: 8, hd: 128, label: "Llama-3 70B" },
    "405b": { N: 405, L: 126, kv: 8, hd: 128, label: "Llama-3.1 405B" },
    "7bmha": { N: 6.7, L: 32, kv: 32, hd: 128, label: "Llama-2 7B (MHA)" },
  };

  /* ------------------------------------------------------------------ serve */
  function serve(el) {
    el.innerHTML = `
      <div class="controls btn-group">${Object.entries(MODELS).map(([k, m]) => `<button class="btn" data-m="${k}">${m.label}</button>`).join("")}</div>
      <div class="cap-grid">
        <label>params (B)<input type="number" data-k="N" value="70.6" step="0.1"></label>
        <label>layers<input type="number" data-k="L" value="80"></label>
        <label>KV heads<input type="number" data-k="kv" value="8"></label>
        <label>head dim<input type="number" data-k="hd" value="128"></label>
        <label>weight precision<select data-k="wp"><option value="2">BF16 (2 B)</option><option value="1">FP8 / INT8 (1 B)</option><option value="0.56" selected>INT4 + scales (~0.56 B)</option></select></label>
        <label>KV-cache precision<select data-k="kp"><option value="2" selected>BF16</option><option value="1">FP8</option></select></label>
        <label>tokens per request (prompt + output)<input type="number" data-k="ctx" value="8192"></label>
        <label>concurrent requests<input type="number" data-k="B" value="32"></label>
        <label>prompt length (for TTFT)<input type="number" data-k="pl" value="2000"></label>
        <label>GPU<select data-k="gpu">${gpuOpts("h100")}</select></label>
        <label>number of GPUs (tensor parallel)<input type="number" data-k="g" value="2"></label>
      </div>
      <div class="stat-row" data-out></div><div data-bars></div><div class="verdict" data-v></div>`;
    const v = k => { const e = el.querySelector(`[data-k="${k}"]`); return e.tagName === "SELECT" && k === "gpu" ? e.value : +e.value; };
    function calc() {
      const N = v("N") * 1e9, L = v("L"), kv = v("kv"), hd = v("hd"), wp = v("wp"), kp = v("kp"), ctx = v("ctx"), B = Math.max(1, v("B")), g = Math.max(1, v("g")), G = GPUS[v("gpu")], pl = v("pl");
      const W = N * wp, kvTok = 2 * L * kv * hd * kp, kvSeq = kvTok * ctx, KV = kvSeq * B, act = .08 * (W + KV) + 2 * GB * g;
      const need = W + KV + act, have = G.mem * GB * g;
      const bw = G.bw * 1e12 * g * .7, fl = G.tf * 1e12 * g * .45;     // achievable ~70% bandwidth, ~45% MFU
      const avgKV = kvTok * ctx / 2;                                     // on average sequences are half-full
      const tMem = (W + B * avgKV) / bw, tCmp = 2 * N * B / fl, step = Math.max(tMem, tCmp);
      const maxB = Math.max(0, Math.floor((have * .92 - W - 2 * GB * g) / kvSeq));
      el.querySelector("[data-out]").innerHTML = stat("weights", T.fmtBytes(W)) + stat("KV per token", T.fmtBytes(kvTok)) + stat("KV per request", T.fmtBytes(kvSeq)) + stat("KV total", T.fmtBytes(KV)) +
        stat("memory needed", T.fmtBytes(need), need > have ? "r" : "o") + stat("memory available", T.fmtBytes(have)) +
        stat("decode speed / user", (1 / step).toFixed(1) + " tok/s", "q") + stat("aggregate throughput", Math.round(B / step).toLocaleString() + " tok/s", "o") +
        stat("time-to-first-token", fmtT(2 * N * pl / fl)) + stat("max concurrent (this ctx)", maxB.toLocaleString()) + stat("bottleneck", tMem > tCmp ? "memory BW" : "compute");
      T.bars(el.querySelector("[data-bars]"), [{ label: "weights", value: W, text: T.fmtBytes(W), hue: "b" }, { label: "KV cache", value: KV, text: T.fmtBytes(KV), hue: "q" }, { label: "activ.+runtime", value: act, text: T.fmtBytes(act), hue: "v" }, { label: "GPU memory", value: have, text: T.fmtBytes(have), hue: "o" }], { max: Math.max(need, have) });
      const vd = el.querySelector("[data-v]");
      vd.className = "verdict " + (need > have ? "bad" : "ok");
      vd.innerHTML = need > have
        ? `✗ <b>Doesn't fit.</b> You need about <b>${Math.ceil(need / (G.mem * GB))}</b> × ${G.n}. Options: quantize the weights (INT4 saves ~3.5× vs BF16), use an FP8 KV cache (2×), cut concurrency to ≤ ${maxB}, or shorten the context.`
        : `✓ <b>Fits</b> with ${T.fmtBytes(have - need)} spare. Decode is ${tMem > tCmp ? "<b>memory-bandwidth bound</b>: more concurrency raises throughput almost for free until compute saturates at batch ≈ " + Math.round(B * tMem / tCmp) : "<b>compute bound</b>: adding users now slows everyone down"}. Rule of thumb: keep ≥20% headroom for traffic spikes.`;
    }
    el.querySelectorAll("input,select").forEach(i => i.addEventListener("input", calc));
    el.querySelectorAll("[data-m]").forEach(b => (b.onclick = () => { const m = MODELS[b.dataset.m]; ["N", "L", "kv", "hd"].forEach(k => (el.querySelector(`[data-k="${k}"]`).value = m[k])); calc(); }));
    calc();
  }

  /* ------------------------------------------------------------------ train */
  function train(el) {
    el.innerHTML = `
      <div class="cap-grid">
        <label>params N (B)<input type="number" data-k="N" value="8" step="0.5"></label>
        <label>training tokens D (B)<input type="number" data-k="D" value="160"></label>
        <label>GPU<select data-k="gpu">${gpuOpts("h100")}</select></label>
        <label>number of GPUs<input type="number" data-k="g" value="256"></label>
        <label>MFU % (model FLOPs utilisation)<input type="number" data-k="mfu" value="40"></label>
        <label>$ per GPU-hour<input type="number" data-k="usd" value="2.5" step="0.1"></label>
      </div>
      <div class="controls"><button class="btn" data-a="chin">Set D = 20·N (Chinchilla-optimal)</button><button class="btn" data-a="over">Set D = 200·N (over-trained, Llama-style)</button></div>
      <div class="stat-row" data-out></div><div class="verdict" data-v></div>`;
    const q = k => el.querySelector(`[data-k="${k}"]`);
    function calc() {
      const N = +q("N").value * 1e9, D = +q("D").value * 1e9, G = GPUS[q("gpu").value], g = Math.max(1, +q("g").value), mfu = (+q("mfu").value || 40) / 100, usd = +q("usd").value;
      const F = 6 * N * D, sec = F / (G.tf * 1e12 * mfu * g), gh = sec * g / 3600, states = 16 * N;
      el.querySelector("[data-out]").innerHTML = stat("total compute 6ND", F.toExponential(2) + " FLOP") + stat("tokens / param", (D / N).toFixed(0)) + stat("wall-clock", fmtT(sec), "q") + stat("GPU-hours", Math.round(gh).toLocaleString()) +
        stat("compute cost", "$" + Math.round(gh * usd).toLocaleString(), "o") + stat("weights+grads+Adam", T.fmtBytes(states)) + stat("min GPUs just for states", Math.ceil(states / (G.mem * GB * .8)));
      const r = D / N, vd = el.querySelector("[data-v]");
      vd.className = "verdict ok";
      vd.innerHTML = r < 15 ? "⚠ <b>Under-trained</b> for its size: the same compute would give a better model if it went into a smaller model trained on more tokens (Chinchilla, Hoffmann et al., 2022)."
        : r < 40 ? "✓ Near <b>compute-optimal</b> (~20 tokens/param): the best loss for this training budget."
        : "✓ <b>Over-trained</b> on purpose. That's more training compute than optimal, but the resulting small model is much cheaper to <i>serve</i>. Llama 3 8B saw ~15T tokens (~1 900 tokens/param).";
    }
    el.querySelectorAll("input,select").forEach(i => i.addEventListener("input", calc));
    el.querySelector('[data-a="chin"]').onclick = () => { q("D").value = +q("N").value * 20; calc(); };
    el.querySelector('[data-a="over"]').onclick = () => { q("D").value = +q("N").value * 200; calc(); };
    calc();
  }

  /* ------------------------------------------------------------------ kv */
  function kv(el) {
    el.innerHTML = `
      <div class="cap-grid">
        <label>layers<input type="number" data-k="L" value="32"></label>
        <label>query heads<input type="number" data-k="h" value="32"></label>
        <label>KV heads<input type="number" data-k="kv" value="8"></label>
        <label>head dim<input type="number" data-k="hd" value="128"></label>
        <label>bytes / value<select data-k="b"><option value="2">BF16</option><option value="1">FP8</option><option value="0.5">INT4</option></select></label>
        <label>context length<input type="number" data-k="n" value="32768"></label>
        <label>free GPU memory for KV (GB)<input type="number" data-k="free" value="40"></label>
      </div><div class="stat-row" data-out></div><div data-bars></div>`;
    const q = k => +el.querySelector(`[data-k="${k}"]`).value;
    function calc() {
      const L = q("L"), h = q("h"), k = Math.max(1, q("kv")), hd = q("hd"), b = q("b"), n = q("n"), free = q("free") * GB;
      const per = (heads) => 2 * L * heads * hd * b;
      const tokG = per(k), tokM = per(h), tok1 = per(1);
      el.querySelector("[data-out]").innerHTML = stat("KV / token", T.fmtBytes(tokG)) + stat("KV / sequence", T.fmtBytes(tokG * n), "q") + stat("max sequences", Math.floor(free / (tokG * n)).toLocaleString(), "o") +
        stat("total tokens cacheable", T.fmtBig(free / tokG)) + stat("saving vs MHA", (h / k).toFixed(1) + "×");
      T.bars(el.querySelector("[data-bars]"), [{ label: "MHA", value: tokM * n, text: T.fmtBytes(tokM * n) + "/seq", hue: "r" }, { label: `GQA (${k} KV)`, value: tokG * n, text: T.fmtBytes(tokG * n) + "/seq", hue: "q" }, { label: "MQA", value: tok1 * n, text: T.fmtBytes(tok1 * n) + "/seq", hue: "o" }], { max: tokM * n });
    }
    el.querySelectorAll("input,select").forEach(i => i.addEventListener("input", calc));
    calc();
  }

  /* ------------------------------------------------------------------ gen */
  function gen(el) {
    const PRE = {
      img: { P: 12, tok: 4096, steps: 28, cfg: false, label: "12B image DiT · 1024² (4 096 tokens) · 28 steps · guidance-distilled" },
      sd: { P: 2.6, tok: 4096, steps: 30, cfg: true, label: "2.6B image model · 1024² · 30 steps · CFG" },
      vid: { P: 13, tok: 111600, steps: 50, cfg: true, label: "13B video DiT · 5 s 720p (~112k tokens) · 50 steps · CFG" },
    };
    el.innerHTML = `
      <div class="controls btn-group">${Object.entries(PRE).map(([k, p]) => `<button class="btn" data-p="${k}">${p.label}</button>`).join("")}</div>
      <div class="cap-grid">
        <label>denoiser params (B)<input type="number" data-k="P" value="12" step="0.1"></label>
        <label>tokens per sample<input type="number" data-k="tok" value="4096"></label>
        <label>sampling steps<input type="number" data-k="steps" value="28"></label>
        <label>CFG (2 passes / step)<select data-k="cfg"><option value="0">no</option><option value="1">yes</option></select></label>
        <label>GPU<select data-k="gpu">${gpuOpts("h100")}</select></label>
        <label>MFU %<input type="number" data-k="mfu" value="40"></label>
      </div><div class="stat-row" data-out></div><div class="verdict" data-v></div>`;
    const q = k => el.querySelector(`[data-k="${k}"]`);
    function calc() {
      const P = +q("P").value * 1e9, n = +q("tok").value, steps = +q("steps").value, cfg = q("cfg").value === "1" ? 2 : 1, G = GPUS[q("gpu").value], mfu = (+q("mfu").value || 40) / 100;
      const d = 4096 * Math.pow(P / 8e9, .4), L = Math.max(1, P / (12 * d * d));
      const lin = 2 * P * n, attn = 4 * L * n * n * d, fwd = lin + attn, total = fwd * steps * cfg, sec = total / (G.tf * 1e12 * mfu);
      el.querySelector("[data-out]").innerHTML = stat("FLOPs / forward", fwd.toExponential(2)) + stat("attention share", (100 * attn / fwd).toFixed(0) + "%", attn > lin ? "r" : "") + stat("forward passes", steps * cfg) +
        stat("FLOPs / sample", total.toExponential(2)) + stat("time / sample (1 GPU)", fmtT(sec), "q") + stat("samples / GPU-hour", (3600 / sec).toFixed(sec > 3600 ? 2 : 0), "o");
      const vd = el.querySelector("[data-v]"); vd.className = "verdict ok";
      vd.innerHTML = attn > lin
        ? "Attention dominates. Cost grows with tokens², so halving resolution or duration saves ~4× on attention. Video models use sequence parallelism across GPUs and sparse or windowed attention for this reason."
        : "Linear layers dominate. The biggest levers are fewer steps (step distillation, LCM, rectified-flow students reach 1–8 steps), dropping CFG via guidance distillation (2×), and FP8 (≈2×).";
    }
    el.querySelectorAll("input,select").forEach(i => i.addEventListener("input", calc));
    el.querySelectorAll("[data-p]").forEach(b => (b.onclick = () => { const p = PRE[b.dataset.p]; q("P").value = p.P; q("tok").value = p.tok; q("steps").value = p.steps; q("cfg").value = p.cfg ? "1" : "0"; calc(); }));
    calc();
  }

  const MOUNT = { serve, train, kv, gen };
  const boot = () => document.querySelectorAll("[data-cap]").forEach(el => { if (!el.dataset.mounted && MOUNT[el.dataset.cap]) { el.dataset.mounted = 1; MOUNT[el.dataset.cap](el); } });
  // deferred scripts run while readyState is "interactive", before DOMContentLoaded; wait for common.js (window.T) too
  if (document.readyState === "loading" || !window.T) document.addEventListener("DOMContentLoaded", boot); else boot();
})();
