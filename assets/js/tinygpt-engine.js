/* ==========================================================================
   tinygpt-engine.js — a complete GPT (decoder-only Transformer) with manual
   backpropagation, written in plain JavaScript. Character-level.
   Pre-LN blocks: x += Attn(LN(x)); x += MLP(LN(x)); final LN; linear head.
   Works in a Web Worker (importScripts) or on the main thread / Node.
   ========================================================================== */
(function (root) {
  "use strict";

  function rng(seed) {
    let a = seed >>> 0;
    const r = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    r.normal = () => { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    return r;
  }

  /* C[n×m] (+)= A[n×k] · B[k×m] */
  function matmul(C, A, B, n, k, m, accumulate) {
    if (!accumulate) C.fill(0);
    for (let i = 0; i < n; i++) {
      const ci = i * m, ai = i * k;
      for (let p = 0; p < k; p++) {
        const a = A[ai + p]; if (a === 0) continue;
        const bp = p * m;
        for (let j = 0; j < m; j++) C[ci + j] += a * B[bp + j];
      }
    }
  }
  /* dA[n×k] += dC[n×m] · Bᵀ */
  function matmulBackA(dA, dC, B, n, k, m) {
    for (let i = 0; i < n; i++) {
      const ci = i * m, ai = i * k;
      for (let p = 0; p < k; p++) {
        let s = 0; const bp = p * m;
        for (let j = 0; j < m; j++) s += dC[ci + j] * B[bp + j];
        dA[ai + p] += s;
      }
    }
  }
  /* dB[k×m] += Aᵀ · dC */
  function matmulBackB(dB, dC, A, n, k, m) {
    for (let i = 0; i < n; i++) {
      const ci = i * m, ai = i * k;
      for (let p = 0; p < k; p++) {
        const a = A[ai + p]; if (a === 0) continue;
        const bp = p * m;
        for (let j = 0; j < m; j++) dB[bp + j] += a * dC[ci + j];
      }
    }
  }
  const GC = Math.sqrt(2 / Math.PI);
  const gelu = x => 0.5 * x * (1 + Math.tanh(GC * (x + 0.044715 * x * x * x)));
  const dgelu = x => { const u = GC * (x + 0.044715 * x * x * x), t = Math.tanh(u); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GC * (1 + 3 * 0.044715 * x * x); };

  class TinyGPT {
    /** cfg: { vocab, ctx, d, heads, layers, seed } */
    constructor(cfg) {
      this.cfg = Object.assign({ ctx: 32, d: 32, heads: 4, layers: 2, seed: 1, ffMult: 4 }, cfg);
      const { vocab: V, ctx: T, d, layers: L, ffMult } = this.cfg, F = d * ffMult, r = rng(this.cfg.seed);
      this.params = {}; this.grads = {}; this.shapes = {};
      const add = (name, size, init) => { const p = new Float32Array(size); for (let i = 0; i < size; i++) p[i] = init(i); this.params[name] = p; this.grads[name] = new Float32Array(size); this.shapes[name] = size; };
      const N = s => () => r.normal() * s;
      add("wte", V * d, N(0.08)); add("wpe", T * d, N(0.02));
      for (let l = 0; l < L; l++) {
        add(`ln1g${l}`, d, () => 1); add(`ln1b${l}`, d, () => 0);
        add(`wqkv${l}`, d * 3 * d, N(1 / Math.sqrt(d)));
        add(`wo${l}`, d * d, N(0.5 / Math.sqrt(d * 2 * L)));
        add(`ln2g${l}`, d, () => 1); add(`ln2b${l}`, d, () => 0);
        add(`w1${l}`, d * F, N(1 / Math.sqrt(d))); add(`b1${l}`, F, () => 0);
        add(`w2${l}`, F * d, N(0.5 / Math.sqrt(F * 2 * L))); add(`b2${l}`, d, () => 0);
      }
      add("lnfg", d, () => 1); add("lnfb", d, () => 0);
      add("wout", d * V, N(1 / Math.sqrt(d)));
      this.m = {}; this.v = {}; for (const k in this.params) { this.m[k] = new Float32Array(this.shapes[k]); this.v[k] = new Float32Array(this.shapes[k]); }
      this.step = 0;
    }
    numParams() { let s = 0; for (const k in this.params) s += this.shapes[k]; return s; }

    /* ---- LayerNorm over rows ---- */
    _ln(out, x, g, b, n, d, cache) {
      const mean = new Float32Array(n), rstd = new Float32Array(n), xhat = new Float32Array(n * d);
      for (let i = 0; i < n; i++) {
        let mu = 0; for (let j = 0; j < d; j++) mu += x[i * d + j]; mu /= d;
        let v = 0; for (let j = 0; j < d; j++) { const t = x[i * d + j] - mu; v += t * t; } v /= d;
        const rs = 1 / Math.sqrt(v + 1e-5); mean[i] = mu; rstd[i] = rs;
        for (let j = 0; j < d; j++) { const xh = (x[i * d + j] - mu) * rs; xhat[i * d + j] = xh; out[i * d + j] = xh * g[j] + b[j]; }
      }
      cache.push({ rstd, xhat });
    }
    _lnBack(dx, dout, g, dg, db, c, n, d) {
      const { rstd, xhat } = c;
      for (let i = 0; i < n; i++) {
        let m1 = 0, m2 = 0;
        for (let j = 0; j < d; j++) { const dxh = dout[i * d + j] * g[j]; m1 += dxh; m2 += dxh * xhat[i * d + j]; dg[j] += dout[i * d + j] * xhat[i * d + j]; db[j] += dout[i * d + j]; }
        m1 /= d; m2 /= d;
        for (let j = 0; j < d; j++) { const dxh = dout[i * d + j] * g[j]; dx[i * d + j] += rstd[i] * (dxh - m1 - xhat[i * d + j] * m2); }
      }
    }

    /** idx: Int32Array of length B*T (rows of length T). Returns logits Float32Array(B*T*V) and stores cache. */
    forward(idx, B, Tn, keepAttn) {
      const { vocab: V, d, heads: H, layers: L, ffMult } = this.cfg, F = d * ffMult, P = this.params, N = B * Tn, dh = d / H, sc = 1 / Math.sqrt(dh);
      const cache = { B, Tn, idx, layers: [], lns: [] };
      let x = new Float32Array(N * d);
      for (let i = 0; i < N; i++) { const t = i % Tn, tok = idx[i]; for (let j = 0; j < d; j++) x[i * d + j] = P.wte[tok * d + j] + P.wpe[t * d + j]; }
      const attnMaps = [];
      for (let l = 0; l < L; l++) {
        const lc = { xin: x };
        const h = new Float32Array(N * d); this._ln(h, x, P[`ln1g${l}`], P[`ln1b${l}`], N, d, cache.lns); lc.h = h;
        const qkv = new Float32Array(N * 3 * d); matmul(qkv, h, P[`wqkv${l}`], N, d, 3 * d); lc.qkv = qkv;
        const att = new Float32Array(B * H * Tn * Tn), y = new Float32Array(N * d);
        for (let b = 0; b < B; b++) for (let hh = 0; hh < H; hh++) {
          const ab = (b * H + hh) * Tn * Tn;
          for (let t = 0; t < Tn; t++) {
            const qi = (b * Tn + t) * 3 * d + hh * dh;
            let mx = -1e30;
            for (let s = 0; s <= t; s++) {
              const ki = (b * Tn + s) * 3 * d + d + hh * dh; let dot = 0;
              for (let e = 0; e < dh; e++) dot += qkv[qi + e] * qkv[ki + e];
              dot *= sc; att[ab + t * Tn + s] = dot; if (dot > mx) mx = dot;
            }
            let z = 0; for (let s = 0; s <= t; s++) { const e = Math.exp(att[ab + t * Tn + s] - mx); att[ab + t * Tn + s] = e; z += e; }
            for (let s = 0; s <= t; s++) att[ab + t * Tn + s] /= z;
            const yi = (b * Tn + t) * d + hh * dh;
            for (let s = 0; s <= t; s++) { const a = att[ab + t * Tn + s], vi = (b * Tn + s) * 3 * d + 2 * d + hh * dh; for (let e = 0; e < dh; e++) y[yi + e] += a * qkv[vi + e]; }
          }
        }
        lc.att = att; lc.y = y; if (keepAttn) attnMaps.push(att);
        const ao = new Float32Array(N * d); matmul(ao, y, P[`wo${l}`], N, d, d);
        const x1 = new Float32Array(N * d); for (let i = 0; i < N * d; i++) x1[i] = x[i] + ao[i]; lc.x1 = x1;
        const h2 = new Float32Array(N * d); this._ln(h2, x1, P[`ln2g${l}`], P[`ln2b${l}`], N, d, cache.lns); lc.h2 = h2;
        const f1 = new Float32Array(N * F); matmul(f1, h2, P[`w1${l}`], N, d, F); const b1 = P[`b1${l}`];
        for (let i = 0; i < N; i++) for (let j = 0; j < F; j++) f1[i * F + j] += b1[j];
        const g = new Float32Array(N * F); for (let i = 0; i < N * F; i++) g[i] = gelu(f1[i]); lc.f1 = f1; lc.g = g;
        const f2 = new Float32Array(N * d); matmul(f2, g, P[`w2${l}`], N, F, d); const b2 = P[`b2${l}`];
        const x2 = new Float32Array(N * d); for (let i = 0; i < N; i++) for (let j = 0; j < d; j++) x2[i * d + j] = x1[i * d + j] + f2[i * d + j] + b2[j];
        cache.layers.push(lc); x = x2;
      }
      cache.xL = x;
      const hf = new Float32Array(N * d); this._ln(hf, x, P.lnfg, P.lnfb, N, d, cache.lns); cache.hf = hf;
      const logits = new Float32Array(N * V); matmul(logits, hf, P.wout, N, d, V);
      this.cache = cache; this.attnMaps = attnMaps;
      return logits;
    }

    /** mean cross-entropy; returns {loss, dlogits} */
    static crossEntropy(logits, targets, N, V) {
      const dl = new Float32Array(N * V); let loss = 0;
      for (let i = 0; i < N; i++) {
        let mx = -1e30; for (let j = 0; j < V; j++) mx = Math.max(mx, logits[i * V + j]);
        let z = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits[i * V + j] - mx); dl[i * V + j] = e; z += e; }
        for (let j = 0; j < V; j++) dl[i * V + j] /= z;
        loss -= Math.log(dl[i * V + targets[i]] + 1e-12);
        dl[i * V + targets[i]] -= 1;
        for (let j = 0; j < V; j++) dl[i * V + j] /= N;
      }
      return { loss: loss / N, dlogits: dl };
    }

    backward(dlogits) {
      const { vocab: V, d, heads: H, layers: L, ffMult } = this.cfg, F = d * ffMult, P = this.params, G = this.grads, c = this.cache, { B, Tn, idx } = c, N = B * Tn, dh = d / H, sc = 1 / Math.sqrt(dh);
      let lnI = c.lns.length - 1;
      const dhf = new Float32Array(N * d);
      matmulBackA(dhf, dlogits, P.wout, N, d, V); matmulBackB(G.wout, dlogits, c.hf, N, d, V);
      let dx = new Float32Array(N * d); this._lnBack(dx, dhf, P.lnfg, G.lnfg, G.lnfb, c.lns[lnI--], N, d);
      for (let l = L - 1; l >= 0; l--) {
        const lc = c.layers[l];
        // x2 = x1 + g·W2 + b2
        const dx1 = Float32Array.from(dx), db2 = G[`b2${l}`];
        for (let i = 0; i < N; i++) for (let j = 0; j < d; j++) db2[j] += dx[i * d + j];
        const dg = new Float32Array(N * F); matmulBackA(dg, dx, P[`w2${l}`], N, F, d); matmulBackB(G[`w2${l}`], dx, lc.g, N, F, d);
        const df1 = new Float32Array(N * F), db1 = G[`b1${l}`];
        for (let i = 0; i < N * F; i++) df1[i] = dg[i] * dgelu(lc.f1[i]);
        for (let i = 0; i < N; i++) for (let j = 0; j < F; j++) db1[j] += df1[i * F + j];
        const dh2 = new Float32Array(N * d); matmulBackA(dh2, df1, P[`w1${l}`], N, d, F); matmulBackB(G[`w1${l}`], df1, lc.h2, N, d, F);
        this._lnBack(dx1, dh2, P[`ln2g${l}`], G[`ln2g${l}`], G[`ln2b${l}`], c.lns[lnI--], N, d);
        // x1 = x + y·Wo
        const dxin = Float32Array.from(dx1);
        const dy = new Float32Array(N * d); matmulBackA(dy, dx1, P[`wo${l}`], N, d, d); matmulBackB(G[`wo${l}`], dx1, lc.y, N, d, d);
        const dqkv = new Float32Array(N * 3 * d), qkv = lc.qkv, att = lc.att;
        const datt = new Float32Array(Tn);
        for (let b = 0; b < B; b++) for (let hh = 0; hh < H; hh++) {
          const ab = (b * H + hh) * Tn * Tn;
          for (let t = 0; t < Tn; t++) {
            const yi = (b * Tn + t) * d + hh * dh;
            let dot = 0;
            for (let s = 0; s <= t; s++) {
              const vi = (b * Tn + s) * 3 * d + 2 * d + hh * dh, a = att[ab + t * Tn + s]; let da = 0;
              for (let e = 0; e < dh; e++) { da += dy[yi + e] * qkv[vi + e]; dqkv[vi + e] += a * dy[yi + e]; }
              datt[s] = da; dot += da * a;
            }
            const qi = (b * Tn + t) * 3 * d + hh * dh;
            for (let s = 0; s <= t; s++) {
              const ds = att[ab + t * Tn + s] * (datt[s] - dot) * sc, ki = (b * Tn + s) * 3 * d + d + hh * dh;
              for (let e = 0; e < dh; e++) { dqkv[qi + e] += ds * qkv[ki + e]; dqkv[ki + e] += ds * qkv[qi + e]; }
            }
          }
        }
        const dhh = new Float32Array(N * d); matmulBackA(dhh, dqkv, P[`wqkv${l}`], N, d, 3 * d); matmulBackB(G[`wqkv${l}`], dqkv, lc.h, N, d, 3 * d);
        this._lnBack(dxin, dhh, P[`ln1g${l}`], G[`ln1g${l}`], G[`ln1b${l}`], c.lns[lnI--], N, d);
        dx = dxin;
      }
      for (let i = 0; i < N; i++) { const t = i % Tn, tok = idx[i]; for (let j = 0; j < d; j++) { G.wte[tok * d + j] += dx[i * d + j]; G.wpe[t * d + j] += dx[i * d + j]; } }
    }

    zeroGrad() { for (const k in this.grads) this.grads[k].fill(0); }
    gradNorm() { let s = 0; for (const k in this.grads) { const g = this.grads[k]; for (let i = 0; i < g.length; i++) s += g[i] * g[i]; } return Math.sqrt(s); }

    /** AdamW with global-norm clipping */
    adam(lr, wd = 0.01, b1 = 0.9, b2 = 0.99, clip = 1.0) {
      this.step++;
      const gn = this.gradNorm(), scale = gn > clip ? clip / gn : 1;
      const c1 = 1 - Math.pow(b1, this.step), c2 = 1 - Math.pow(b2, this.step);
      for (const k in this.params) {
        const p = this.params[k], g = this.grads[k], m = this.m[k], v = this.v[k], decay = /^(w|wte)/.test(k) && !/^wpe/.test(k) ? wd : 0;
        for (let i = 0; i < p.length; i++) {
          const gi = g[i] * scale;
          m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          p[i] -= lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8) + decay * p[i]);
        }
      }
      return gn;
    }

    /** one optimisation step on a batch; returns {loss, gradNorm} */
    trainStep(x, y, B, Tn, lr) {
      const logits = this.forward(x, B, Tn, false);
      const { loss, dlogits } = TinyGPT.crossEntropy(logits, y, B * Tn, this.cfg.vocab);
      this.zeroGrad(); this.backward(dlogits);
      const gn = this.adam(lr);
      return { loss, gradNorm: gn };
    }

    /** next-token distribution for a context (array of ids) */
    nextProbs(ctxIds, temp = 1) {
      const T = this.cfg.ctx, ids = ctxIds.slice(-T), Tn = ids.length, V = this.cfg.vocab;
      const logits = this.forward(Int32Array.from(ids), 1, Tn, true);
      const row = logits.subarray((Tn - 1) * V, Tn * V);
      let mx = -1e30; for (let j = 0; j < V; j++) mx = Math.max(mx, row[j]);
      const p = new Float32Array(V); let z = 0;
      for (let j = 0; j < V; j++) { p[j] = Math.exp((row[j] - mx) / temp); z += p[j]; }
      for (let j = 0; j < V; j++) p[j] /= z;
      return p;
    }
    generate(ctxIds, n, temp = 0.8, rand = Math.random) {
      const out = ctxIds.slice();
      for (let k = 0; k < n; k++) {
        const p = this.nextProbs(out, temp); let u = rand(), j = 0;
        while (j < p.length - 1 && (u -= p[j]) > 0) j++;
        out.push(j);
      }
      return out;
    }
  }

  /* -------- dataset helper -------- */
  class CharData {
    constructor(text) {
      this.text = text;
      this.chars = [...new Set(text)].sort();
      this.stoi = Object.fromEntries(this.chars.map((c, i) => [c, i]));
      this.ids = Int32Array.from([...text].map(c => this.stoi[c]));
    }
    get vocab() { return this.chars.length; }
    encode(s) { return [...s].filter(c => c in this.stoi).map(c => this.stoi[c]); }
    decode(a) { return a.map(i => this.chars[i]).join(""); }
    batch(B, T, r = Math.random) {
      const x = new Int32Array(B * T), y = new Int32Array(B * T), n = this.ids.length;
      for (let b = 0; b < B; b++) { const s = Math.floor(r() * (n - T - 1)); for (let t = 0; t < T; t++) { x[b * T + t] = this.ids[s + t]; y[b * T + t] = this.ids[s + t + 1]; } }
      return { x, y };
    }
  }

  root.TinyGPT = TinyGPT; root.CharData = CharData; root.tinyRng = rng;
  if (typeof module !== "undefined") module.exports = { TinyGPT, CharData, rng };
})(typeof self !== "undefined" ? self : this);
