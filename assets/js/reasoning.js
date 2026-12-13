/* Reasoning & test-time compute page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", text: "#e6ecf7", muted: "#93a3c0" };

  /* ---------- 1. CoT addition scratchpad ---------- */
  function cotDemo() {
    const root = $("cotStepper"); if (!root) return;
    let a = 4789, b = 2656;
    const build = () => {
      const A = String(a).padStart(5, "0").split("").map(Number), B = String(b).padStart(5, "0").split("").map(Number);
      const steps = [{ title: "Direct answer: one forward pass", html: `<p>Without a scratchpad, the model must output <b>${a + b}</b> immediately. Every carry has to be resolved <i>inside</i> a fixed number of layers before the first digit is written, and the first digit written (the most significant) depends on all the carries. A fixed-depth network can only do a bounded amount of serial computation per token.</p>`, enter: st => draw(st, -1) }];
      let carry = 0; const out = [];
      for (let i = 4; i >= 0; i--) {
        const s = A[i] + B[i] + carry, d = s % 10, nc = s >= 10 ? 1 : 0;
        out.unshift(d);
        const pos = 4 - i, cprev = carry;
        steps.push({ title: `Thinking token ${pos + 1}: column ${["ones", "tens", "hundreds", "thousands", "ten-thousands"][pos]}`, html: `<p><code>${A[i]} + ${B[i]} + carry ${cprev} = ${s}</code> → write <b>${d}</b>, carry <b>${nc}</b>.</p><p class="small muted">Each step is a small, local computation that one forward pass can do. The written carry becomes <i>input</i> to the next step: the context acts as external memory.</p>`, enter: st => draw(st, pos) });
        carry = nc;
      }
      steps.push({ title: "Answer", html: `<p>Read off the digits: <b>${a + b}</b>. The chain of thought turned one hard, deep computation into ${5} easy, shallow ones by spending more tokens. In other words, it spends <b>test-time compute</b>.</p>`, enter: st => draw(st, 5) });
      return steps;
      function draw(st, upto) {
        const cols = A.map((x, i) => i);
        const carries = []; let c = 0; const digs = [];
        for (let i = 4; i >= 0; i--) { carries[i] = c; const s = A[i] + B[i] + c; digs[i] = s % 10; c = s >= 10 ? 1 : 0; }
        const cell = (v, cls = "") => `<td class="${cls}" style="width:2.2rem;text-align:center;font:600 1.3rem var(--mono);padding:.2rem">${v}</td>`;
        const shown = i => 4 - i <= upto;
        st.innerHTML = `<table style="margin:auto;border-collapse:collapse">
          <tr>${cell("")}${cols.map(i => cell(shown(i) && carries[i] ? `<small style="color:${C.r}">1</small>` : "")).join("")}</tr>
          <tr>${cell("")}${A.map((x, i) => cell(x, 4 - i === upto ? "hl" : "")).join("")}</tr>
          <tr>${cell("+")}${B.map((x, i) => cell(x, 4 - i === upto ? "hl" : "")).join("")}</tr>
          <tr style="border-top:2px solid #5f6f8f">${cell("")}${digs.map((x, i) => cell(upto < 0 ? "?" : shown(i) ? `<span style="color:${C.o}">${x}</span>` : "·")).join("")}</tr></table>`;
      }
    };
    let stepper = new T.Stepper(root, build());
    $("cotNew").onclick = () => { const r = Math.random; a = 1000 + Math.floor(r() * 9000); b = 1000 + Math.floor(r() * 9000); stepper = new T.Stepper(root, build()); };
  }

  /* ---------- 2. self-consistency / best-of-N ---------- */
  function scDemo() {
    const cv = $("scCanvas"); if (!cv) return;
    let p = .45, k = 4, q = .8, conc = .5;
    // wrong answers are spread over k distractors with Zipf-like concentration
    const wrongDist = () => { const w = Array.from({ length: k }, (_, i) => Math.pow(i + 1, -3 * conc)); const z = w.reduce((s, x) => s + x, 0); return w.map(x => (1 - p) * x / z); };
    function majority(N, trials = 2500) {
      const r = T.rng(11), wd = wrongDist(); let win = 0;
      for (let t = 0; t < trials; t++) {
        const cnt = new Array(k + 1).fill(0);
        for (let n = 0; n < N; n++) { let u = r(); if (u < p) { cnt[0]++; continue; } u -= p; let j = 0; while (j < k - 1 && u >= wd[j]) { u -= wd[j]; j++; } cnt[j + 1]++; }
        const mx = Math.max(...cnt), ties = cnt.filter(c => c === mx).length;
        if (cnt[0] === mx) win += 1 / ties;
      }
      return win / trials;
    }
    // best-of-N with an imperfect verifier: verifier says "correct" w.p. q for correct answers, 1-q for wrong; pick first accepted, else random
    function bestOfN(N) {
      const acc = p * q, rej = (1 - p) * (1 - q);  // P(sample is correct & accepted), P(wrong & accepted)
      const pAcc = acc + rej, none = Math.pow(1 - pAcc, N);
      return (1 - none) * (acc / pAcc) + none * p;
    }
    const passAt = N => 1 - Math.pow(1 - p, N);
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 46, r: 16, t: 16, b: 34 }, Ns = [1, 2, 4, 8, 16, 32, 64, 128];
      const X = i => pad.l + (W - pad.l - pad.r) * i / (Ns.length - 1), Y = v => pad.t + (H - pad.t - pad.b) * (1 - v);
      ctx.font = "11px JetBrains Mono"; ctx.strokeStyle = C.line; ctx.fillStyle = C.dim;
      for (let v = 0; v <= 1.001; v += .25) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText((v * 100).toFixed(0) + "%", 6, Y(v) + 4); }
      Ns.forEach((n, i) => ctx.fillText(n, X(i) - 6, H - 14)); ctx.fillText("samples N (log scale)", W / 2 - 60, H - 1);
      const series = [[passAt, C.o, "pass@N (oracle verifier)"], [majority, C.k, "majority vote"], [bestOfN, C.v, `best-of-N, verifier acc ${(q * 100) | 0}%`]];
      series.forEach(([f, col, name], si) => {
        const ys = Ns.map(n => f(n)); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
        ys.forEach((y, i) => i ? ctx.lineTo(X(i), Y(y)) : ctx.moveTo(X(i), Y(y))); ctx.stroke();
        ctx.fillStyle = col; ys.forEach((y, i) => { ctx.beginPath(); ctx.arc(X(i), Y(y), 3, 0, 7); ctx.fill(); });
        ctx.fillText(name, pad.l + 8, pad.t + 14 + 15 * si);
      });
      ctx.lineWidth = 1;
      $("scStats").innerHTML = `single sample: <b>${(p * 100).toFixed(0)}%</b> · majority@64: <b>${(majority(64) * 100).toFixed(1)}%</b> · best-of-64: <b>${(bestOfN(64) * 100).toFixed(1)}%</b> · pass@64: <b>${(passAt(64) * 100).toFixed(1)}%</b>`;
    };
    const redraw = T.fitCanvas(cv, .5, draw, 360);
    T.slider("scP", v => { p = v; redraw(); }, v => (v * 100).toFixed(0) + "%");
    T.slider("scK", v => { k = v; redraw(); });
    T.slider("scConc", v => { conc = v; redraw(); }, v => v.toFixed(2));
    T.slider("scQ", v => { q = v; redraw(); }, v => (v * 100).toFixed(0) + "%");
  }

  /* ---------- 3. pass@k unbiased estimator ---------- */
  function passk() {
    const go = () => {
      const n = Math.max(1, +$("pkN").value | 0), c = T.clamp(+$("pkC").value | 0, 0, n), k = T.clamp(+$("pkK").value | 0, 1, n);
      // 1 - C(n-c,k)/C(n,k) computed as a product for stability
      let ratio = 1; if (n - c < k) ratio = 0; else for (let i = 0; i < k; i++) ratio *= (n - c - i) / (n - i);
      const naive = 1 - Math.pow(1 - c / n, k);
      $("pkOut").innerHTML = `unbiased pass@${k} = 1 − C(${n - c},${k})/C(${n},${k}) = <b>${(100 * (1 - ratio)).toFixed(2)}%</b> &nbsp;·&nbsp; naive 1−(1−c/n)^k = ${(100 * naive).toFixed(2)}%`;
    };
    ["pkN", "pkC", "pkK"].forEach(id => $(id) && $(id).addEventListener("input", go)); if ($("pkN")) go();
  }

  /* ---------- 4. search over reasoning steps with a process reward model ---------- */
  function searchDemo() {
    const cv = $("srCanvas"); if (!cv) return;
    const OPS = [["+3", x => x + 3], ["×2", x => x * 2], ["−1", x => x - 1]];
    let target = 22, depth = 5, algo = "beam", beam = 2, noise = 2, seed = 1, result = null;
    function run() {
      const r = T.rng(seed);
      const nodes = [{ v: 1, d: 0, p: -1, op: "", score: 0, id: 0 }];
      const prm = v => -Math.abs(target - v) / Math.max(4, target) + noise * .15 * r.normal(); // noisy value estimate
      const expand = n => OPS.map(([name, f]) => { const c = { v: f(n.v), d: n.d + 1, p: n.id, op: name, id: nodes.length }; c.score = prm(c.v); nodes.push(c); return c; });
      let expanded = 0, found = null;
      if (algo === "greedy" || algo === "beam") {
        let front = [nodes[0]]; const w = algo === "greedy" ? 1 : beam;
        for (let d = 0; d < depth && !found; d++) {
          let kids = []; front.forEach(n => { kids.push(...expand(n)); expanded++; });
          found = kids.find(c => c.v === target) || null;
          kids.sort((a, b) => b.score - a.score); front = kids.slice(0, w); front.forEach(c => (c.kept = 1));
        }
      } else if (algo === "best") {
        const open = [nodes[0]];
        while (open.length && expanded < 40 && !found) {
          open.sort((a, b) => b.score - a.score); const n = open.shift(); n.kept = 1;
          if (n.d >= depth) continue; expanded++;
          const kids = expand(n); found = kids.find(c => c.v === target) || null; open.push(...kids);
        }
      } else { // sampling: N independent random rollouts, verifier checks the final answer
        for (let s = 0; s < 8 && !found; s++) {
          let n = nodes[0];
          for (let d = 0; d < depth; d++) { const kids = expand(n); expanded++; n = kids[Math.floor(r() * 3)]; n.kept = 1; if (n.v === target) { found = n; break; } }
        }
      }
      result = { nodes, found, expanded };
    }
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H); if (!result) return;
      const { nodes, found } = result;
      const byD = []; nodes.forEach(n => (byD[n.d] = byD[n.d] || []).push(n));
      // tidy layout: leaves get consecutive slots in DFS order, parents sit above the mean of their children
      const kids = {}; nodes.forEach(n => { if (n.p >= 0) (kids[n.p] = kids[n.p] || []).push(n); });
      const pos = {}; let leaf = 0;
      const nLeaves = nodes.filter(n => !kids[n.id]).length;
      const place = n => {
        const y = 22 + (H - 44) * n.d / Math.max(1, depth);
        if (!kids[n.id]) { pos[n.id] = [24 + (W - 48) * (leaf++ + .5) / nLeaves, y]; return pos[n.id][0]; }
        const xs = kids[n.id].map(place); pos[n.id] = [T.mean(xs), y]; return pos[n.id][0];
      };
      place(nodes[0]);
      const path = new Set(); if (found) { let n = found; while (n) { path.add(n.id); n = n.p >= 0 ? nodes[n.p] : null; } }
      nodes.forEach(n => { if (n.p < 0) return; const [x1, y1] = pos[n.p], [x2, y2] = pos[n.id]; ctx.strokeStyle = path.has(n.id) ? C.o : n.kept ? "rgba(34,211,238,.6)" : "rgba(95,111,143,.25)"; ctx.lineWidth = path.has(n.id) ? 3 : 1; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); });
      ctx.lineWidth = 1; ctx.font = "10px JetBrains Mono"; ctx.textAlign = "center";
      nodes.forEach(n => {
        const [x, y] = pos[n.id], rad = nLeaves > 60 ? 3 : nLeaves > 30 ? 6 : 9;
        ctx.fillStyle = n.v === target ? C.o : path.has(n.id) ? C.o : n.kept ? C.k : "#1a2440";
        ctx.beginPath(); ctx.arc(x, y, rad, 0, 7); ctx.fill();
        if (rad > 5) { ctx.fillStyle = n.kept || path.has(n.id) ? "#070b14" : C.muted; ctx.fillText(n.v, x, y + 3.5); }
      });
      ctx.textAlign = "left";
      $("srStats").innerHTML = `${found ? `<b class="o">Found ${target}</b> via ${pathStr(found)}` : `<b class="r">Did not reach ${target}</b>`} · steps expanded (≈ forward passes of the policy): <b>${result.expanded}</b> · PRM evaluations: <b>${nodes.length - 1}</b>`;
    };
    const pathStr = n => { const ops = []; while (n && n.p >= 0) { ops.unshift(n.op); n = result.nodes[n.p]; } return "1 " + ops.join(" ") + ` = ${target}`; };
    const redraw = T.fitCanvas(cv, .46, draw, 380);
    const go = () => { run(); redraw(); };
    T.tabs($("srAlgo"), v => { algo = v; go(); });
    T.slider("srTarget", v => { target = v; go(); });
    T.slider("srBeam", v => { beam = v; go(); });
    T.slider("srNoise", v => { noise = v; go(); }, v => v.toFixed(1));
    T.slider("srDepth", v => { depth = v; go(); });
    $("srSeed").onclick = () => { seed++; go(); };
  }

  /* ---------- 5. test-time compute vs pre-training compute (illustrative) ---------- */
  function ttcDemo() {
    const cv = $("ttcCanvas"); if (!cv) return;
    let diff = .5;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const pad = { l: 46, r: 16, t: 16, b: 34 };
      const X = x => pad.l + (W - pad.l - pad.r) * x / 6, Y = v => pad.t + (H - pad.t - pad.b) * (1 - v);
      ctx.font = "11px JetBrains Mono"; ctx.strokeStyle = C.line; ctx.fillStyle = C.dim;
      for (let v = 0; v <= 1.001; v += .25) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText((v * 100 | 0) + "%", 6, Y(v) + 4); }
      for (let x = 0; x <= 6; x++) ctx.fillText(`${2 ** x * 1}k`, X(x) - 8, H - 14);
      ctx.fillText("thinking tokens per problem (log scale)", W / 2 - 110, H - 1);
      // logistic in log-compute: accuracy = sig(a*(log c) - b*difficulty)
      const curve = (x, small) => 1 / (1 + Math.exp(-(1.1 * x - 6 * diff - (small ? 1.6 : 0) + 1.2)));
      [[false, C.o, "larger model"], [true, C.q, "smaller model"]].forEach(([s, col, name], i) => {
        ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
        for (let x = 0; x <= 6.001; x += .05) { const y = curve(x, s); x ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)); }
        ctx.stroke(); ctx.fillStyle = col; ctx.fillText(name, pad.l + 8, pad.t + 14 + 15 * i);
      });
      ctx.lineWidth = 1;
      ctx.fillStyle = C.muted; ctx.fillText("illustrative shape: accuracy rises ~linearly in log(test-time compute) before saturating", pad.l + 8, pad.t + 48);
    };
    const redraw = T.fitCanvas(cv, .45, draw, 340);
    T.slider("ttcDiff", v => { diff = v; redraw(); }, v => v < .34 ? "easy" : v < .67 ? "medium" : "hard");
  }

  document.addEventListener("DOMContentLoaded", () => { cotDemo(); scDemo(); passk(); searchDemo(); ttcDemo(); });
})();
