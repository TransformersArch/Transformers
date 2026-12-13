/* Tiny GPT page: train a real character-level GPT in the browser. */
(function () {
  const $ = id => document.getElementById(id);

  /* ---------------- corpora ---------------- */
  const SHAKES = `To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die: to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause: there's the respect
That makes calamity of so long life;
For who would bear the whips and scorns of time,
The oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office and the spurns
That patient merit of the unworthy takes,
When he himself might his quietus make
With a bare bodkin? who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscover'd country from whose bourn
No traveller returns, puzzles the will
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does make cowards of us all;
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pith and moment
With this regard their currents turn awry,
And lose the name of action.

All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances;
And one man in his time plays many parts,
His acts being seven ages. At first the infant,
Mewling and puking in the nurse's arms.
And then the whining school-boy, with his satchel
And shining morning face, creeping like snail
Unwillingly to school. And then the lover,
Sighing like furnace, with a woeful ballad
Made to his mistress' eyebrow. Then a soldier,
Full of strange oaths, and bearded like the pard,
Jealous in honour, sudden and quick in quarrel,
Seeking the bubble reputation
Even in the cannon's mouth. And then the justice,
In fair round belly with good capon lined,
With eyes severe and beard of formal cut,
Full of wise saws and modern instances;
And so he plays his part.

Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date:
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature's changing course untrimm'd;
But thy eternal summer shall not fade
Nor lose possession of that fair thou owest;
Nor shall Death brag thou wander'st in his shade,
When in eternal lines to time thou growest:
So long as men can breathe or eyes can see,
So long lives this and this gives life to thee.

Tomorrow, and tomorrow, and tomorrow,
Creeps in this petty pace from day to day,
To the last syllable of recorded time;
And all our yesterdays have lighted fools
The way to dusty death. Out, out, brief candle!
Life's but a walking shadow, a poor player,
That struts and frets his hour upon the stage,
And then is heard no more. It is a tale
Told by an idiot, full of sound and fury,
Signifying nothing.
`;
  const NAMES = ("emma olivia ava isabella sophia mia charlotte amelia harper evelyn abigail emily elizabeth sofia avery ella scarlett grace chloe victoria riley aria lily aubrey zoey penelope lillian addison layla natalie camila hannah brooklyn zoe nora leah savannah audrey claire eleanor skylar ellie samantha stella paisley violet mila allison alexa anna hazel aaliyah ariana lucy caroline sarah genesis kennedy sadie gabriella madelyn adeline maya autumn aurora piper hailey arianna kaylee ruby serenity eva naomi nevaeh alice luna bella quinn lydia peyton melanie kylie aubree mackenzie kinsley cora julia taylor katherine madeline gianna eliana elena vivian willow reagan brianna clara faith ashley emilia isla annabelle rylee valentina " +
    "liam noah william james oliver benjamin elijah lucas mason logan alexander ethan jacob michael daniel henry jackson sebastian aiden matthew samuel david joseph carter owen wyatt john jack luke jayden dylan grayson levi isaac gabriel julian mateo anthony jaxon lincoln joshua christopher andrew theodore caleb ryan asher nathan thomas leo isaiah charles josiah hudson christian hunter connor eli ezra aaron landon adrian jonathan nolan jeremiah easton elias colton cameron carson robert angel maverick nicholas dominic jaxson greyson adam ian austin santiago jordan cooper brayden roman evan ezekiel xavier jose jace jameson leonardo bryson axel everett parker kayden miles sawyer jason declan weston micah ayden wesley luca vincent damian zachary silas gavin chase kai emmett harrison nathaniel kingston cole tyler bennett bentley ryker tristan brandon kevin luis george ashton rowan braxton ryder gael ivan diego maxwell max carlos kaiden juan maddox justin waylon calvin giovanni jonah abel jayce jesus amir king beau camden alex jasper malachi brody jude").split(" ");
  function namesCorpus() { const r = T.rng(3), out = []; for (let i = 0; i < 1400; i++) out.push(NAMES[Math.floor(r() * NAMES.length)]); return out.join("\n") + "\n"; }
  function arithCorpus() { const r = T.rng(5), out = []; for (let i = 0; i < 2600; i++) { const a = Math.floor(r() * 50), b = Math.floor(r() * 50); out.push(`${a}+${b}=${a + b}`); } return out.join("\n") + "\n"; }
  function patternCorpus() { const r = T.rng(9), out = []; for (let i = 0; i < 900; i++) { const n = 2 + Math.floor(r() * 5), w = "abcdefgh".slice(0, n); out.push(r() < .5 ? `${w}|${[...w].reverse().join("")}` : `${w}|${w}`); } return out.join("\n") + "\n"; }
  const CORPORA = {
    shakespeare: { text: SHAKES, prompt: "To be", note: "≈4 KB of Hamlet, As You Like It, Sonnet 18 and Macbeth. It is tiny, so the model will memorize it: watch the train/val gap open." },
    names: { text: namesCorpus(), prompt: "ma", note: "≈1,400 first names, one per line. The model learns which letters start, continue and end names, then invents plausible new ones." },
    arith: { text: arithCorpus(), prompt: "23+14=", note: "2,600 sums like 23+14=37. Can a 2-layer char model learn carrying? Partially, and watching it fail is instructive." },
    pattern: { text: patternCorpus(), prompt: "abcd|", note: "Copy or reverse: 'abc|abc' or 'abc|cba'. This needs attention to look back exactly, a classic induction-head task." },
    custom: { text: "", prompt: "", note: "Paste any text (≥ 500 characters). Code, poetry and lists all work." },
  };

  /* ---------------- host: worker or main thread ---------------- */
  let worker = null, handleLocal = null;
  const listeners = [];
  const send = m => worker ? worker.postMessage(m) : handleLocal && handleLocal(m);
  const onMsg = m => listeners.forEach(f => f(m));
  async function startHost() {
    if (location.protocol !== "file:" && window.Worker) {
      try {
        const base = (document.querySelector('script[src*="tinygpt.js"]') || {}).src || "assets/js/tinygpt.js";
        worker = new Worker(base.replace(/tinygpt\.js.*$/, "tinygpt-worker.js"));
        worker.onmessage = e => onMsg(e.data);
        worker.onerror = () => { worker = null; fallback(); };
        $("tgMode").textContent = "Web Worker (UI stays smooth)";
        return;
      } catch (e) { worker = null; }
    }
    await fallback();
  }
  async function fallback() {
    if (handleLocal) return;
    if (!window.TinyGPT) await T.loadScript("js/tinygpt-engine.js");
    if (!window.createTinyCore) await T.loadScript("js/tinygpt-worker.js");
    handleLocal = window.createTinyCore(m => setTimeout(() => onMsg(m), 0));
    $("tgMode").textContent = "main thread (open via http:// for a Web Worker)";
  }

  /* ---------------- state ---------------- */
  const S = { corpus: "shakespeare", running: false, hist: [], val: [], params: 0, vocab: 0, chars: [], step: 0, sampleEvery: 100, lastSample: 0, ms: 0, tokens: 0 };

  function cfg() {
    return { d: +$("tgD").value, layers: +$("tgL").value, heads: +$("tgH").value, ctx: +$("tgCtx").value, ffMult: 4 };
  }
  function estParams(c, V) {
    const d = c.d, F = d * c.ffMult;
    return V * d + c.ctx * d + c.layers * (2 * d + 3 * d * d + d * d + 2 * d + d * F + F + F * d + d) + 2 * d + d * V;
  }

  /* ---------------- build-your-own diagram ---------------- */
  function drawDiagram() {
    const c = cfg(), svg = $("tgArch"); svg.innerHTML = "";
    const W = 560, rowH = 34, L = c.layers, H = c.heads;
    const top = 20, h = top + 60 + L * (rowH * 4 + 26) + 90;
    svg.setAttribute("viewBox", `0 0 ${W} ${h}`);
    const box = (x, y, w, hh, fill, label, sub) => {
      T.svg("rect", { x, y, width: w, height: hh, rx: 8, fill, "fill-opacity": .16, stroke: fill, "stroke-width": 1.4 }, svg);
      const t = T.svg("text", { x: x + w / 2, y: y + hh / 2 + 4, "text-anchor": "middle", fill: "#e6ecf7", "font-size": 12.5, "font-family": "Inter" }, svg); t.textContent = label;
      if (sub) { const s = T.svg("text", { x: x + w + 8, y: y + hh / 2 + 4, fill: "#93a3c0", "font-size": 11, "font-family": "JetBrains Mono" }, svg); s.textContent = sub; }
    };
    const V = S.vocab || 60, F = c.d * 4;
    let y = h - 50;
    box(140, y, 200, 28, "#60a5fa", "token + position embedding", `${V}×${c.d} + ${c.ctx}×${c.d}`);
    y -= 14;
    for (let l = 0; l < L; l++) {
      const y0 = y;
      y -= rowH; box(150, y, 180, 26, "#93a3c0", "LayerNorm", "");
      y -= rowH; // heads
      const hw = 180 / H;
      for (let k = 0; k < H; k++) { const x = 150 + k * hw; T.svg("rect", { x: x + 1, y, width: hw - 2, height: 26, rx: 5, fill: ["#f5a524", "#22d3ee", "#a78bfa", "#34d399", "#fb7185", "#60a5fa", "#f5a524", "#22d3ee"][k % 8], "fill-opacity": .25, stroke: "#22d3ee", "stroke-opacity": .5 }, svg); }
      const at = T.svg("text", { x: 240, y: y + 17, "text-anchor": "middle", fill: "#e6ecf7", "font-size": 12, "font-family": "Inter" }, svg); at.textContent = `${H}-head causal attention`;
      const s1 = T.svg("text", { x: 338, y: y + 17, fill: "#93a3c0", "font-size": 11, "font-family": "JetBrains Mono" }, svg); s1.textContent = `d_head=${c.d / H} · ${4 * c.d * c.d} W`;
      y -= rowH; box(150, y, 180, 26, "#93a3c0", "LayerNorm", "");
      y -= rowH; box(150, y, 180, 26, "#34d399", "MLP (GELU)", `${c.d}→${F}→${c.d}`);
      // residual line
      T.svg("path", { d: `M 128 ${y0 + 4} L 128 ${y + 2}`, stroke: "#5f6f8f", "stroke-dasharray": "4 3", fill: "none" }, svg);
      const lb = T.svg("text", { x: 20, y: (y0 + y) / 2, fill: "#5f6f8f", "font-size": 11, "font-family": "JetBrains Mono" }, svg); lb.textContent = `block ${l + 1}`;
      y -= 26;
    }
    y -= 4; box(150, y, 180, 26, "#93a3c0", "final LayerNorm", "");
    y -= 36; box(140, y, 200, 28, "#fb7185", "linear → softmax over chars", `${c.d}×${V}`);
    $("tgParams").innerHTML = `<b>${estParams(c, V).toLocaleString()}</b> parameters · FLOPs/token ≈ <b>${T.fmtBig(6 * estParams(c, V))}</b> (train, 6N rule) · attention span ${c.ctx} chars`;
  }

  /* ---------------- loss chart ---------------- */
  let drawLoss;
  function lossChart(ctx) {
    const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
    const pad = { l: 44, r: 12, t: 14, b: 26 };
    const pts = S.hist, vals = S.val;
    const maxStep = Math.max(50, S.step);
    const base = S.vocab ? Math.log(S.vocab) : 4.2;
    const yMax = Math.max(base * 1.08, ...pts.slice(0, 5).map(p => p[1])), yMin = 0;
    const X = s => pad.l + (W - pad.l - pad.r) * s / maxStep, Y = v => pad.t + (H - pad.t - pad.b) * (1 - (v - yMin) / (yMax - yMin));
    ctx.strokeStyle = "#22304d"; ctx.fillStyle = "#5f6f8f"; ctx.font = "11px JetBrains Mono"; ctx.lineWidth = 1;
    for (let v = 0; v <= yMax; v += 1) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(v.toFixed(0), 14, Y(v) + 4); }
    ctx.fillText(`step ${S.step}`, W - 90, H - 6);
    // uniform baseline
    ctx.setLineDash([5, 4]); ctx.strokeStyle = "#fb7185"; ctx.beginPath(); ctx.moveTo(pad.l, Y(base)); ctx.lineTo(W - pad.r, Y(base)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#fb7185"; ctx.fillText(`ln V = ${base.toFixed(2)} (uniform guessing)`, pad.l + 6, Y(base) - 5);
    // train
    if (pts.length) {
      ctx.strokeStyle = "rgba(34,211,238,.25)"; ctx.beginPath(); pts.forEach(([s, l], i) => i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l))); ctx.stroke();
      ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2; ctx.beginPath(); pts.forEach(([s, , e], i) => i ? ctx.lineTo(X(s), Y(e)) : ctx.moveTo(X(s), Y(e))); ctx.stroke();
    }
    if (vals.length) {
      ctx.strokeStyle = "#f5a524"; ctx.lineWidth = 2; ctx.beginPath(); vals.forEach(([s, l], i) => i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l))); ctx.stroke();
      ctx.fillStyle = "#f5a524"; vals.forEach(([s, l]) => { ctx.beginPath(); ctx.arc(X(s), Y(l), 2.5, 0, 7); ctx.fill(); });
    }
    ctx.lineWidth = 1;
  }

  /* ---------------- attention + embeddings ---------------- */
  let attnData = null, drawAttn;
  function attnChart(ctx) {
    const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
    if (!attnData) { ctx.fillStyle = "#5f6f8f"; ctx.font = "13px Inter"; ctx.fillText("Initialize (and ideally train) the model, then press “Show attention”.", 16, 30); return; }
    const { maps, L, H: NH, Tn, text } = attnData;
    const gap = 26, cols = NH, cell = Math.max(3, Math.min(14, Math.floor((W - 30 - gap * (cols - 1)) / cols / Tn)));
    const size = cell * Tn;
    ctx.font = "11px JetBrains Mono";
    for (let l = 0; l < L; l++) for (let h = 0; h < NH; h++) {
      const ox = 20 + h * (size + gap), oy = 22 + l * (size + 34);
      ctx.fillStyle = "#93a3c0"; ctx.fillText(`L${l + 1} · head ${h + 1}`, ox, oy - 6);
      const A = maps[l];
      for (let t = 0; t < Tn; t++) for (let s = 0; s < Tn; s++) {
        const a = s <= t ? A[(h * Tn + t) * Tn + s] : -1;
        ctx.fillStyle = a < 0 ? "#0c1220" : T.viridis(Math.sqrt(a));
        ctx.fillRect(ox + s * cell, oy + t * cell, cell - (cell > 6 ? 1 : 0), cell - (cell > 6 ? 1 : 0));
      }
    }
    ctx.fillStyle = "#5f6f8f"; ctx.fillText(`rows = query position (“${text.replace(/\n/g, "⏎").slice(0, 40)}”), columns = key position; brightness = √weight`, 20, H - 8);
  }
  function attnHeight() { if (!attnData) return 60; const { L, H: NH, Tn } = attnData; const W = $("tgAttn").parentElement.clientWidth; const cell = Math.max(3, Math.min(14, Math.floor((W - 30 - 26 * (NH - 1)) / NH / Tn))); return 30 + L * (cell * Tn + 34) + 10; }

  let embData = null, drawEmb;
  function pca2(X, n, d) {
    const mean = new Float64Array(d); for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i * d + j] / n;
    const C = Array.from({ length: d }, () => new Float64Array(d));
    for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) { const xa = X[i * d + a] - mean[a]; for (let b = 0; b < d; b++) C[a][b] += xa * (X[i * d + b] - mean[b]); }
    const comps = [];
    for (let c = 0; c < 2; c++) {
      let v = new Float64Array(d).map((_, i) => Math.sin(i + 1 + c));
      for (let it = 0; it < 120; it++) {
        const w = new Float64Array(d); for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) w[a] += C[a][b] * v[b];
        comps.forEach(u => { const p = w.reduce((s, x, i) => s + x * u[i], 0); for (let i = 0; i < d; i++) w[i] -= p * u[i]; });
        const nn = Math.hypot(...w) || 1; v = w.map(x => x / nn);
      }
      comps.push(v);
    }
    return Array.from({ length: n }, (_, i) => comps.map(u => { let s = 0; for (let j = 0; j < d; j++) s += (X[i * d + j] - mean[j]) * u[j]; return s; }));
  }
  function embChart(ctx) {
    const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
    if (!embData) { ctx.fillStyle = "#5f6f8f"; ctx.font = "13px Inter"; ctx.fillText("Press “Show embeddings” after some training.", 16, 30); return; }
    const { P, chars } = embData;
    const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    ctx.font = "600 14px JetBrains Mono"; ctx.textAlign = "center";
    P.forEach((p, i) => {
      const c = chars[i], x = 24 + (W - 48) * (p[0] - x0) / (x1 - x0 || 1), y = 20 + (H - 40) * (p[1] - y0) / (y1 - y0 || 1);
      const col = /[aeiou]/i.test(c) ? "#f5a524" : /[a-z]/i.test(c) ? "#22d3ee" : /[0-9]/.test(c) ? "#a78bfa" : "#fb7185";
      ctx.fillStyle = col; ctx.fillText(c === "\n" ? "⏎" : c === " " ? "␣" : c, x, y);
    });
    ctx.textAlign = "left";
  }

  /* ---------------- wiring ---------------- */
  function setStatus() {
    const last = S.hist[S.hist.length - 1], v = S.val[S.val.length - 1];
    $("tgStats").innerHTML = [
      ["step", S.step], ["train loss (EMA)", last ? last[2].toFixed(3) : "—"], ["val loss", v ? v[1].toFixed(3) : "—"],
      ["bits / char", last ? (last[2] / Math.LN2).toFixed(2) : "—"], ["perplexity", last ? Math.exp(last[2]).toFixed(2) : "—"],
      ["ms / step", S.ms ? S.ms.toFixed(1) : "—"], ["tokens seen", T.fmtBig(S.tokens)], ["epochs", S.n ? (S.tokens / (S.n * 0.9)).toFixed(1) : "—"],
    ].map(([k, v]) => `<div class="stat"><div class="value">${v}</div><div class="label">${k}</div></div>`).join("");
  }
  function corpusText() { return S.corpus === "custom" ? $("tgCustom").value : CORPORA[S.corpus].text; }
  function init() {
    const text = corpusText();
    if (text.length < 200) { $("tgNote").textContent = "Custom text is too short: paste at least a few hundred characters."; return; }
    S.running = false; $("tgRun").textContent = "▶ Train"; $("tgRun").classList.remove("active");
    S.hist = []; S.val = []; S.step = 0; S.lastSample = 0; S.tokens = 0; attnData = null; embData = null;
    send({ type: "init", text, cfg: cfg(), lr: +$("tgLR").value, B: +$("tgB").value, seed: 1 + Math.floor(Math.random() * 1000) });
  }
  listeners.push(m => {
    if (m.type === "ready") {
      S.params = m.params; S.vocab = m.vocab; S.chars = m.chars; S.n = m.n;
      if (m.val0) S.val.push([0, m.val0]);
      drawDiagram(); drawLoss && drawLoss(); setStatus(); drawAttn && drawAttn(); drawEmb && drawEmb();
      $("tgNote").innerHTML = `Model ready: <b>${m.params.toLocaleString()}</b> parameters, vocabulary of <b>${m.vocab}</b> characters, ${m.n.toLocaleString()} characters of text (90% train / 10% validation). Untrained loss should be ≈ ln ${m.vocab} = ${Math.log(m.vocab).toFixed(2)}.`;
      $("tgSample").textContent = "(untrained model: press Generate to see random characters)";
    } else if (m.type === "progress") {
      S.step = m.step; S.ms = m.ms; S.tokens = m.tokens;
      S.hist.push([m.step, m.loss, m.ema]); if (S.hist.length > 4000) S.hist = S.hist.filter((_, i) => i % 2 === 0);
      if (m.val != null) S.val.push([m.step, m.val]);
      if (S.running && m.step - S.lastSample >= S.sampleEvery) { S.lastSample = m.step; sample(); }
      throttleDraw();
    } else if (m.type === "sample") {
      const p = m.text.slice(0, m.promptLen), rest = m.text.slice(m.promptLen);
      $("tgSample").innerHTML = `<span style="color:#f5a524">${T.esc(p)}</span>${T.esc(rest)}`;
      $("tgSampleStep").textContent = `sampled at step ${S.step}`;
    } else if (m.type === "probe") {
      const items = m.probs.map((p, i) => ({ label: JSON.stringify(m.chars[i]).slice(1, -1).replace("\\n", "⏎") || "␣", value: p })).sort((a, b) => b.value - a.value).slice(0, 10);
      items.forEach(it => { if (it.label === " ") it.label = "␣"; });
      T.bars($("tgProbe"), items, { hue: "q", digits: 3, max: 1 });
    } else if (m.type === "attn") { attnData = m; redrawAttn(); }
    else if (m.type === "emb") { const n = m.chars.length; embData = { P: pca2(m.wte, n, m.d), chars: m.chars }; drawEmb(); }
    else if (m.type === "error") { $("tgNote").textContent = "Error: " + m.msg; }
  });
  function redrawAttn() { const cv = $("tgAttn"); const h = attnHeight(); const w = cv.parentElement.clientWidth; const ctx = T.canvas(cv, w, h); attnChart(ctx); }
  let rafPending = false;
  function throttleDraw() { if (rafPending) return; rafPending = true; requestAnimationFrame(() => { rafPending = false; drawLoss(); setStatus(); }); }
  function sample() { send({ type: "sample", prompt: $("tgPrompt").value, n: +$("tgLen").value, temp: +$("tgTemp").value }); probe(); }
  function probe() { send({ type: "probe", prompt: $("tgPrompt").value, temp: +$("tgTemp").value }); }

  document.addEventListener("DOMContentLoaded", async () => {
    T.tabs($("tgCorpus"), v => {
      S.corpus = v; $("tgCustomWrap").style.display = v === "custom" ? "" : "none";
      $("tgCorpusNote").textContent = CORPORA[v].note;
      if (CORPORA[v].prompt) $("tgPrompt").value = CORPORA[v].prompt;
      $("tgAttnText").value = (CORPORA[v].text || "").slice(0, 24);
    });
    ["tgD", "tgL", "tgH", "tgCtx"].forEach(id => T.slider(id, () => {
      // heads must divide d
      const d = +$("tgD").value, h = $("tgH"); if (d % +h.value) h.value = [4, 2, 1].find(x => d % x === 0);
      const o = document.querySelector('output[for="tgH"]'); if (o) o.textContent = h.value;
      drawDiagram();
    }));
    T.slider("tgLR", v => send({ type: "set", lr: v }), v => v.toExponential(1));
    T.slider("tgB", v => send({ type: "set", B: v }));
    T.slider("tgTemp", () => {}, v => v.toFixed(2));
    T.slider("tgLen", () => {});
    drawLoss = T.fitCanvas($("tgLoss"), .42, lossChart, 320);
    drawAttn = redrawAttn; redrawAttn(); window.addEventListener("resize", () => redrawAttn());
    drawEmb = T.fitCanvas($("tgEmb"), .55, embChart, 380);
    drawDiagram(); setStatus();
    await startHost();
    $("tgInit").onclick = init;
    $("tgRun").onclick = () => {
      if (!S.vocab) init();
      S.running = !S.running;
      $("tgRun").textContent = S.running ? "⏸ Pause" : "▶ Train"; $("tgRun").classList.toggle("active", S.running);
      send({ type: S.running ? "start" : "pause" });
    };
    $("tgStep").onclick = () => { if (!S.vocab) init(); send({ type: "step", n: 1 }); };
    $("tgStep10").onclick = () => { if (!S.vocab) init(); send({ type: "step", n: 25 }); };
    $("tgGen").onclick = sample;
    $("tgPrompt").addEventListener("input", probe);
    $("tgShowAttn").onclick = () => send({ type: "attn", text: $("tgAttnText").value });
    $("tgShowEmb").onclick = () => send({ type: "emb" });
    init();
  });
})();
