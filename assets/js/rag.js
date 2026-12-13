/* RAG & agents page */
(function () {
  const $ = id => document.getElementById(id);
  const C = { q: "#f5a524", k: "#22d3ee", v: "#a78bfa", o: "#34d399", r: "#fb7185", b: "#60a5fa", dim: "#5f6f8f", line: "#22304d", muted: "#93a3c0" };

  /* ---------- the knowledge base: short facts from this site ---------- */
  const DOCS = [
    ["Attention", "Scaled dot-product attention computes softmax(QK^T / sqrt(d_k)) V. Queries are compared with keys and the weights mix the values."],
    ["Multi-head attention", "Multi-head attention splits the model width into several heads that attend in parallel and are concatenated, letting the model track several relations at once."],
    ["KV cache", "During generation the keys and values of past tokens are cached so each new token only computes its own query, key and value. The cache grows linearly with context length."],
    ["Grouped-query attention", "Grouped-query attention shares each key/value head among several query heads, shrinking the KV cache by the group factor with little quality loss."],
    ["FlashAttention", "FlashAttention computes exact attention in tiles held in on-chip SRAM using an online softmax, avoiding writing the full attention matrix to GPU memory."],
    ["RoPE", "Rotary position embeddings rotate query and key vectors by an angle proportional to position, so their dot product depends on relative distance."],
    ["LoRA", "LoRA freezes the pretrained weights and learns a low-rank update B times A, training well under one percent of the parameters."],
    ["QLoRA", "QLoRA stores the frozen base model in 4-bit NF4 and trains LoRA adapters in 16-bit, fitting a 65B fine-tune on a single 48 GB GPU."],
    ["Quantization", "Quantization stores weights in fewer bits, such as int8 or int4, with a scale per group. GPTQ and AWQ reduce the error using calibration data."],
    ["Distillation", "Knowledge distillation trains a small student to match a large teacher's output distribution using a temperature-softened KL divergence."],
    ["DPO", "Direct preference optimization fine-tunes a policy on chosen and rejected answer pairs without training a separate reward model."],
    ["Diffusion", "Diffusion models learn to reverse a gradual noising process; a network predicts the noise and sampling denoises step by step."],
    ["Flow matching", "Flow matching trains a velocity field that transports noise to data along straight paths, enabling fewer sampling steps."],
    ["Vision Transformer", "A Vision Transformer cuts an image into 16 by 16 patches, embeds each patch as a token and processes them with a standard Transformer encoder."],
    ["Whisper", "Whisper is an encoder-decoder Transformer trained on 680,000 hours of audio to transcribe and translate speech from log-mel spectrograms."],
    ["V-JEPA", "V-JEPA learns video representations by predicting the latent features of masked spacetime regions instead of reconstructing pixels."],
    ["PagedAttention", "vLLM's PagedAttention stores the KV cache in fixed-size blocks like virtual memory pages, eliminating fragmentation and enabling sharing."],
    ["Mixture of experts", "A mixture-of-experts layer routes each token to a few of many feed-forward experts, increasing parameters without increasing compute per token."],
    ["Mamba", "Mamba is a selective state-space model whose recurrence parameters depend on the input, giving linear-time sequence modelling with a constant-size state."],
    ["Scaling laws", "Chinchilla scaling suggests about 20 training tokens per parameter for compute-optimal training; loss falls as a power law in compute."],
    ["Speculative decoding", "Speculative decoding drafts several tokens with a cheap model and verifies them in one pass of the large model, preserving the output distribution."],
    ["Chain of thought", "Chain-of-thought prompting has the model write intermediate reasoning steps, which adds serial computation and improves multi-step problem solving."],
    ["Sparse autoencoders", "Sparse autoencoders decompose model activations into many sparsely active features that are often human-interpretable."],
    ["Tokenization", "Byte-pair encoding builds a vocabulary by repeatedly merging the most frequent pair of symbols; GPT-style tokenizers work on bytes."],
  ];

  /* ---------- a tiny but real embedding: TF-IDF over words + char trigrams, L2-normalized ---------- */
  const STOP = new Set("a an the of and or to in on by with is are be it its as for from that this into each so than which such using".split(" "));
  const feats = s => {
    const words = s.toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(w => w && !STOP.has(w));
    const f = [];
    words.forEach(w => { f.push("w:" + w); const p = `#${w}#`; for (let i = 0; i + 3 <= p.length; i++) f.push("c:" + p.slice(i, i + 3)); });
    return f;
  };
  const df = new Map(); DOCS.forEach(([t, d]) => new Set(feats(t + " " + d)).forEach(f => df.set(f, (df.get(f) || 0) + 1)));
  const idf = f => Math.log((DOCS.length + 1) / ((df.get(f) || 0) + 1)) + 1;
  function embed(s) { const v = new Map(); feats(s).forEach(f => v.set(f, (v.get(f) || 0) + (f[0] === "w" ? 2 : 1) * idf(f))); let n = 0; v.forEach(x => (n += x * x)); n = Math.sqrt(n) || 1; v.forEach((x, k) => v.set(k, x / n)); return v; }
  const cos = (a, b) => { let s = 0; const [sm, lg] = a.size < b.size ? [a, b] : [b, a]; sm.forEach((x, k) => { const y = lg.get(k); if (y) s += x * y; }); return s; };
  const DV = DOCS.map(([t, d]) => embed(t + " " + d));
  // BM25 over words for the hybrid demo
  const docWords = DOCS.map(([t, d]) => feats(t + " " + d).filter(f => f[0] === "w"));
  const avgdl = docWords.reduce((s, w) => s + w.length, 0) / DOCS.length;
  function bm25(q, k1 = 1.2, b = .75) {
    const qw = feats(q).filter(f => f[0] === "w");
    return docWords.map(ws => qw.reduce((s, w) => { const tf = ws.filter(x => x === w).length; if (!tf) return s; const n = DOCS.filter((_, i) => docWords[i].includes(w)).length; const id = Math.log(1 + (DOCS.length - n + .5) / (n + .5)); return s + id * tf * (k1 + 1) / (tf + k1 * (1 - b + b * ws.length / avgdl)); }, 0));
  }
  function retrieve(q, mode = "dense") {
    const dense = DV.map(v => cos(embed(q), v)), sparse = bm25(q);
    if (mode === "dense") return dense.map((s, i) => ({ i, s }));
    if (mode === "bm25") return sparse.map((s, i) => ({ i, s }));
    // reciprocal rank fusion
    const rank = arr => { const o = arr.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s); const r = []; o.forEach((x, k) => (r[x.i] = k + 1)); return r; };
    const rd = rank(dense), rs = rank(sparse);
    return DOCS.map((_, i) => ({ i, s: 1 / (60 + rd[i]) + 1 / (60 + rs[i]) }));
  }
  T.ragRetrieve = retrieve;

  /* ---------- 1. search playground ---------- */
  function searchUI() {
    let mode = "dense";
    const go = () => {
      const q = $("ragQ").value, k = +$("ragK").value;
      const res = retrieve(q, mode).sort((a, b) => b.s - a.s);
      const top = res.slice(0, k), mx = Math.max(1e-9, res[0].s);
      $("ragRes").innerHTML = res.slice(0, 8).map((r, n) => `<div class="rag-hit ${n < k ? "in" : ""}"><div class="rag-score"><i style="width:${100 * r.s / mx}%"></i><span>${mode === "hybrid" ? r.s.toFixed(4) : r.s.toFixed(3)}</span></div><b>${DOCS[r.i][0]}</b> <span class="muted small">${DOCS[r.i][1]}</span></div>`).join("");
      $("ragPrompt").textContent = `System: Answer using ONLY the context. Cite sources as [n]. If the answer is not in the context, say so.\n\n${top.map((r, n) => `[${n + 1}] ${DOCS[r.i][0]}: ${DOCS[r.i][1]}`).join("\n")}\n\nUser: ${q}`;
      $("ragTok").textContent = `≈ ${Math.round($("ragPrompt").textContent.length / 4)} tokens of context`;
    };
    T.tabs($("ragMode"), v => { mode = v; go(); });
    $("ragQ").addEventListener("input", go); T.slider("ragK", go);
    document.querySelectorAll("[data-ragq]").forEach(b => (b.onclick = () => { $("ragQ").value = b.dataset.ragq; go(); }));
  }

  /* ---------- 2. chunking ---------- */
  function chunkUI() {
    const text = "Retrieval-augmented generation grounds a language model in external documents. First, documents are split into chunks. Each chunk is embedded into a vector and stored in an index. At query time, the question is embedded and the nearest chunks are retrieved. The retrieved text is inserted into the prompt, and the model answers with citations. Chunk size is a trade-off: small chunks are precise but lose context, while large chunks keep context but dilute the embedding and waste prompt tokens. Overlap prevents facts from being cut in half at a boundary. Structure-aware chunking splits on headings, paragraphs or code blocks instead of fixed character counts.";
    const cols = ["rgba(245,165,36,.28)", "rgba(34,211,238,.25)", "rgba(167,139,250,.3)", "rgba(52,211,153,.25)", "rgba(251,113,133,.25)", "rgba(96,165,250,.28)"];
    const go = () => {
      const size = +$("chSize").value, ov = Math.min(+$("chOv").value, size - 10), words = text.split(" ");
      const chunks = []; for (let s = 0; s < words.length; s += Math.max(1, size - ov)) { chunks.push([s, Math.min(words.length, s + size)]); if (s + size >= words.length) break; }
      // colour each word by the LAST chunk covering it; underline overlaps
      $("chOut").innerHTML = words.map((w, i) => { const cs = chunks.map((c, j) => (i >= c[0] && i < c[1] ? j : -1)).filter(j => j >= 0); return `<span style="background:${cols[cs[0] % cols.length]};${cs.length > 1 ? `box-shadow:inset 0 -3px 0 ${cols[cs[1] % cols.length].replace(/[\d.]+\)$/, "1)")}` : ""};padding:1px 0">${w}</span>`; }).join(" ");
      $("chStats").textContent = `${chunks.length} chunks · ${size} words each · ${ov} words overlap · ${(100 * (chunks.reduce((s, c) => s + c[1] - c[0], 0) / words.length - 1)).toFixed(0)}% storage overhead`;
    };
    T.slider("chSize", go); T.slider("chOv", go);
  }

  /* ---------- 3. approximate nearest neighbour: IVF ---------- */
  function ivfUI() {
    const cv = $("ivfCanvas"); if (!cv) return;
    let nlist = 12, nprobe = 2, q = [.62, .4], pts = [], cents = [], assign = [];
    const r = T.rng(4);
    for (let c = 0; c < 9; c++) { const cx = .1 + .8 * r(), cy = .1 + .8 * r(); for (let i = 0; i < 70; i++) pts.push([T.clamp(cx + .08 * r.normal(), 0, 1), T.clamp(cy + .08 * r.normal(), 0, 1)]); }
    const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    function kmeans() {
      const rr = T.rng(7); cents = Array.from({ length: nlist }, () => pts[Math.floor(rr() * pts.length)].slice());
      for (let it = 0; it < 12; it++) {
        assign = pts.map(p => { let b = 0, bd = 9; cents.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; b = j; } }); return b; });
        cents = cents.map((c, j) => { const m = pts.filter((_, i) => assign[i] === j); return m.length ? [T.mean(m.map(p => p[0])), T.mean(m.map(p => p[1]))] : c; });
      }
    }
    const K = 10;
    const draw = ctx => {
      const { W, H } = ctx; ctx.clearRect(0, 0, W, H);
      const X = x => 10 + (W - 20) * x, Y = y => 10 + (H - 20) * y;
      const order = cents.map((c, j) => ({ j, d: d2(q, c) })).sort((a, b) => a.d - b.d), probed = new Set(order.slice(0, nprobe).map(o => o.j));
      const truth = pts.map((p, i) => ({ i, d: d2(p, q) })).sort((a, b) => a.d - b.d).slice(0, K).map(o => o.i);
      const cand = pts.map((p, i) => i).filter(i => probed.has(assign[i]));
      const found = cand.map(i => ({ i, d: d2(pts[i], q) })).sort((a, b) => a.d - b.d).slice(0, K).map(o => o.i);
      const recall = found.filter(i => truth.includes(i)).length / K;
      // Voronoi-ish background via coarse grid
      const g = 6;
      for (let x = 0; x < W; x += g) for (let y = 0; y < H; y += g) {
        const p = [(x - 10) / (W - 20), (y - 10) / (H - 20)]; let b = 0, bd = 9; cents.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; b = j; } });
        ctx.fillStyle = probed.has(b) ? "rgba(34,211,238,.10)" : (b % 2 ? "rgba(255,255,255,.015)" : "rgba(255,255,255,.035)"); ctx.fillRect(x, y, g, g);
      }
      pts.forEach((p, i) => { ctx.fillStyle = found.includes(i) ? C.o : truth.includes(i) ? C.r : probed.has(assign[i]) ? "rgba(34,211,238,.7)" : "rgba(147,163,192,.35)"; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), found.includes(i) || truth.includes(i) ? 3.6 : 2.2, 0, 7); ctx.fill(); });
      cents.forEach((c, j) => { ctx.strokeStyle = probed.has(j) ? C.k : C.dim; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(c[0]) - 5, Y(c[1]) - 5); ctx.lineTo(X(c[0]) + 5, Y(c[1]) + 5); ctx.moveTo(X(c[0]) + 5, Y(c[1]) - 5); ctx.lineTo(X(c[0]) - 5, Y(c[1]) + 5); ctx.stroke(); });
      ctx.lineWidth = 1; ctx.fillStyle = C.q; ctx.beginPath(); ctx.arc(X(q[0]), Y(q[1]), 7, 0, 7); ctx.fill();
      ctx.fillStyle = "#070b14"; ctx.font = "bold 10px Inter"; ctx.fillText("q", X(q[0]) - 3, Y(q[1]) + 3.5);
      $("ivfStats").innerHTML = `scanned <b>${cand.length}</b> / ${pts.length} vectors (${(100 * cand.length / pts.length).toFixed(0)}%) · recall@${K} = <b class="${recall > .9 ? "o" : "r"}">${(recall * 100).toFixed(0)}%</b> <span class="muted">(green = found true neighbours, red = missed true neighbours)</span>`;
    };
    kmeans();
    const redraw = T.fitCanvas(cv, .55, draw, 420);
    cv.addEventListener("click", e => { const b = cv.getBoundingClientRect(); q = [(e.clientX - b.left - 10) / (b.width - 20), (e.clientY - b.top - 10) / (b.height - 20)]; redraw(); });
    T.slider("ivfList", v => { nlist = v; kmeans(); const p = $("ivfProbe"); p.max = v; if (+p.value > v) p.value = v; redraw(); });
    T.slider("ivfProbe", v => { nprobe = v; redraw(); });
  }

  /* ---------- 4. ReAct agent trace with real tools ---------- */
  function agentUI() {
    const root = $("agentChat"); if (!root) return;
    const tools = {
      search: q => { const r = retrieve(q, "hybrid").sort((a, b) => b.s - a.s).slice(0, 2); return r.map(x => `${DOCS[x.i][0]}: ${DOCS[x.i][1]}`).join("\n"); },
      calculator: e => { if (!/^[\d\s+\-*/().e]+$/.test(e)) return "error: unsupported expression"; try { return String(+Function(`"use strict";return (${e})`)().toPrecision(6)); } catch (x) { return "error"; } },
    };
    const SCRIPTS = {
      kv: { q: "How much KV cache does a 32-layer model with 8 KV heads of dim 128 need for 8,192 tokens in bf16?", steps: [
        ["think", "I need the KV cache formula. Let me look it up in the knowledge base."],
        ["tool", "search", "KV cache keys values grows with context length"],
        ["think", "The cache stores K and V for every layer and token: bytes = 2 × layers × kv_heads × head_dim × tokens × 2 bytes. Compute it."],
        ["tool", "calculator", "2*32*8*128*8192*2/1e9"],
        ["answer", "About 1.07 GB per sequence: 2 (K and V) × 32 layers × 8 KV heads × 128 dims × 8,192 tokens × 2 bytes. Grouped-query attention is why this is 4× smaller than with 32 KV heads. [search: KV cache, Grouped-query attention]"],
      ] },
      lora: { q: "What fraction of a 4096×4096 matrix's parameters does a rank-16 LoRA train?", steps: [
        ["think", "LoRA learns B (d×r) and A (r×k). Let me confirm."],
        ["tool", "search", "LoRA low-rank update parameters"],
        ["tool", "calculator", "(4096*16+16*4096)/(4096*4096)*100"],
        ["answer", "≈ 0.78%: 131,072 trainable parameters versus 16.8M frozen ones for that matrix."],
      ] },
      unknown: { q: "Who won the 1998 football World Cup?", steps: [
        ["think", "Let me check whether the knowledge base covers this."],
        ["tool", "search", "1998 football World Cup winner"],
        ["think", "The retrieved passages are about Transformers and unrelated to the question. I should not answer from these sources."],
        ["answer", "The provided knowledge base doesn't contain this information, so I can't answer from it. (A grounded RAG system should say so rather than guess.)"],
      ] },
    };
    let script = SCRIPTS.kv, i = 0;
    const render = () => {
      const msgs = [`<div class="msg user"><span class="who">user</span>${T.esc(script.q)}</div>`];
      script.steps.slice(0, i).forEach(s => {
        if (s[0] === "think") msgs.push(`<div class="msg think"><span class="who">thought</span>${T.esc(s[1])}</div>`);
        if (s[0] === "tool") { msgs.push(`<div class="msg tool"><span class="who">action → ${s[1]}</span>${T.esc(JSON.stringify({ tool: s[1], input: s[2] }))}</div>`); msgs.push(`<div class="msg obs"><span class="who">observation</span>${T.esc(tools[s[1]](s[2]))}</div>`); }
        if (s[0] === "answer") msgs.push(`<div class="msg"><span class="who" style="color:#34d399">final answer</span>${T.esc(s[1])}</div>`);
      });
      root.innerHTML = msgs.join(""); root.scrollTop = root.scrollHeight;
      $("agentNext").disabled = i >= script.steps.length;
      $("agentInfo").textContent = `step ${i} / ${script.steps.length} · LLM calls so far: ${script.steps.slice(0, i).filter(s => s[0] !== "tool").length + (i ? 1 : 0)}`;
    };
    T.tabs($("agentPick"), v => { script = SCRIPTS[v]; i = 0; render(); });
    $("agentNext").onclick = () => { if (i < script.steps.length) i++; render(); };
    $("agentAll").onclick = () => { i = script.steps.length; render(); };
    $("agentReset").onclick = () => { i = 0; render(); };
  }

  /* ---------- 5. MCP message flow ---------- */
  function mcpUI() {
    const root = $("mcpStepper"); if (!root) return;
    const J = o => `<pre class="mono small" style="margin:.4rem 0">${T.esc(JSON.stringify(o, null, 2))}</pre>`;
    const steps = [
      { title: "1 · initialize", html: `<p>The <b>host</b> (e.g. an IDE or chat app) starts an MCP <b>client</b> that connects to a <b>server</b> over stdio (local process) or Streamable HTTP (remote). They negotiate protocol version and capabilities.</p>${J({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: { sampling: {} }, clientInfo: { name: "my-host", version: "1.0" } } })}` },
      { title: "2 · discover tools", html: `<p>The client asks what the server offers. Each tool has a name, a description (which the <i>model</i> reads) and a JSON Schema for its input.</p>${J({ jsonrpc: "2.0", id: 2, method: "tools/list" })}${J({ jsonrpc: "2.0", id: 2, result: { tools: [{ name: "search_papers", description: "Search arXiv by keyword", inputSchema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } }] } })}` },
      { title: "3 · the model decides to call", html: `<p>The host passes these tool definitions to the LLM. The model emits a tool call, a structured output produced by the same next-token prediction, fine-tuned to follow the schema.</p>${J({ type: "tool_use", name: "search_papers", input: { query: "selective state space models" } })}` },
      { title: "4 · tools/call", html: `<p>The client forwards the call to the server, which runs it and returns content blocks.</p>${J({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "search_papers", arguments: { query: "selective state space models" } } })}${J({ jsonrpc: "2.0", id: 3, result: { content: [{ type: "text", text: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023) …" }] } })}` },
      { title: "5 · back to the model", html: `<p>The result is appended to the conversation as a tool result, and the model continues, either answering or calling more tools. That is the whole agent loop: <b>LLM → tool call → observation → LLM …</b> until it stops.</p><p class="small muted">Beyond tools, servers can expose <b>resources</b> (readable data such as files or DB rows) and <b>prompts</b> (templates). Clients can offer <b>sampling</b> (servers may request LLM completions), <b>roots</b> and <b>elicitation</b> (asking the user for input).</p>` },
    ];
    new T.Stepper(root, steps);
  }

  document.addEventListener("DOMContentLoaded", () => { searchUI(); chunkUI(); ivfUI(); agentUI(); mcpUI(); });
})();
