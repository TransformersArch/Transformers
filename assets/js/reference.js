/* Glossary + references pages */
(function () {
  const $ = id => document.getElementById(id);
  const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

  /* ---------------- references (primary sources) ---------------- */
  const REFS = [
    ["Foundations", [
      [2014, "Neural Machine Translation by Jointly Learning to Align and Translate", "Bahdanau, Cho, Bengio", "1409.0473"],
      [2017, "Attention Is All You Need", "Vaswani et al.", "1706.03762"],
      [2018, "BERT: Pre-training of Deep Bidirectional Transformers", "Devlin et al.", "1810.04805"],
      [2019, "Language Models are Unsupervised Multitask Learners (GPT-2)", "Radford et al.", null, "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"],
      [2020, "Language Models are Few-Shot Learners (GPT-3)", "Brown et al.", "2005.14165"],
      [2016, "Neural Machine Translation of Rare Words with Subword Units (BPE)", "Sennrich, Haddow, Birch", "1508.07909"],
      [2016, "Layer Normalization", "Ba, Kiros, Hinton", "1607.06450"],
      [2019, "Root Mean Square Layer Normalization", "Zhang, Sennrich", "1910.07467"],
      [2020, "GLU Variants Improve Transformer (SwiGLU)", "Shazeer", "2002.05202"],
      [2021, "RoFormer: Rotary Position Embedding", "Su et al.", "2104.09864"],
      [2021, "Train Short, Test Long: ALiBi", "Press, Smith, Lewis", "2108.12409"],
      [2023, "LLaMA: Open and Efficient Foundation Language Models", "Touvron et al.", "2302.13971"],
      [2024, "The Llama 3 Herd of Models", "Llama Team, Meta", "2407.21783"],
    ]],
    ["Attention efficiency & serving", [
      [2019, "Fast Transformer Decoding: One Write-Head is All You Need (MQA)", "Shazeer", "1911.02150"],
      [2023, "GQA: Training Generalized Multi-Query Transformer Models", "Ainslie et al.", "2305.13245"],
      [2022, "FlashAttention: Fast and Memory-Efficient Exact Attention", "Dao et al.", "2205.14135"],
      [2023, "FlashAttention-2", "Dao", "2307.08691"],
      [2024, "FlashAttention-3", "Shah et al.", "2407.08608"],
      [2023, "Efficient Memory Management for LLM Serving with PagedAttention (vLLM)", "Kwon et al.", "2309.06180"],
      [2022, "Orca: A Distributed Serving System for Transformer-Based Generative Models", "Yu et al.", null, "https://www.usenix.org/conference/osdi22/presentation/yu"],
      [2023, "Fast Inference from Transformers via Speculative Decoding", "Leviathan, Kalman, Matias", "2211.17192"],
      [2023, "Accelerating LLM Decoding with Speculative Sampling", "Chen et al.", "2302.01318"],
      [2024, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty", "Li et al.", "2401.15077"],
      [2023, "Efficient Streaming Language Models with Attention Sinks", "Xiao et al.", "2309.17453"],
      [2023, "Ring Attention with Blockwise Transformers", "Liu, Zaharia, Abbeel", "2310.01889"],
      [2023, "YaRN: Efficient Context Window Extension", "Peng et al.", "2309.00071"],
      [2023, "Extending Context Window via Positional Interpolation", "Chen et al.", "2306.15595"],
      [2023, "Lost in the Middle: How Language Models Use Long Contexts", "Liu et al.", "2307.03172"],
    ]],
    ["Mixture of experts & architecture", [
      [2017, "Outrageously Large Neural Networks: Sparsely-Gated MoE", "Shazeer et al.", "1701.06538"],
      [2021, "Switch Transformers", "Fedus, Zoph, Shazeer", "2101.03961"],
      [2024, "Mixtral of Experts", "Jiang et al.", "2401.04088"],
      [2024, "DeepSeekMoE", "Dai et al.", "2401.06066"],
      [2024, "DeepSeek-V2 (MLA)", "DeepSeek-AI", "2405.04434"],
      [2024, "DeepSeek-V3 Technical Report", "DeepSeek-AI", "2412.19437"],
      [2024, "Better & Faster LLMs via Multi-token Prediction", "Gloeckle et al.", "2404.19737"],
      [2022, "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (μP)", "Yang et al.", "2203.03466"],
      [2023, "Symbolic Discovery of Optimization Algorithms (Lion)", "Chen et al.", "2302.06675"],
      [2025, "Muon is Scalable for LLM Training", "Liu et al. (Moonshot AI)", "2502.16982"],
      [2023, "Editing Models with Task Arithmetic", "Ilharco et al.", "2212.04089"],
      [2023, "TIES-Merging", "Yadav et al.", "2306.01708"],
    ]],
    ["Scaling & distributed training", [
      [2020, "Scaling Laws for Neural Language Models", "Kaplan et al.", "2001.08361"],
      [2022, "Training Compute-Optimal Large Language Models (Chinchilla)", "Hoffmann et al.", "2203.15556"],
      [2024, "Chinchilla Scaling: A Replication Attempt", "Besiroglu et al.", "2404.10102"],
      [2023, "Scaling Data-Constrained Language Models", "Muennighoff et al.", "2305.16264"],
      [2019, "Megatron-LM: Training Multi-Billion Parameter Models Using Model Parallelism", "Shoeybi et al.", "1909.08053"],
      [2020, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", "Rajbhandari et al.", "1910.02054"],
      [2019, "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism", "Huang et al.", "1811.06965"],
      [2022, "Reducing Activation Recomputation in Large Transformer Models", "Korthikanti et al.", "2205.05198"],
      [2018, "Mixed Precision Training", "Micikevicius et al.", "1710.03740"],
    ]],
    ["Fine-tuning, alignment, distillation & quantization", [
      [2021, "LoRA: Low-Rank Adaptation of Large Language Models", "Hu et al.", "2106.09685"],
      [2023, "QLoRA: Efficient Finetuning of Quantized LLMs", "Dettmers et al.", "2305.14314"],
      [2022, "Training Language Models to Follow Instructions with Human Feedback (InstructGPT)", "Ouyang et al.", "2203.02155"],
      [2023, "Direct Preference Optimization", "Rafailov et al.", "2305.18290"],
      [2024, "DeepSeekMath (GRPO)", "Shao et al.", "2402.03300"],
      [2022, "Constitutional AI: Harmlessness from AI Feedback", "Bai et al.", "2212.08073"],
      [2015, "Distilling the Knowledge in a Neural Network", "Hinton, Vinyals, Dean", "1503.02531"],
      [2022, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", "Frantar et al.", "2210.17323"],
      [2023, "AWQ: Activation-aware Weight Quantization", "Lin et al.", "2306.00978"],
      [2022, "SmoothQuant", "Xiao et al.", "2211.10438"],
      [2022, "LLM.int8()", "Dettmers et al.", "2208.07339"],
      [2024, "LoRA Learns Less and Forgets Less", "Biderman et al.", "2405.09673"],
    ]],
    ["Reasoning & test-time compute", [
      [2022, "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "Wei et al.", "2201.11903"],
      [2022, "Large Language Models are Zero-Shot Reasoners", "Kojima et al.", "2205.11916"],
      [2023, "Self-Consistency Improves Chain of Thought Reasoning", "Wang et al.", "2203.11171"],
      [2023, "Let's Verify Step by Step (PRM800K)", "Lightman et al.", "2305.20050"],
      [2023, "Tree of Thoughts", "Yao et al.", "2305.10601"],
      [2024, "Scaling LLM Test-Time Compute Optimally", "Snell et al.", "2408.03314"],
      [2025, "DeepSeek-R1: Incentivizing Reasoning Capability via RL", "DeepSeek-AI", "2501.12948"],
      [2025, "s1: Simple Test-Time Scaling", "Muennighoff et al.", "2501.19393"],
      [2021, "Evaluating Large Language Models Trained on Code (Codex, pass@k)", "Chen et al.", "2107.03374"],
      [2023, "The Expressive Power of Transformers with Chain of Thought", "Merrill, Sabharwal", "2310.07923"],
    ]],
    ["RAG & agents", [
      [2020, "Retrieval-Augmented Generation for Knowledge-Intensive NLP", "Lewis et al.", "2005.11401"],
      [2020, "Dense Passage Retrieval", "Karpukhin et al.", "2004.04906"],
      [2020, "ColBERT: Efficient and Effective Passage Search", "Khattab, Zaharia", "2004.12832"],
      [2018, "Efficient and Robust ANN Search Using HNSW Graphs", "Malkov, Yashunin", "1603.09320"],
      [2023, "ReAct: Synergizing Reasoning and Acting in Language Models", "Yao et al.", "2210.03629"],
      [2023, "Toolformer", "Schick et al.", "2302.04761"],
      [2024, "Model Context Protocol specification", "Anthropic & contributors", null, "https://modelcontextprotocol.io"],
    ]],
    ["State-space models & linear attention", [
      [2020, "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention", "Katharopoulos et al.", "2006.16236"],
      [2021, "Efficiently Modeling Long Sequences with Structured State Spaces (S4)", "Gu, Goel, Ré", "2111.00396"],
      [2023, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "Gu, Dao", "2312.00752"],
      [2024, "Transformers are SSMs (Mamba-2)", "Dao, Gu", "2405.21060"],
      [2023, "RWKV: Reinventing RNNs for the Transformer Era", "Peng et al.", "2305.13048"],
      [2023, "Retentive Network (RetNet)", "Sun et al.", "2307.08621"],
      [2024, "Gated Delta Networks", "Yang, Kautz, Hatamizadeh", "2412.06464"],
      [2024, "Jamba: A Hybrid Transformer-Mamba Language Model", "Lieber et al.", "2403.19887"],
      [2024, "Repeat After Me: Transformers are Better than SSMs at Copying", "Jelassi et al.", "2402.01032"],
      [2023, "Zoology: Measuring and Improving Recall in Efficient Language Models", "Arora et al.", "2312.04927"],
    ]],
    ["Multimodal & generative", [
      [2020, "An Image is Worth 16x16 Words (ViT)", "Dosovitskiy et al.", "2010.11929"],
      [2021, "Learning Transferable Visual Models From Natural Language Supervision (CLIP)", "Radford et al.", "2103.00020"],
      [2023, "Visual Instruction Tuning (LLaVA)", "Liu et al.", "2304.08485"],
      [2020, "Denoising Diffusion Probabilistic Models", "Ho, Jain, Abbeel", "2006.11239"],
      [2021, "Denoising Diffusion Implicit Models", "Song, Meng, Ermon", "2010.02502"],
      [2022, "Classifier-Free Diffusion Guidance", "Ho, Salimans", "2207.12598"],
      [2022, "High-Resolution Image Synthesis with Latent Diffusion Models", "Rombach et al.", "2112.10752"],
      [2023, "Scalable Diffusion Models with Transformers (DiT)", "Peebles, Xie", "2212.09748"],
      [2023, "Flow Matching for Generative Modeling", "Lipman et al.", "2210.02747"],
      [2022, "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", "Radford et al.", "2212.04356"],
      [2023, "Simple and Controllable Music Generation (MusicGen)", "Copet et al.", "2306.05284"],
      [2022, "High Fidelity Neural Audio Compression (EnCodec)", "Défossez et al.", "2210.13438"],
    ]],
    ["Self-supervised video & world models", [
      [2023, "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)", "Assran et al.", "2301.08243"],
      [2024, "Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)", "Bardes et al.", "2404.08471"],
      [2025, "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", "Assran et al.", "2506.09985"],
      [2022, "VideoMAE", "Tong et al.", "2203.12602"],
      [2020, "Bootstrap Your Own Latent (BYOL)", "Grill et al.", "2006.07733"],
      [2022, "A Path Towards Autonomous Machine Intelligence", "LeCun", null, "https://openreview.net/forum?id=BZ5a1r-kVsf"],
    ]],
    ["Interpretability", [
      [2021, "A Mathematical Framework for Transformer Circuits", "Elhage et al.", null, "https://transformer-circuits.pub/2021/framework/index.html"],
      [2022, "In-context Learning and Induction Heads", "Olsson et al.", "2209.11895"],
      [2022, "Toy Models of Superposition", "Elhage et al.", "2209.10652"],
      [2023, "Towards Monosemanticity", "Bricken et al.", null, "https://transformer-circuits.pub/2023/monosemantic-features"],
      [2024, "Scaling Monosemanticity", "Templeton et al.", null, "https://transformer-circuits.pub/2024/scaling-monosemanticity/"],
      [2022, "Interpretability in the Wild: IOI Circuit in GPT-2 Small", "Wang et al.", "2211.00593"],
      [2022, "Locating and Editing Factual Associations in GPT (ROME)", "Meng et al.", "2202.05262"],
      [2023, "Eliciting Latent Predictions with the Tuned Lens", "Belrose et al.", "2303.08112"],
      [2024, "Refusal in Language Models Is Mediated by a Single Direction", "Arditi et al.", "2406.11717"],
      [2024, "Scaling and Evaluating Sparse Autoencoders (TopK)", "Gao et al.", "2406.04093"],
    ]],
    ["Evaluation & safety", [
      [2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", "Zheng et al.", "2306.05685"],
      [2024, "Adding Error Bars to Evals", "Miller", "2411.00640"],
      [2023, "Universal and Transferable Adversarial Attacks on Aligned LMs (GCG)", "Zou et al.", "2307.15043"],
      [2024, "Alignment Faking in Large Language Models", "Greenblatt et al.", "2412.14093"],
      [2023, "Are Emergent Abilities of LLMs a Mirage?", "Schaeffer et al.", "2304.15004"],
      [2024, "Detecting Hallucinations in LLMs Using Semantic Entropy", "Farquhar et al.", null, "https://www.nature.com/articles/s41586-024-07421-0"],
      [2025, "Why Language Models Hallucinate", "Kalai et al.", "2509.04664"],
      [2024, "HarmBench", "Mazeika et al.", "2402.04249"],
    ]],
  ];

  function renderRefs() {
    const root = $("refList"); if (!root) return;
    const go = () => {
      const q = ($("refQ").value || "").toLowerCase();
      let total = 0;
      root.innerHTML = REFS.map(([g, items]) => {
        const f = items.filter(r => !q || (r[1] + " " + r[2] + " " + r[0]).toLowerCase().includes(q)).sort((a, b) => a[0] - b[0]);
        total += f.length; if (!f.length) return "";
        return `<h3 id="${slug(g)}">${g}</h3><ul class="ref-list">${f.map(([y, t, a, ax, url]) => `<li><span class="yr">${y}</span><a href="${ax ? "https://arxiv.org/abs/" + ax : url}" target="_blank" rel="noopener">${T.esc(t)}</a> <span class="muted small">· ${T.esc(a)}${ax ? ` · arXiv:${ax}` : ""}</span></li>`).join("")}</ul>`;
      }).join("");
      $("refCount").textContent = `${total} papers`;
    };
    $("refQ").addEventListener("input", go); go();
  }

  function renderGlossary() {
    const root = $("glList"); if (!root || !window.GLOSSARY) return;
    const all = [...window.GLOSSARY].sort((a, b) => a.t.localeCompare(b.t));
    const go = () => {
      const q = ($("glQ").value || "").toLowerCase();
      const f = all.filter(g => !q || (g.t + " " + g.d + " " + (g.a || []).join(" ")).toLowerCase().includes(q));
      const letters = [...new Set(f.map(g => g.t[0].toUpperCase()))];
      $("glLetters").innerHTML = letters.map(l => `<a href="#gl-${l}">${l}</a>`).join("");
      root.innerHTML = letters.map(l => `<h3 id="gl-${l}">${l}</h3><dl class="gl-list">${f.filter(g => g.t[0].toUpperCase() === l).map(g => `<dt id="${slug(g.t)}">${T.esc(g.t)}${g.a && g.a.length ? ` <span class="muted small">(${T.esc(g.a.join(", "))})</span>` : ""}</dt><dd>${T.esc(g.d)} <a href="${g.p}">Deep dive →</a></dd>`).join("")}</dl>`).join("");
      $("glCount").textContent = `${f.length} terms`;
      if (location.hash && !q) { const el = document.getElementById(location.hash.slice(1)); if (el) el.scrollIntoView(); }
    };
    $("glQ").addEventListener("input", go); go();
  }

  document.addEventListener("DOMContentLoaded", () => { renderRefs(); renderGlossary(); });
})();
