# Transformers, Visually

**Live site:** https://transformersarch.github.io/

An interactive, animated field guide to the Transformer architecture and the ideas built on it. Every concept has a
visual, the real maths with real numbers, and widgets that compute live in your browser.

| Page | What's inside |
|---|---|
| [Home](index.html) | Animated attention hero, learning path, the whole Transformer in four equations |
| [Architecture](architecture.html) | Clickable architecture map (enc-dec / decoder-only / encoder-only), live BPE trainer, embeddings & analogies, sinusoidal PE heatmap, RoPE rotation, residual-gradient simulation, LayerNorm/RMSNorm calculator, activations, MoE router, a full block computed number by number, autoregressive generation with KV cache, sampler (temperature / top-k / top-p), cross-entropy, parameter/FLOP/memory calculator, field notes |
| [Attention](attention.html) | Colour-mixing intuition, Q/K/V, six worked sentence examples with four head types, an editable step-by-step attention calculator (click any cell to see its arithmetic), why √dₖ, softmax, masks, multi-head animation, head zoo (induction heads, sinks…), cross-attention alignment, O(n²), FlashAttention online softmax, MHA/GQA/MQA, KV-cache planner, field notes |
| [Audio · Image · Video](generative.html) | ViT patchify, CLIP contrastive training (real gradient descent), VLM pipeline, diffusion forward/reverse (DDIM), classifier-free guidance (real Langevin sampling), flow matching, latent diffusion & DiT, VQ + AR image generation, live STFT/mel spectrogram, Whisper, RVQ codecs, MusicGen delay pattern, video spacetime patches & attention patterns, vLLM PagedAttention & continuous batching, generation-cost planner, field notes |
| [Fine-tune · Distil · Quantize](training.html) | Lifecycle, training-memory calculator, LoRA & truncated SVD, PEFT family, QLoRA/NF4, SFT masking, RLHF, DPO, GRPO, distillation trainer, forward vs reverse KL, bit-layout inspector (FP32…FP8, INT8/4), tensor quantization, SmoothQuant, GPTQ vs RTN (real OBQ updates), serving & training capacity planners, field notes |
| [V-JEPA](vjepa.html) | Why latent prediction beats pixels, paradigm comparison, architecture, animated training step, mask lab, collapse & EMA, token/compute calculator, PyTorch pseudocode, attentive probing, results, V-JEPA 2 & latent-space CEM planning, field notes |
| [Tiny GPT (live)](tinygpt.html) | Design a decoder-only Transformer, then train it **for real** in a Web Worker (hand-written backprop + AdamW, gradient-checked) on Shakespeare, names, arithmetic, copy/reverse or your own text. Live loss/val curves, samples, next-char probabilities, attention maps of your model, PCA of learned embeddings |
| [Scaling & distributed](scaling.html) | Chinchilla IsoFLOP curves (Besiroglu et al. refit), over-training calculator, 6ND training-time/cost calculator, animated DDP/FSDP/tensor/pipeline/expert/context parallelism, GPipe vs 1F1B bubble simulator, ZeRO memory, roofline & MFU, mixed precision, stability |
| [Advanced techniques](advanced.html) | MoE router load simulator (aux loss vs aux-loss-free bias), RoPE scaling (PI / NTK / YaRN), speculative decoding verified exact by Monte Carlo + speed-up curves, MHA/GQA/MQA/MLA KV calculator, MTP, μP, optimizer race (SGD/momentum/Adam/Lion/preconditioned) + Muon, task arithmetic vs TIES merging |
| [Reasoning](reasoning.html) | Why CoT adds serial compute (scratchpad stepper), self-consistency vs best-of-N vs pass@N simulator, unbiased pass@k calculator, PRM-guided tree search (sample / greedy / beam / best-first), RL from verifiable rewards (o1, R1, GRPO), test-time scaling, serving implications |
| [RAG & agents](rag-agents.html) | Real in-browser retriever (TF-IDF+trigrams, BM25, hybrid RRF) with prompt assembly, chunker, IVF vector-index recall demo, index comparison & capacity maths, reranking, ReAct trace with live tools, MCP JSON-RPC session stepper, prompt-injection notes |
| [State-space models](ssm.html) | KV cache vs recurrent state, linear-attention associativity (verified numerically), decay/delta-rule family table, S4 discretization, Mamba selectivity demo, animated parallel scan, Mamba-2 SSD, recall limits, hybrid models |
| [Interpretability](interpretability.html) | Residual-stream view, toy model of superposition **trained live** (pentagons!), a sparse autoencoder trained on its activations, logit lens, activation patching (IOI), circuits, probing & steering |
| [Evaluation & safety](evaluation.html) | Benchmark landscape, paired error bars & power, n-gram contamination detector, LLM-judge position bias, Elo vs Bradley–Terry arena simulator, hallucination & calibration (reliability diagram + temperature scaling), refusal trade-off, attack surface, frontier risk evals |
| [Glossary](glossary.html) · [References](references.html) · [Notebooks](notebooks.html) | 100+ defined terms (also shown as hover tooltips site-wide), 120+ primary sources with arXiv links, and four runnable notebooks (NumPy / PyTorch, Colab links) |

## Tech

Plain HTML + CSS + vanilla JavaScript (Canvas & SVG). No build step and no framework. KaTeX, Inter and JetBrains Mono
are self-hosted under `assets/vendor/`, so the site makes no third-party requests (except the optional real-tokenizer
demo, which lazy-loads `js-tiktoken` from esm.sh when you press its button).

Site-wide features: grouped navigation, search (press `/`), light/dark theme, glossary tooltips on first mention,
quizzes with progress tracking (stored in `localStorage` only), reduced-motion support, print styles.

```
*.html                        one file per page (+ 404.html)
assets/css/style.css          shared design system (dark + light themes)
assets/js/common.js           maths, matrix renderer, stepper, charts, nav/TOC, search, quizzes, tooltips, theme
assets/js/capacity.js         capacity-planning calculators (serve / train / kv / gen)
assets/js/tinygpt-engine.js   the in-browser GPT: forward, backward, AdamW (also runs in Node)
assets/js/tinygpt-worker.js   trainer loop; runs as a Web Worker, or on the main thread under file://
assets/js/glossary-data.js    glossary terms (glossary page, tooltips, search)
assets/js/search-index.js     generated by tools/build_search_index.py
assets/js/<page>.js           page-specific widgets
assets/vendor/                self-hosted KaTeX and fonts
notebooks/                    runnable companion notebooks
tools/                        search-index builder, smoke test, og-image source
.github/workflows/smoke.yml   CI: JS syntax check, search index freshness, headless-Chrome smoke test
```

## Run locally

```bash
uv run --no-project python -m http.server 8000      # then open http://localhost:8000
```

Opening the HTML files directly also works. Tiny GPT then trains on the main thread instead of a Web Worker.

After adding or renaming sections, rebuild the search index, then run the smoke test (needs Chrome):

```bash
uv run --no-project python tools/build_search_index.py
uv run --no-project python tools/smoke.py            # or: tools/smoke.py tinygpt
```

## Deploy (GitHub Pages)

GitHub serves `https://transformersarch.github.io/` only from a repository named **`TransformersArch.github.io`**
in the `TransformersArch` organization. Pages is set to deploy from the `main` branch, `/ (root)`.
`.nojekyll` tells Pages to serve the files as they are.

## Accuracy note

Most toy widgets use small, hand-designed or randomly seeded numbers to illustrate mechanisms faithfully; charts marked
"illustrative" or "schematic" show qualitative shapes, not measured data. The exceptions are real computations: Tiny GPT,
the superposition model and SAE, CLIP/GPTQ/KD demos, the retriever and the Monte-Carlo checks all genuinely train or compute. Hardware figures and capacity estimates are first-principles approximations. Benchmark numbers are quoted from the
cited papers. Check the originals before relying on them.
