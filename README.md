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

## Tech

Plain HTML + CSS + vanilla JavaScript (Canvas & SVG). No build step and no framework. KaTeX (CDN) renders the maths,
and Google Fonts supplies Inter and JetBrains Mono.

```
index.html  architecture.html  attention.html  generative.html  training.html  vjepa.html  404.html
assets/css/style.css         shared design system
assets/js/common.js          maths, matrix renderer, stepper, charts, nav/TOC
assets/js/capacity.js        capacity-planning calculators (serve / train / kv / gen)
assets/js/<page>.js          page-specific widgets
```

## Run locally

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

(Opening the HTML files directly also works.)

## Deploy (GitHub Pages)

GitHub serves `https://transformersarch.github.io/` only from a repository named **`TransformersArch.github.io`**
in the `TransformersArch` organization. Pages is set to deploy from the `main` branch, `/ (root)`.
`.nojekyll` tells Pages to serve the files as they are.

## Accuracy note

Toy widgets use small, hand-designed or randomly seeded numbers to illustrate mechanisms faithfully. They are not trained
models. Hardware figures and capacity estimates are first-principles approximations. Benchmark numbers are quoted from the
cited papers. Check the originals before relying on them.
