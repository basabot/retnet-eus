# RETNET-EUS — Token-Free Byte-Level RetNet / GLA Small Language Model (SLM) for Basque

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-221%20passed-brightgreen.svg)](#verification--tests)

> **Language / Hizkuntza:** **English** · [Euskara (`README.eu.md`)](README.eu.md)

Experimental **byte-level (token-free) Small Language Model (SLM, ~85M parameters)** for **Basque (*euskara*)** built from scratch in PyTorch on **Multi-Scale Retention (RetNet)** and **Gated Linear Attention (GLA)** — with no BPE tokenizer and no `nn.Embedding` lookup table in the identity model — accompanied by a fair non-embedding-matched **BPE Transformer baseline** and a downstream **Bertsolarismo** (improvised Basque verse) SFT + GRPO (RLVR) + O(1) guided decoding suite.

---

## Scientific Motivation & Measured Findings

1. **Why Basque + Byte-Level?**
   Basque is an agglutinative language with rich inflectional suffixes. Measuring tokenizer fertility on our deduplicated Basque training split shows that Basque is **not** inherently hard to compress — rather, **off-the-shelf multilingual tokenizers fragment it severely**:

   | Tokenizer | Vocab | Bytes / token (Basque) | Loss vs. in-domain |
   |---|---:|---:|---:|
   | **In-domain BPE (ours, train-only)** | 32k | **4.92–5.00** | — |
   | In-domain BPE English reference (wikitext-103) | 32k | 4.79 | — |
   | `bloom-560m` (multilingual, trained on Basque OSCAR) | 250k | 4.39 | −11% |
   | `xlm-roberta-base` (multilingual) | 250k | 3.95 | −20% |
   | `gpt2` (English lower-bound reference) | 50k | 2.46 | −50% |

   Operating directly on raw UTF-8 bytes eliminates tokenizer fragmentation by construction and exposes the sub-character phonetic/orthographic structure required for **syllable counting and rhyme** (Bertsolarismo).

2. **Audited Open-License Base Corpus (3.876 GB net, 0.05% LID contamination, 0.000% dev/train leakage):**
   - Built via [`scripts/build_latxa.py`](scripts/build_latxa.py) by streaming [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2) with a strict commercial-safe open-license allowlist (`CC-BY-SA`, `CC-BY`, `CC0`, `Public Domain`, plus Basque Parliament `parleus` proceedings — rejecting `NC`, `ND`, missing licenses, legal gazettes, and bertso/poetry domains so the base model remains poetry-blind).
   - Audited directly with `src/audit.py`: **0.05%** LID contamination (`1/2,000` paragraphs with `top_label != eu`, mean `p(eu) = 0.912`); MinHash LSH (`J >= 0.8`) identified **947** cross-source `euscrawl-v2 ↔ zelaihandi` near-duplicates in `dev` (`5.70%`), which were removed to yield **15,680** clean dev documents (**38.52 MB**) with **0.000%** dev↔train near-duplicate leakage (`corpus_train.bin` **3.835 GB** / `corpus_dev.bin` **38.52 MB** across `crawl`, `prensa`, `wiki`, `parlamento`).
   - Streamed directly via `numpy.memmap` (`uint8`) — never loaded into RAM. *(Legacy Phase 1 multi-source scraping + MinHash dedup pipeline remains available for private research corpora).*

3. **Architecture & Training Recipe (~85M scale):**

   | Parameter | RetNet `fixed` | RetNet `gated` (GLA) | Baseline BPE Transformer |
   |---|---:|---:|---:|
   | `hidden_dim` ($D$) | 768 | 768 | 768 |
   | `num_layers` ($L$) | 12 | 12 | 12 |
   | `num_heads` ($h$) | 12 | 12 | 12 |
   | `ffn_dim` (SwiGLU) | 1792 | 1792 | 2048 |
   | **Non-embedding params** | **84,964,608** | **85,075,344** | **84,953,856** |
   | **Total params** | **85,173,504** | **85,284,240** | **109,529,856** (32k tied) |

   - **Input (`BitLevelProjection`):** decomposes each `uint8` byte into 8 `fp32` bits -> `Linear(8, 2D, bias=False)` + SwiGLU (an optional `input_layer="embedding"` arm exists solely for paired A/B ablation).
   - **Retention (`src/model.py`):** byte-calibrated multi-scale decay $\gamma_h = 1 - 2^{-7-h}$ (fast head half-life ≈ 88 bytes), per-head `GroupNorm` (`RMSNorm` in fp32, no bias), Swish output gate, `QK-Norm`, and optional **Gated Retention / GLA** (`--retention-mode gated`) with input-dependent decay initialized at $\gamma_h$. All four forms (**parallel**, **chunkwise**, **recurrent**, and **O(1) incremental `step_recurrent`**) are verified equivalent (`max_err < 1e-4`).
   - **Precision & Optimization (`src/train.py`, `src/optim.py`):** fp32 master weights + `autocast(bf16)`, fp32 recurrent state `s`, RoPE, RMSNorm/GroupNorm, and `cross_entropy`; `z-loss` (`1e-4`); **Muon hybrid** (pure-PyTorch Newton-Schulz on hidden 2D matrices + AdamW on I/O and 1D norms) or `AdamW`; **WSD** (*Warmup-Stable-Decay*) or `Cosine`; `gradient_checkpointing`, `--compile`, and optional Triton `flash-linear-attention` (`--use-fla`) hook.
   - **Fair Evaluation:** `StratifiedDevEvaluator` (`src/evalstrat.py`) and `StratifiedBPEDevEvaluator` (`src/bpe_baseline.py`) compare both models in exact **`bits/byte`** on identical stratified `corpus_dev.bin` windows.

4. **Bertsolarismo (Phase 3 — Calibrated Verifier & 5.3M Prototype Validation):**
   - The base prose model stays strictly blind to poetry.
   - Phase 3 packs structured Basque verse (`scripts/build_bertsos_bdb.py` + `scripts/build_bertsos_armiarma.py` → `scripts/pack_bertsos.py`: **48,351 stanzas / 27.35 MB**, **91.8%** of BDB records with `[GAIA]`, speaker turns normalized to `[TXANDA]`, and automatic **Chain-of-Rhyme `[OINAK]`** planning) using masked-header **SFT**, **RFT / STaR**, and optional **GRPO**.
   - **Ground-truth verifier calibration (`src/bertso_eval.py`):** parametric Basque meter suite (`kopla`, `zortziko`, `hamarreko`, `hamabiko`, `hamalauko`, `hamaseiko` × `handia` / `txikia` / `berdina`), optional-synalepha `syllable_range`, 2-tier phonetic rhyme, and strict *potto* ban. Verified against human-labeled BDB `[NEURRIA]` ground truth: **94.1–95.6%** per-line syllable recall and **96.5–100.0%** `infer_meter` recall across standard meters (`zortziko_handia` 97.8%, `zortziko_txikia` 97.9%, `hamarreko_txikia` 98.3%, `hamarreko_handia` 98.2%), with **0.0%** combined false-positive rate on Basque prose.
   - Because RetNet's full recurrent state is only **~3.1 MB** at 85M (constant in length), `scripts/generate_bertso.py` clones the state at every newline `\n` with early abandon and `\n` boosting, scores $K$ candidate lines, and commits only the best valid line. *(Preliminary 5.3M prototype validated: SFT `dev_bpb` 3.02 → 1.48 monotonic with 91.7% guided RFT pass rate; 85M HPC training pending).*

---

## Architecture Overview

```mermaid
flowchart LR
    A["HiTZ/latxa-corpus-v2\n(Open CC-BY-SA / PD)"] --> B["build_latxa.py\nPoetry-Blind + Audit\n0.05% LID · 0.000% leak"]
    B --> C["corpus_train.bin (3.84 GB)\ncorpus_dev.bin (38.5 MB)"]
    C --> D["ByteDataset (memmap)\nuint8 [B, L]"]
    D --> E["BitLevelProjection\n8 bits -> SwiGLU"]
    E --> F["12x RetNet / GLA Blocks\nRoPE + QK-Norm + GroupNorm + Swish"]
    F --> G["256 Byte Logits\n(Stratified Dev bits/byte)"]
    C --> H["Fair BPE Baseline (32k)\n84.95M non-emb · exact bpb"]
    F --> I["Phase 3: Bertsolarismo\nSFT [OINAK] + RFT / GRPO"]
    I --> J["O(1) State-Cloning Decoder\n(~3.1 MB state · bertso_eval.py)"]
```

---

## Quickstart

### 1. Installation

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 2. Verification & Tests (221 offline tests, no corpus or network needed)

```bash
.venv/bin/pytest tests/ -q
```

### 3. Local End-to-End Pipeline (consumer GPU, e.g., 4 GB VRAM)

Requires a local `data/corpus/split/` and `data/bertsos_raw.jsonl`:

```bash
# Fast 1-2 min integration smoke (pretrain -> SFT -> GRPO -> O(1) guided decode)
bash scripts/run_local_e2e.sh --quick

# Real ~5.3M prototype run in one afternoon (~2-3 h on GTX 1650 4 GB)
bash scripts/run_local_e2e.sh --afternoon
```

### 4. HPC Training Protocol (~85M scale)

Run in strict order (each stage validates the next):

```bash
# 1. Overfit smoke gate (both input-layer arms)
.venv/bin/python scripts/overfit_smoke.py --steps 50 --batch-size 4 --seq-len 2048
.venv/bin/python scripts/overfit_smoke.py --steps 50 --batch-size 4 --seq-len 2048 --input-layer embedding

# 2. Chunk-size MFU benchmark (pick fastest chunk; optionally add --compile or --use-fla)
.venv/bin/python scripts/mfu_probe.py --chunks 64,256,512,1024 --batch-size 8 --seq-len 16384 --peak-tflops 155

# 3. Paired A/B ablation (BitLevelProjection vs nn.Embedding, 2 seeds x 2000 steps)
.venv/bin/python scripts/ab_input_layer.py --steps 2000 --eval-every 250 --seeds 0,1 --seq-len 4096

# 4. Main RetNet / GLA training run (2-3 epochs over corpus_train.bin)
.venv/bin/python scripts/train.py --retention-mode fixed --optimizer muon --scheduler wsd \
    --batch-size 8 --grad-accum 2 --chunk-size 256 --gradient-checkpointing

# 5. Fair BPE Transformer baseline in parallel (same stratified corpus_dev.bin in bits/byte)
.venv/bin/python scripts/train_bpe_tokenizer.py --mb 200 --vocab 32000
.venv/bin/python scripts/train_bpe_baseline.py --max-steps 50000 --batch-size 8 \
    --grad-accum 2 --gradient-checkpointing
```

---

## Repository Layout

```text
├── README.md                    # Project overview (English)
├── README.eu.md                 # Project overview (Basque / Euskara)
├── LICENSE                      # GNU AGPL-3.0
├── config.yaml                  # Corpus sources, calibrated thresholds & curriculum order
├── requirements.txt             # AGPL-3.0-compatible Python dependencies
├── .github/workflows/ci.yml     # Automated offline pytest CI (Python 3.12)
├── src/
│   ├── model.py                 # RetNet / GLA byte-level graph (4 equivalent modes + O(1) generate)
│   ├── optim.py                 # Pure-PyTorch hybrid Muon + AdamW optimizer
│   ├── train.py                 # Mixed-precision training loop, WSD/Cosine, z-loss, stratified dev eval
│   ├── dataloader.py            # memmap ByteDataset, curriculum sampler & O(1) resume offset
│   ├── evalstrat.py             # Deterministic stratified dev bits/byte evaluator
│   ├── bpe_baseline.py          # Non-embedding-matched BPE Transformer + exact bpb evaluator
│   ├── bertso_eval.py           # Deterministic Basque syllable, phonetic rhyme & potto engine
│   ├── bertso_decode.py         # O(1) state-cloning line-guided bertso decoder & RLVR reward
│   └── ...                      # Phase 1 extraction, validation, MinHash dedup & corpus packing
├── scripts/
│   ├── build_latxa.py           # Streaming open-license Latxa v2 corpus builder (HF-publishable)
│   ├── train.py                 # Base RetNet / GLA training CLI
│   ├── train_bpe_tokenizer.py   # Train-only 32k ByteLevel BPE tokenizer
│   ├── train_bpe_baseline.py    # Baseline BPE Transformer training CLI
│   ├── overfit_smoke.py         # Fast overfit gate
│   ├── mfu_probe.py             # Chunk-size throughput & MFU benchmark
│   ├── ab_input_layer.py        # Paired bits vs. embedding A/B launcher
│   ├── generate.py              # O(1) byte-by-byte prose generation CLI
│   ├── finetune_bertsos.py      # Phase 3 SFT (masked header + [OINAK]) & GRPO (RLVR)
│   ├── generate_bertso.py       # Phase 3 O(1) line-guided bertso generation CLI
│   ├── run_local_e2e.sh         # One-command local E2E validation (--quick / --afternoon)
│   └── ...                      # Phase 1 corpus & Phase 3 Armiarma / BDB builders
└── tests/                       # 221 offline pytest unit & regression tests
```

---

## Data, Copyright & License

- **Code License:** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))**. All dependencies are verified AGPL-3.0 compatible (MIT / Apache-2.0 / BSD).
- **Open-Weights Base Corpus (`scripts/build_latxa.py`):** To train a base model whose weights can be freely distributed (including on Hugging Face, with attribution to Wikipedia, EusCrawl v2, ZelaiHandi, and HiTZ/Latxa v2 under **CC-BY-SA-4.0**), use `scripts/build_latxa.py`, which streams [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2) while enforcing a strict open-license allowlist (CC-BY, CC-BY-SA, CC0, Public Domain, plus Basque Parliament public proceedings — rejecting `NC`, `ND`, missing licenses, and poetry/bertso domains).
- **Phase 1 & Phase 3 Copyright Disclaimer:** No scraped datasets, binary corpora (`data/`), or trained checkpoints are included in this repository. Legacy Phase 1 press/book sources carry third-party copyright and are restricted to private, non-commercial research. Likewise, Phase 3 transcriptions from **BDB (`bdb.bertsozale.eus`)** are subject to Bertsozale Elkartea's *lege-oharra*: they are restricted to **personal, private, non-profit educational/research use with attribution** and may not be redistributed or used to publish derived weights without prior written permission from Xenpelar Dokumentazio Zentroa (`xenpelar@bertsozale.eus`). For freely redistributable Phase 3 models, train exclusively on public-domain classic authors (Armiarma).
