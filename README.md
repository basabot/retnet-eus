# RETNET-EUS — Token-Free Byte-Level RetNet / GLA / Gated DeltaNet SLM for Basque

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-277%20passed-brightgreen.svg)](#verification--tests)

> **Language / Hizkuntza:** **English** · [Euskara (`README.eu.md`)](README.eu.md)

Experimental **byte-level (token-free) Small Language Model (SLM, ~85M parameters)** for **Basque (*euskara*)** built from scratch in PyTorch on **Multi-Scale Retention (RetNet)**, **Gated Linear Attention (GLA)**, and **Gated DeltaNet** — with no BPE tokenizer and no `nn.Embedding` lookup table in the identity model — accompanied by a fair non-embedding-matched **BPE Transformer baseline**, an external **Hugging Face upper-bound evaluator** (`HiTZ/Latxa-Qwen3.5-2B`), and a downstream **Bertsolaritza** (improvised Basque verse) SFT + RFT/GRPO + O(1) state-cloning guided decoding suite.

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

   Operating directly on raw UTF-8 bytes eliminates tokenizer fragmentation by construction and exposes the sub-character phonetic/orthographic structure required for **syllable counting and rhyme** (Bertsolaritza).

2. **Audited Open-License Base Corpus (3.876 GB net, 0.05% LID contamination, 0.000% dev/train leakage):**
   - Built via [`scripts/build_latxa.py`](scripts/build_latxa.py) by streaming [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2) with a strict commercial-safe open-license allowlist (`CC-BY-SA`, `CC-BY`, `CC0`, `Public Domain`, plus Basque Parliament `parleus` proceedings — rejecting `NC`, `ND`, missing licenses, legal gazettes, and bertso/poetry domains so the base model remains poetry-blind).
   - Audited directly with `src/audit.py`: **0.05%** LID contamination (`1/2,000` paragraphs with `top_label != eu`, mean `p(eu) = 0.912`); MinHash LSH (`J >= 0.8`) identified **947** cross-source `euscrawl-v2 ↔ zelaihandi` near-duplicates in `dev` (`5.70%`), which were removed to yield **15,680** clean dev documents (**38.52 MB**) with **0.000%** dev↔train near-duplicate leakage (`corpus_train.bin` **3.835 GB** / `corpus_dev.bin` **38.52 MB** across `crawl`, `prensa`, `wiki`, `parlamento`).
   - Streamed directly via `numpy.memmap` (`uint8`) — never loaded into RAM. *(Legacy Phase 1 multi-source scraping + MinHash dedup pipeline remains available for private research corpora).*

3. **Architecture, Data Regime & Training Recipe (~85M scale):**

   | Parameter | RetNet `fixed` | RetNet `gated` (GLA) | Gated DeltaNet (`delta`) | Baseline BPE Transformer |
   |---|---:|---:|---:|---:|
   | `hidden_dim` ($D$) | 768 | 768 | 768 | 768 |
   | `num_layers` ($L$) | 12 | 12 | 12 | 12 |
   | `num_heads` ($h$) | 12 | 12 | 12 | 12 |
   | `ffn_dim` (SwiGLU) | 1792 | 1792 | 1792 | 2048 |
   | **Non-embedding params** | **84,964,608** | **85,075,344** | **85,186,080** | **84,953,856** |
   | **Total params** | **85,173,504** | **85,284,240** | **85,394,976** | **109,529,856** (32k tied) |

   - **Data Regime:** Unlike English SLMs trained on 600B–4T tokens, open Basque text is ~4–6B tokens total (~0.8B BPE tokens in our strict open-commercial corpus → 2–3 epochs ≈ 20–28 tokens/param at 85M). The methodological reference regime is **BabyLM / H-Net++** (small-data, morphologically rich language): high local fluency and formal structure rather than broad encyclopedic recall — well-suited to structured verse.
   - **Input (`BitLevelProjection`):** decomposes each `uint8` byte into 8 `fp32` bits -> `Linear(8, 2D, bias=False)` + SwiGLU (an optional `input_layer="embedding"` arm exists solely for paired A/B ablation).
   - **Linear Recurrence (`src/model.py`):** byte-calibrated multi-scale decay $\gamma_h = 1 - 2^{-7-h}$ (fast head half-life ≈ 88 bytes), per-head `GroupNorm` (`RMSNorm` in fp32, no bias), Swish output gate, `QK-Norm`, and three selectable recurrence modes:
     - `--retention-mode fixed`: classic RetNet multi-scale $\gamma_h$;
     - `--retention-mode gated`: **GLA** data-dependent decay initialized at $\gamma_h$;
     - `--retention-mode delta`: **Gated DeltaNet** (unit L2-normalized Q/K + data-dependent decay $\alpha_t$ + delta-rule write gate $\beta_t$, exact WY chunkwise solve + optional `fla.ops.gated_delta_rule`).
     All execution forms (**parallel/WY chunkwise**, **recurrent**, and **O(1) incremental `step_recurrent`**) are verified mathematically equivalent (`max_err < 1e-4` in fp32).
   - **Precision & Optimization (`src/train.py`, `src/optim.py`):** fp32 master weights + `autocast(bf16)`, fp32 recurrent state `s`, RoPE, RMSNorm/GroupNorm, and `cross_entropy`; `z-loss` (`1e-4`); **Muon hybrid** (pure-PyTorch Newton-Schulz on hidden 2D matrices + AdamW on I/O, 1D norms, and optionally `--muon-gates-adamw` for `decay_proj`/`beta_proj`) or `AdamW`; **WSD** (*Warmup-Stable-Decay*) or `Cosine`; `gradient_checkpointing`, `--compile`, and optional Triton `flash-linear-attention` (`--use-fla`) hook.
   - **Pre-H100 5M GLA A/B (2 seeds × 2,000 steps on `latxa_open` at `L=512`, evaluated on common `seed=0` stratified dev windows):**

     | Arm | Dev bpb @ 512 B (mean) | Dev bpb @ 2048 B (mean) | Dev bpb @ 4096 B (mean) | Δ vs. `base` (512 / 2048 / 4096) |
     |---|---:|---:|---:|---:|
     | `base` (post-RoPE QK-Norm, gates on Muon) | 1.6784 | 1.6244 | 1.6334 | — |
     | `--qk-norm-pre-rope` | 1.6797 | 1.6243 | 1.6260 | +0.0013 / −0.0001 / −0.0074 |
     | `--muon-gates-adamw` | **1.6647** | **1.6092** | **1.6098** | **−0.0138 / −0.0152 / −0.0236** |
     | **`--qk-norm-pre-rope --muon-gates-adamw`** | **1.6681** | **1.6128** | **1.6128** | **−0.0103 / −0.0117 / −0.0207** |

     Moving the zero-init gate projections (`decay_proj`/`beta_proj`) to AdamW yields disjoint improvements across both seeds, all 4 strata, and all lengths; combining it with pre-RoPE QK-Norm preserves exact RoPE relative shift-invariance with `0.0000` bpb degradation from `2048 → 4096` bytes. `scripts/run_hpc_85m.sh` defaults to `QK_NORM_PRE_ROPE=1` and `MUON_GATES_ADAMW=1` for 85M runs (Python CLIs keep `False` by default for backwards compatibility with older 5.3M checkpoints).
   - **Fair & External Evaluation:** `StratifiedDevEvaluator` (`src/evalstrat.py`), `StratifiedBPEDevEvaluator` (`src/bpe_baseline.py`), and `scripts/eval_hf_bpb.py` compare our byte-level models, our matched 32k BPE baseline, and external pretrained upper bounds (e.g., `HiTZ/Latxa-Qwen3.5-2B`) in exact UTF-8 **`bits/byte`** on identical stratified `corpus_dev.bin` windows.

4. **Bertsolaritza (Phase 3 — Calibrated Verifier, Pure-vs-Hybrid Suite & 5.3M Validation):**
   - The base prose model stays strictly blind to poetry.
   - Phase 3 packs structured Basque verse (`scripts/build_bertsos_bdb.py` + `scripts/build_bertsos_armiarma.py` → `scripts/pack_bertsos.py`: **49,512 stanzas / 28.46 MB**, **91.8%** of BDB records with `[GAIA]`, speaker turns normalized to `[TXANDA]`, explicit stanza length `[LERROAK: N]` that is guaranteed consistent with `[NEURRIA]` (short fragments split by mid-verse turn markers are reassembled, mis-tagged single-word verse lines restored, stray lines repaired, unfixable stanzas labelled `unknown`), and automatic **Chain-of-Rhyme `[OINAK]`** planning) using masked-header **SFT** (with optional `--oinak-dropout`), **RFT / STaR**, and optional **GRPO**.
   - **Ground-truth verifier calibration & Layer-A/B quality metrics (`src/bertso_eval.py`, `scripts/eval_hf_bpb.py`):** parametric Basque meter suite (`kopla`, `zortziko`, `hamarreko`, `hamabiko`, `hamalauko`, `hamaseiko` × `handia` / `txikia` / `berdina`), optional-synalepha `syllable_range`, **5+5 cesura (*etena*)**, 2-tier phonetic rhyme, **lexical vs. suffixal rhyme (*errima merkea*)**, strict literal + **morphological *potto*** ban, intra-stanza *betelana* repetition, and per-stanza `[KALITATEA: 1|2|3]` grading in `pack_bertsos.py` (calibrated on 49,512 stanzas: 20.8% tier-1 with 9,721 `[GAIA]` units, 46.4% tier-2, 32.8% tier-3). Verified against human-labeled BDB `[NEURRIA]` ground truth: **94.1–95.6%** per-line syllable recall and **96.5–100.0%** `infer_meter` recall across standard meters (`zortziko_handia` 97.8%, `zortziko_txikia` 97.9%, `hamarreko_txikia` 98.3%, `hamarreko_handia` 98.2%), with **0.0%** combined false-positive rate on Basque prose. `scripts/eval_hf_bpb.py --score-suite-json` adds an external Layer-B semantic scorer (`fluency_bpb` + topic-relevance `PMI_gaia` under an external Basque CausalLM such as `HiTZ/Latxa-Qwen3.5-2B`).
   - **O(1) State-Cloning Guided Decoding & Byte-Level Rhyme Trie:** Because the full recurrent state is only **~2.4 MB** at 85M (12 layers × 12 heads × 64×64 fp32 = 2,359,296 bytes, constant in length), `scripts/generate_bertso.py` clones state at every newline `\n`, selects the strongest rhyming/potto-free `[OINAK]` prefix in one `B=K` batch, generates all $K$ candidate lines of a verse as one `B=K` batch through `step_recurrent`, and constrains closing words of rhyming lines through an exact-syllable, potto-free byte-level rhyme trie (`RhymeLexicon`, built train-only from `bertsos_manifest.jsonl`, zero dev leakage) while ranking fluency under unmasked LM log-probabilities. `scripts/eval_bertso_suite.py` benchmarks **Pure LM** vs. **LM + `[OINAK]`** vs. **Hybrid O(1)** on a frozen 100-prompt held-out BDB dev set (`data/eval/bertso_prompts_100.json`; relaxed + strict formal validity rates, prosody accuracy, `distinct-n` / rhyme / Jaccard diversity), directly comparable against external models via `scripts/eval_hf_bpb.py`.
   - **5.3M prototype (post-fix SFT at `seq_len=1536`, `dev_bpb` 3.10 → 1.39; single unified 100 held-out prompt report, `K=8, T=0.85`):**

     | Decoding Mode | Valid (relaxed) | Strict valid | Syllable acc. | Valid rhyme (rich) | Potto | `distinct-3` | `uniq_rhyme` | Latency |
     |---|---:|---:|---:|---:|---:|---:|---:|---:|
     | Pure LM | 0.0 % | 0.0 % | 13.2 % | 3.0 % (1.0 %) | 0.0 % | 0.998 | 0.873 | 9.9 s |
     | LM + `[OINAK]` only | 1.0 % | 0.0 % | 32.1 % | 27.0 % (19.0 %) | 22.0 % | 0.994 | 0.849 | 10.2 s |
     | **Hybrid O(1) + Guided `[OINAK]` + Rhyme Trie** | **100.0 %** | **88.0 %** | **98.7 %** | **100.0 % (81.0 %)** | **0.0 %** | **0.976** | **0.853** | **8.7 s** |

     **How to read this table:**
     - *Training:* fine-tuned on the current 49,512-stanza pack at `--seq-len 1536` (which cuts dev bpb @ 1536 from `1.526` to `1.391` vs. the older `--seq-len 512` checkpoint and lifts unguided `LM + [OINAK]` rhyme from `5.0 %` to `27.0 %`, rich `3.0 % → 19.0 %`). This local prototype ran from the 512 B base without `--oinak-dropout 0.2` (hence lower `Pure LM` scores; `scripts/run_hpc_85m.sh` passes `--oinak-dropout 0.2`).
     - *Metric:* the hybrid decoder selects candidates with the same deterministic verifier that produces these scores, so 100 % / 88 % measures **constrained-search success under that verifier**, not independently judged prosody. The pure and `[OINAK]` rows draw one sample, while the hybrid picks among $K$ candidates per line (a best-of-$K$ reranked pure-LM baseline is still missing).
     - *Prompts:* the 100 prompts are held out by document `id`, but successive decoder versions were scored on this same set (`data/eval/suite_5m_*.json`), so it is not an untouched test set, and 16 of the 100 `[GAIA]` strings also occur verbatim in training stanzas.

     Formal prosody (meter, 2-vowel rich rhyme, zero potto) is enforced at the decoder level without sacrificing lexical/rhyme diversity (`unique_stanza = 1.0`, `mean_jaccard = 0.067`); semantic fluency and topic coherence are now the primary reason to scale from 5.3M to **85M on 1× H100** over `latxa_open`. RFT/STaR (`run_rft` strictly requires `is_valid_bertso`) and GRPO remain opt-in.

---

## Architecture Overview

```mermaid
flowchart LR
    A["HiTZ/latxa-corpus-v2\n(Open CC-BY-SA / PD)"] --> B["build_latxa.py\nPoetry-Blind + Audit\n0.05% LID · 0.000% leak"]
    B --> C["corpus_train.bin (3.84 GB)\ncorpus_dev.bin (38.5 MB)"]
    C --> D["ByteDataset (memmap)\nuint8 [B, L]"]
    D --> E["BitLevelProjection\n8 bits -> SwiGLU"]
    E --> F["12x RetNet / GLA / DeltaNet\nRoPE + QK-Norm + GroupNorm + Swish"]
    F --> G["256 Byte Logits\n(Stratified Dev bits/byte)"]
    C --> H["Fair BPE Baseline (32k)\n84.95M non-emb · exact bpb"]
    F --> I["Phase 3: Bertsolaritza\nSFT [OINAK] (RFT/GRPO opt-in)"]
    I --> J["O(1) State-Cloning Decoder\n(~2.4 MB state · bertso_eval.py)"]
```

---

## Quickstart

### 1. Installation

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 2. Verification & Tests (277 offline tests, no corpus or network needed)

```bash
.venv/bin/pytest tests/ -q
```

### 3. Local End-to-End Pipeline (consumer GPU, e.g., 4 GB VRAM)

Requires a local `data/corpus/split/` and `data/bertsos_raw.jsonl`:

```bash
# Fast 1-2 min integration smoke (pretrain -> SFT -> O(1) guided decode)
bash scripts/run_local_e2e.sh --quick

# Real ~5.3M prototype run in one afternoon (~3h 45m on GTX 1650 4 GB, SFT only)
bash scripts/run_local_e2e.sh --afternoon
```

### 4. HPC Training Protocol (~85M scale, 1× H100 80 GB)

Defaults are tuned for **1× NVIDIA H100 80 GB** (`B=16, grad_accum=1, --compile`, `peak-tflops 989` SXM / `756` PCIe; override via env vars for smaller GPUs). Single-GPU per process with resumable atomic checkpoints (on multi-GPU nodes launch independent jobs via `CUDA_VISIBLE_DEVICES`). Before launching, transfer the gitignored data artifacts (`data/corpus/latxa_open/`, `data/bertsos.bin`, `data/bertsos_manifest.jsonl`, `data/eval/bertso_prompts_100.json`) — or regenerate `latxa_open` on HPC with `scripts/build_latxa.py` — and optionally install `transformers accelerate` (for `eval_hf_bpb.py`) and `flash-linear-attention` (for `--use-fla`).

Use the idempotent stage launcher [`scripts/run_hpc_85m.sh`](scripts/run_hpc_85m.sh):

```bash
# Pre-flight GPU, packages & data check
bash scripts/run_hpc_85m.sh --stage check

# Full main GLA pipeline on 1× H100 (check -> smoke -> mfu -> pretrain 37k steps ~2.5 epochs -> SFT -> eval)
bash scripts/run_hpc_85m.sh --stage all

# Optional ablations / matched baseline (same GPU after main run, or parallel via CUDA_VISIBLE_DEVICES)
bash scripts/run_hpc_85m.sh --stage ab
bash scripts/run_hpc_85m.sh --stage bpe
# USE_FLA=1 is not exercised by the test suite (flash-linear-attention is optional); the smoke stage runs it first
RETENTION_MODE=delta USE_FLA=1 bash scripts/run_hpc_85m.sh --stage all
```

Or run each stage explicitly in strict order (every step targets `data/corpus/latxa_open/`, calibrated to ~9.7 GB seen ≈ 2.5× the corpus; windows are drawn i.i.d. with replacement, so "epochs" below is a nominal count: ≈ e^-2.5 ≈ 8 % of the bytes are never drawn). Resuming from a `step_*.pt` with a larger `MAX_STEPS` extends the WSD plateau: the schedule always comes from the current flags, and any difference from the checkpoint is logged as a WARNING.

```bash
# 1. Overfit smoke gate (both input-layer arms on latxa_open; same graph as step 4:
#    chunk size, gradient checkpointing, --compile, pre-RoPE QK-Norm, gates on AdamW, plus --use-fla if step 4 uses it)
.venv/bin/python scripts/overfit_smoke.py --corpus-path data/corpus/latxa_open/corpus_train.bin \
    --retention-mode gated --optimizer muon --qk-norm-pre-rope --muon-gates-adamw \
    --steps 50 --batch-size 4 --seq-len 2048 --chunk-size 256 --gradient-checkpointing --compile
.venv/bin/python scripts/overfit_smoke.py --corpus-path data/corpus/latxa_open/corpus_train.bin \
    --retention-mode gated --optimizer muon --qk-norm-pre-rope --muon-gates-adamw \
    --steps 50 --batch-size 4 --seq-len 2048 --chunk-size 256 --gradient-checkpointing --compile --input-layer embedding

# 2. Chunk-size MFU benchmark on H100 (pick fastest chunk; optionally add --use-fla)
.venv/bin/python scripts/mfu_probe.py --chunks 64,256,512,1024 --batch-size 16 --seq-len 16384 \
    --peak-tflops 989 --retention-mode gated --qk-norm-pre-rope --compile

# 3. Paired A/B ablation (BitLevelProjection vs nn.Embedding, 2 seeds x 2000 steps)
.venv/bin/python scripts/ab_input_layer.py --corpus-dir data/corpus/latxa_open \
    --retention-mode gated --optimizer muon --scheduler wsd --qk-norm-pre-rope --muon-gates-adamw \
    --steps 2000 --eval-every 250 --seeds 0,1 --seq-len 4096 --batch-size 16 --grad-accum 1

# 4. Main GLA training run (~2.5 epochs = 37,000 steps at 262 KB/step over 3.835 GB latxa_open)
.venv/bin/python scripts/train.py --retention-mode gated --optimizer muon --scheduler wsd \
    --qk-norm-pre-rope --muon-gates-adamw \
    --corpus-path data/corpus/latxa_open/corpus_train.bin \
    --manifest-path data/corpus/latxa_open/manifest_train.jsonl \
    --dev-corpus-path data/corpus/latxa_open/corpus_dev.bin \
    --dev-manifest-path data/corpus/latxa_open/manifest_dev.jsonl \
    --split-stats-path data/corpus/latxa_open/split_stats.json \
    --max-steps 37000 --warmup-steps 1000 --batch-size 16 --grad-accum 1 \
    --chunk-size 256 --num-workers 4 --gradient-checkpointing --compile \
    --checkpoint-dir data/hpc_85m_gated/base

# 5. Fair BPE Transformer baseline (byte-matched ~2.5 epochs = 30,000 steps; same Muon + WSD recipe as step 4)
.venv/bin/python scripts/train_bpe_tokenizer.py --train-bin data/corpus/latxa_open/corpus_train.bin \
    --out data/models/bpe_eu_32k_latxa.json --mb 200 --vocab 32000
.venv/bin/python scripts/train_bpe_baseline.py \
    --corpus-path data/corpus/latxa_open/corpus_train.bin \
    --tokenizer-path data/models/bpe_eu_32k_latxa.json \
    --dev-corpus-path data/corpus/latxa_open/corpus_dev.bin \
    --dev-manifest-path data/corpus/latxa_open/manifest_dev.jsonl \
    --split-stats-path data/corpus/latxa_open/split_stats.json \
    --optimizer muon --scheduler wsd \
    --max-steps 30000 --warmup-steps 1000 --batch-size 16 --grad-accum 1 \
    --gradient-checkpointing --checkpoint-dir data/hpc_85m_bpe

# 6. Phase 3 Bertsolaritza SFT at 85M (matching --retention-mode and --qk-norm-pre-rope; --oinak-dropout 0.2 keeps pure prompts in-distribution)
.venv/bin/python scripts/pack_bertsos.py
.venv/bin/python scripts/finetune_bertsos.py --mode sft \
    --base-checkpoint data/hpc_85m_gated/base/final.pt --retention-mode gated \
    --qk-norm-pre-rope --optimizer muon --muon-gates-adamw --scheduler wsd \
    --seq-len 1536 --chunk-size 256 --batch-size 16 --max-steps 4000 --warmup-steps 150 --lr 2e-4 \
    --oinak-dropout 0.2 --out-dir data/hpc_85m_gated/bertso

# 7. Phase 3 Pure-vs-Hybrid evaluation (matching --retention-mode and --qk-norm-pre-rope) & external HF upper bound (Latxa-Qwen3.5-2B)
.venv/bin/python scripts/eval_bertso_suite.py \
    --checkpoint data/hpc_85m_gated/bertso/bertso_sft_best.pt --retention-mode gated --qk-norm-pre-rope \
    --prompts-file data/eval/bertso_prompts_100.json --modes pure,oinak,hybrid --candidates 16 \
    --json-out data/hpc_85m_gated/eval/suite_85m_sft_100p_k16.json
.venv/bin/python scripts/eval_hf_bpb.py --model HiTZ/Latxa-Qwen3.5-2B \
    --prompts-file data/eval/bertso_prompts_100.json \
    --json-out data/hpc_85m_gated/eval/hf_upper_bound.json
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
│   ├── model.py                 # Byte-level RetNet / GLA / Gated DeltaNet (chunkwise WY + O(1) recurrent)
│   ├── optim.py                 # Pure-PyTorch hybrid Muon + AdamW optimizer
│   ├── train.py                 # Mixed-precision training loop, WSD/Cosine, z-loss, stratified dev eval
│   ├── dataloader.py            # memmap ByteDataset, curriculum sampler & O(1) resume offset
│   ├── evalstrat.py             # Deterministic stratified dev bits/byte evaluator
│   ├── bpe_baseline.py          # Non-embedding-matched BPE Transformer + exact bpb evaluator
│   ├── bertso_eval.py           # Deterministic Basque prosody verifier & diversity/suite metrics
│   ├── bertso_decode.py         # O(1) state-cloning line-guided bertso decoder & RLVR reward
│   └── ...                      # Phase 1 extraction, validation, MinHash dedup & corpus packing
├── scripts/
│   ├── build_latxa.py           # Streaming open-license Latxa v2 corpus builder (HF-publishable)
│   ├── train.py                 # Base RetNet / GLA / Gated DeltaNet training CLI
│   ├── train_bpe_tokenizer.py   # Train-only 32k ByteLevel BPE tokenizer
│   ├── train_bpe_baseline.py    # Baseline BPE Transformer training CLI
│   ├── overfit_smoke.py         # Fast overfit gate
│   ├── mfu_probe.py             # Chunk-size throughput & MFU benchmark
│   ├── ab_input_layer.py        # Paired bits vs. embedding A/B launcher
│   ├── generate.py              # O(1) byte-by-byte prose generation CLI
│   ├── finetune_bertsos.py      # Phase 3 SFT (masked header + [LERROAK] + [OINAK]), RFT & GRPO
│   ├── generate_bertso.py       # Phase 3 O(1) line-guided bertso generation CLI
│   ├── eval_bertso_suite.py     # Phase 3 Pure LM vs [OINAK] vs Hybrid O(1) + diversity benchmark
│   ├── eval_hf_bpb.py           # External HF CausalLM upper-bound evaluator (BPB + Bertso suite)
│   ├── run_local_e2e.sh         # One-command local E2E validation (--quick / --afternoon)
│   ├── run_hpc_85m.sh           # Idempotent resumable 85M HPC stage launcher (check/smoke/mfu/ab/pretrain/bpe/sft/eval)
│   └── ...                      # Phase 1 corpus & Phase 3 Armiarma / BDB builders
└── tests/                       # 277 offline pytest unit & regression tests
```

---

## Roadmap (Post-H100 85M — Toward Artistic Understanding)

Because the 85M base model is trained poetry-blind on `latxa_open`, Phase 3 artistic alignment can be iterated directly on top of the frozen 85M base checkpoint:

1. **Backwards planning (*"atzetik aurrera"*) SFT (`[AZKEN_PUNTUA]`):** A/B test explicit punchline planning before verse 1 (`[GAIA] -> [OINAK] -> [AZKEN_PUNTUA] -> [BERTSOA]`), aligning autoregressive generation with how bertsolaris compose (inventing the closing *arrazoia* first and building lines 1–6 to land on it).
2. **Artistic evaluation calibrated to *Txapelketa* judges:** Build a 50–100 pair validation benchmark from *Txapelketa Nagusia* *ganbara/kartzela* rounds (same `[GAIA]`, official high vs. low jury scores) to calibrate a pairwise Basque rubric (*Gaia*, *Euskara eta joskera*, *Errimaren dotorezia*, *Ideia eta azken puntua*) against human expert judgment.
3. **Intrinsic SLM comprehension & composite RLVR/DPO:** Add a `Best-of-K` (no-trie) baseline in `eval_bertso_suite.py` to separate what the 85M SLM truly internalizes from hard decoding constraints, and combine Layer-A prosody (5+5 cesura, non-suffixal rhyme, zero morphological *potto*) with Layer-B external fluency/`PMI_gaia` and calibrated pairwise preference signals.

---

## Related Work & References

RETNET-EUS builds on and learns from the following open research lines:

- **Linear Recurrence & Optimization:** RetNet (Sun et al., [arXiv:2307.08621](https://arxiv.org/abs/2307.08621)), Gated Linear Attention (Yang et al., ICML 2024), **Gated DeltaNet** (Yang, Kautz & Hatamizadeh, ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [`NVlabs/GatedDeltaNet`](https://github.com/NVlabs/GatedDeltaNet) · [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)), and scalable **Muon** optimization (Jordan et al., 2024–2025, [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)).
- **Tokenizer-Free / Byte-Level SLMs:** ByT5 ([arXiv:2105.13626](https://arxiv.org/abs/2105.13626)), Byte Latent Transformer / BLT (Meta, ACL 2025, [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)), and **H-Net++** ([arXiv:2508.05628](https://arxiv.org/abs/2508.05628), small-data tokenizer-free modeling in a morphologically rich language — our closest methodological peer).
- **Basque LLMs & Corpora:** **Latxa** & `HiTZ/latxa-corpus-v2` / `HiTZ/Latxa-Qwen3.5-2B` (HiTZ Center / IXA, UPV/EHU, [arXiv:2403.20266](https://arxiv.org/abs/2403.20266)); earlier Basque computational poetry work by Agirrezabal et al. (BertsoBot, Erato).
- **Hybrid Neural-Symbolic Poetry & Evaluation:** *LLMs Got Rhythm?* ([arXiv:2601.09631](https://arxiv.org/abs/2601.09631) — pure LM vs. hybrid phonological verifier metric), *What's the plan?* ([arXiv:2601.20164](https://arxiv.org/abs/2601.20164) — implicit rhyme planning emerges at ≥ 1B, motivating explicit `[OINAK]` planning at 85M), *Shaer* ([arXiv:2610.09756](https://arxiv.org/abs/2610.09756) — joint meter + stanza-length conditioning `[LERROAK: N]`), and *Language Models are Lazy Poets* ([arXiv:2610.24223](https://arxiv.org/abs/2610.24223) — lexical/rhyme diversity metrics to detect mode collapse).

---

## Data, Copyright & License

- **Code License:** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))**. All dependencies are verified AGPL-3.0 compatible (MIT / Apache-2.0 / BSD).
- **Open-Weights Base Corpus (`scripts/build_latxa.py`):** To train a base model whose weights can be freely distributed (including on Hugging Face, with attribution to Wikipedia, EusCrawl v2, ZelaiHandi, and HiTZ/Latxa v2 under **CC-BY-SA-4.0**), use `scripts/build_latxa.py`, which streams [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2) while enforcing a strict open-license allowlist (CC-BY, CC-BY-SA, CC0, Public Domain, plus Basque Parliament public proceedings — rejecting `NC`, `ND`, missing licenses, and poetry/bertso domains).
- **Phase 1 & Phase 3 Copyright Disclaimer:** No scraped datasets, binary corpora (`data/`), or trained checkpoints are included in this repository. Legacy Phase 1 press/book sources carry third-party copyright and are restricted to private, non-commercial research. Likewise, Phase 3 transcriptions from **BDB (`bdb.bertsozale.eus`)** are subject to Bertsozale Elkartea's *lege-oharra*: they are restricted to **personal, private, non-profit educational/research use with attribution** and may not be redistributed or used to publish derived weights without prior written permission from Xenpelar Dokumentazio Zentroa (`xenpelar@bertsozale.eus`). For freely redistributable Phase 3 models, train exclusively on public-domain classic authors (Armiarma).
