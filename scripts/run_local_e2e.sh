#!/usr/bin/env bash
# ==============================================================================
# RETNET-EUS — Local End-to-End Validation (consumer GPU, e.g. GTX 1650 4 GB)
#
# Runs all 4 stages end-to-end (pack [OINAK] -> pretrain GLA+Muon+WSD ->
# SFT -> O(1) guided bertso generation) to validate the full
# pipeline locally before scaling to HPC.
#
# Modes:
#   bash scripts/run_local_e2e.sh --quick       # ~1-2 min (integration smoke)
#   bash scripts/run_local_e2e.sh --afternoon   # ~3h 45m  (~5.0M prototype, ~287 MB)
#                                                  (SFT only; RFT/GRPO are opt-in ablations)
# ==============================================================================
set -euo pipefail

MODE="${1:---quick}"
PY=".venv/bin/python"
OUT_ROOT="data/local_e2e_${MODE#--}"

if [[ "$MODE" == "--quick" ]]; then
  D=128; L=2; H=4; FFN=320; SEQ=256; CHUNK=128
  PRE_STEPS=8; PRE_WARMUP=2; PRE_DECAY=2; PRE_BS=4; PRE_ACC=1; PRE_LR=3e-4
  PRE_LOG=2; PRE_EVAL=4; PRE_CKPT=8
  PRE_EXTRA=(--gradient-checkpointing --dtype bf16)
  SFT_STEPS=8; SFT_WARMUP=2; SFT_BS=4; SFT_DTYPE=bf16
  # Integration smoke only: SFT reuses the tiny pretrain length, so packed units are
  # truncated here (finetune_bertsos.py logs the exact loss as a WARNING).
  SFT_SEQ="$SEQ"; SFT_EXTRA=()
  GEN_CANDS=3
elif [[ "$MODE" == "--afternoon" ]]; then
  # 5.00M prototype tuned for GTX 1650 (measured: 291 ms/step, 28.1k B/s, 1.24 GB VRAM)
  # Pretrain: 35,000 steps * 8,192 B = 286.7 MB (~2h 50m) + SFT (~55m at 2500 steps)
  D=256; L=6; H=8; FFN=640; SEQ=512; CHUNK=256
  PRE_STEPS=35000; PRE_WARMUP=500; PRE_DECAY=3500; PRE_BS=8; PRE_ACC=2; PRE_LR=1e-3
  PRE_LOG=200; PRE_EVAL=3500; PRE_CKPT=5000
  PRE_EXTRA=(--dtype fp32 --compile)
  SFT_STEPS=2500; SFT_WARMUP=100; SFT_BS=8; SFT_DTYPE=fp32
  # SFT needs 1536 B to cover the packed units (512 drops 44.7% of the verse lines).
  # Measured on GTX 1650 4 GB: B=8 x 1536 fp32 runs out of memory without gradient
  # checkpointing; with it, 2500 steps plus the dev evaluations take 3,322 s (dev_bpb 3.10 -> 1.39).
  # The base is pretrained on 512 B windows, so SFT runs beyond the pretrain length.
  SFT_SEQ=1536; SFT_EXTRA=(--gradient-checkpointing)
  GEN_CANDS=12
else
  echo "Usage: bash scripts/run_local_e2e.sh [--quick | --afternoon]" >&2
  exit 1
fi

echo "=== RETNET-EUS Local E2E ($MODE) -> $OUT_ROOT ==="
mkdir -p "$OUT_ROOT/base" "$OUT_ROOT/bertso"

echo "[1/4] Packing bertsos.bin with [OINAK]..."
$PY scripts/pack_bertsos.py

echo "[2/4] Base RetNet byte-level pretraining (GLA + Muon + WSD + QK-Norm)..."
$PY scripts/train.py \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --max-seq-len "$SEQ" --seq-len "$SEQ" --chunk-size "$CHUNK" \
  --retention-mode gated --optimizer muon --scheduler wsd \
  --decay-steps "$PRE_DECAY" --peak-lr "$PRE_LR" --z-loss 1e-4 \
  --batch-size "$PRE_BS" --grad-accum "$PRE_ACC" "${PRE_EXTRA[@]}" \
  --max-steps "$PRE_STEPS" --warmup-steps "$PRE_WARMUP" \
  --log-every "$PRE_LOG" --eval-every "$PRE_EVAL" \
  --checkpoint-every "$PRE_CKPT" --eval-windows-per-estratum 8 \
  --checkpoint-dir "$OUT_ROOT/base"

echo "[3/4] Bertsolarismo fine-tuning: SFT (masked header + [OINAK])..."
# NOTE: RFT/STaR (--mode rft) is intentionally NOT part of the default E2E:
# on the 5M prototype it raised dev_bpb (1.4381 -> 1.5075) and dropped held-out
# hybrid validity (12.5% -> 3.1%); GRPO is also off by default (reward noise at
# 8 samples/step). Run them explicitly for ablations:
#   $PY scripts/finetune_bertsos.py --mode rft --sft-checkpoint "$OUT_ROOT/bertso/bertso_sft_best.pt" ...
$PY scripts/finetune_bertsos.py --mode sft \
  --base-checkpoint "$OUT_ROOT/base/final.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --optimizer muon --scheduler wsd --dtype "$SFT_DTYPE" \
  --seq-len "$SFT_SEQ" --chunk-size "$CHUNK" --batch-size "$SFT_BS" \
  ${SFT_EXTRA[@]+"${SFT_EXTRA[@]}"} \
  --max-steps "$SFT_STEPS" --warmup-steps "$SFT_WARMUP" --lr 3e-4 \
  --log-every "$(( SFT_STEPS / 10 > 0 ? SFT_STEPS / 10 : 1 ))" \
  --eval-every "$(( SFT_STEPS / 5 > 0 ? SFT_STEPS / 5 : 1 ))" \
  --out-dir "$OUT_ROOT/bertso"

echo "[4/4] O(1) generation comparison (base prose vs unguided vs guided bertso)..."
echo "--- Base (prose) ---"
$PY scripts/generate.py --checkpoint "$OUT_ROOT/base/final.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --prompt "Euskara " --max-bytes 160 --temperature 0.8

echo "--- Bertso unguided (candidates=1) ---"
$PY scripts/generate_bertso.py --checkpoint "$OUT_ROOT/bertso/bertso_sft_best.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --meter zortziko_handia \
  --gaia "Negua iritsi da herrira" --candidates 1

echo "--- Bertso O(1) line-guided (candidates=$GEN_CANDS) ---"
$PY scripts/generate_bertso.py --checkpoint "$OUT_ROOT/bertso/bertso_sft_best.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --meter zortziko_handia \
  --gaia "Negua iritsi da herrira" --candidates "$GEN_CANDS"

echo "=== E2E ($MODE) COMPLETED ==="
