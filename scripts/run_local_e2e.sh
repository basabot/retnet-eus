#!/usr/bin/env bash
# ==============================================================================
# RETNET-EUS — Local End-to-End validation (GTX 1650 4 GB) in one afternoon
#
# Runs all 4 phases on a compact prototype to verify the full pipeline
# (pretrain -> SFT [OINAK] -> GRPO RLVR -> O(1) guided generation)
# end to end before launching on HPC.
#
# Modes:
#   bash scripts/run_local_e2e.sh --quick       # ~1-2 min (integration smoke)
#   bash scripts/run_local_e2e.sh --afternoon   # ~2-3 h   (real ~5M prototype)
# ==============================================================================
set -euo pipefail

MODE="${1:---quick}"
PY=".venv/bin/python"
OUT_ROOT="data/local_e2e_${MODE#--}"

if [[ "$MODE" == "--quick" ]]; then
  D=128; L=2; H=4; FFN=320; SEQ=256; CHUNK=128
  PRE_STEPS=8; PRE_WARMUP=2; PRE_BS=4; PRE_ACC=1
  SFT_STEPS=8; SFT_WARMUP=2; SFT_BS=4
  GRPO_STEPS=3; GRPO_G=2; GRPO_BYTES=80
  GEN_CANDS=3
elif [[ "$MODE" == "--afternoon" ]]; then
  # ~5.3M param prototype: ~2-3 total hours on GTX 1650 4 GB
  D=256; L=6; H=8; FFN=640; SEQ=512; CHUNK=128
  PRE_STEPS=3000; PRE_WARMUP=150; PRE_BS=4; PRE_ACC=4
  SFT_STEPS=300; SFT_WARMUP=20; SFT_BS=4
  GRPO_STEPS=30; GRPO_G=4; GRPO_BYTES=220
  GEN_CANDS=8
else
  echo "Usage: bash scripts/run_local_e2e.sh [--quick | --afternoon]" >&2
  exit 1
fi

echo "=== RETNET-EUS Local E2E ($MODE) -> $OUT_ROOT ==="
mkdir -p "$OUT_ROOT/base" "$OUT_ROOT/bertso"

echo "[1/4] Packing bertsos.bin with [OINAK]..."
$PY scripts/pack_bertsos.py

echo "[2/4] Byte-level RetNet pretraining (GLA + Muon + WSD + QK-Norm)..."
$PY scripts/train.py \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --max-seq-len "$SEQ" --seq-len "$SEQ" --chunk-size "$CHUNK" \
  --retention-mode gated --optimizer muon --scheduler wsd --z-loss 1e-4 \
  --batch-size "$PRE_BS" --grad-accum "$PRE_ACC" --gradient-checkpointing \
  --max-steps "$PRE_STEPS" --warmup-steps "$PRE_WARMUP" \
  --log-every "$(( PRE_STEPS / 4 > 0 ? PRE_STEPS / 4 : 1 ))" \
  --eval-every "$(( PRE_STEPS / 2 > 0 ? PRE_STEPS / 2 : 1 ))" \
  --checkpoint-every "$PRE_STEPS" --eval-windows-per-estratum 2 \
  --checkpoint-dir "$OUT_ROOT/base"

echo "[3/4] Bertsolaritza fine-tuning: SFT (masked header + [OINAK]) -> GRPO (RLVR)..."
$PY scripts/finetune_bertsos.py --mode sft \
  --base-checkpoint "$OUT_ROOT/base/final.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --optimizer muon --scheduler wsd \
  --seq-len "$SEQ" --chunk-size "$CHUNK" --batch-size "$SFT_BS" \
  --gradient-checkpointing --max-steps "$SFT_STEPS" --warmup-steps "$SFT_WARMUP" \
  --log-every "$(( SFT_STEPS / 4 > 0 ? SFT_STEPS / 4 : 1 ))" \
  --eval-every "$SFT_STEPS" --out-dir "$OUT_ROOT/bertso"

$PY scripts/finetune_bertsos.py --mode grpo \
  --sft-checkpoint "$OUT_ROOT/bertso/bertso_sft.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --seq-len "$SEQ" --chunk-size "$CHUNK" \
  --gradient-checkpointing --max-steps "$GRPO_STEPS" --warmup-steps 1 \
  --lr 3e-5 --group-size "$GRPO_G" --max-gen-bytes "$GRPO_BYTES" \
  --log-every 1 --out-dir "$OUT_ROOT/bertso"

echo "[4/4] O(1) generation comparison (base vs unguided bertso vs guided bertso)..."
echo "--- Base (prose) ---"
$PY scripts/generate.py --checkpoint "$OUT_ROOT/base/final.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --prompt "Euskara " --max-bytes 96 --temperature 0.8

echo "--- Unguided bertso (candidates=1) ---"
$PY scripts/generate_bertso.py --checkpoint "$OUT_ROOT/bertso/bertso_grpo.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --meter zortziko_handia \
  --gaia "Negua iritsi da herrira" --candidates 1

echo "--- Per-line O(1) guided bertso (candidates=$GEN_CANDS) ---"
$PY scripts/generate_bertso.py --checkpoint "$OUT_ROOT/bertso/bertso_grpo.pt" \
  --hidden-dim "$D" --num-layers "$L" --num-heads "$H" --ffn-dim "$FFN" \
  --retention-mode gated --meter zortziko_handia \
  --gaia "Negua iritsi da herrira" --candidates "$GEN_CANDS"

echo "=== E2E ($MODE) COMPLETED ==="
