#!/usr/bin/env bash
# ==============================================================================
# RETNET-EUS — Idempotent, Resumable ~85M HPC Training & Evaluation Launcher
#
# Designed for 1× NVIDIA H100 80 GB (works on A100/A6000 via env overrides).
# Single GPU per process; on multi-GPU nodes launch independent jobs via
# CUDA_VISIBLE_DEVICES (e.g. GPU 0: RETENTION_MODE=gated, GPU 1: delta, GPU 2: bpe).
#
# Usage:
#   bash scripts/run_hpc_85m.sh --stage check     # pre-flight GPU/data/pkg check
#   bash scripts/run_hpc_85m.sh --stage smoke     # overfit smoke gate (bits + emb)
#   bash scripts/run_hpc_85m.sh --stage mfu       # chunk-size MFU benchmark
#   bash scripts/run_hpc_85m.sh --stage ab        # paired bits vs embedding ablation
#   bash scripts/run_hpc_85m.sh --stage pretrain  # 85M base run (~2.5 epochs latxa_open)
#   bash scripts/run_hpc_85m.sh --stage bpe       # matched 32k BPE Transformer baseline
#   bash scripts/run_hpc_85m.sh --stage sft       # Phase 3 Bertsolaritza SFT (85M)
#   bash scripts/run_hpc_85m.sh --stage eval      # 100-prompt suite + optional HF upper bound
#   bash scripts/run_hpc_85m.sh --stage all       # check -> smoke -> mfu -> pretrain -> sft -> eval
#
# Key environment overrides (defaults tuned for 1× H100 80 GB SXM):
#   CORPUS_DIR=data/corpus/latxa_open   RETENTION_MODE=gated|delta|fixed
#   MAX_STEPS=37000                     BPE_STEPS=30000    SFT_STEPS=4000
#   SFT_SEQ_LEN=1536 (bytes per packed bertso unit; 512 truncates 44.7% of verse lines)
#   BATCH_SIZE=16  GRAD_ACCUM=1         CHUNK_SIZE=256     COMPILE=1  USE_FLA=0
#   QK_NORM_PRE_ROPE=1                  MUON_GATES_ADAMW=1
#   PEAK_TFLOPS=989 (756 for H100 PCIe) AUTO_RESUME=1      HF_MODEL=HiTZ/Latxa-Qwen3.5-2B
# ==============================================================================
set -euo pipefail

STAGE="check"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="${2:?missing value for --stage}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1 (use --stage check|smoke|mfu|ab|pretrain|bpe|sft|eval|all)" >&2
      exit 1
      ;;
  esac
done

PY="${PY:-.venv/bin/python}"
CORPUS_DIR="${CORPUS_DIR:-data/corpus/latxa_open}"
RETENTION_MODE="${RETENTION_MODE:-gated}"
OPTIMIZER="${OPTIMIZER:-muon}"
SCHEDULER="${SCHEDULER:-wsd}"

# Step budget calibrated for ~2.5 epochs of latxa_open (3.835 GB) on 1× H100 80 GB:
#   Byte-level: B=16 * grad_accum=1 * L=16384 = 262,144 B/step -> 14,630 steps/epoch -> 37,000 ≈ 2.53 epochs
#   BPE (4.95 B/tok): B=16 * grad_accum=1 * L=4096 = ~324 KB/step -> 11,800 steps/epoch -> 30,000 ≈ 2.54 epochs
MAX_STEPS="${MAX_STEPS:-37000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
BPE_STEPS="${BPE_STEPS:-30000}"
SFT_STEPS="${SFT_STEPS:-4000}"
# Packed bertso units: header p50 = 388 B, unit p50/p99/max = 590/1073/3045 B.
# 1536 keeps 99.8% of verse lines and the closing <|endoftext|>; finetune_bertsos.py
# logs a WARNING with the exact loss whenever a unit is truncated.
SFT_SEQ_LEN="${SFT_SEQ_LEN:-1536}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PEAK_TFLOPS="${PEAK_TFLOPS:-989}"
USE_FLA="${USE_FLA:-0}"
COMPILE="${COMPILE:-1}"
# Pre-H100 5M A/B (2 seeds x 2k steps): MUON_GATES_ADAMW=1 improves dev bpb by
# -0.014..-0.024 across L=512..4096; QK_NORM_PRE_ROPE=1 preserves exact RoPE
# shift invariance with 0.0000 bpb degradation from 2048 -> 4096.
QK_NORM_PRE_ROPE="${QK_NORM_PRE_ROPE:-1}"
MUON_GATES_ADAMW="${MUON_GATES_ADAMW:-1}"
AUTO_RESUME="${AUTO_RESUME:-1}"
RUN_HF_EVAL="${RUN_HF_EVAL:-1}"
HF_MODEL="${HF_MODEL:-HiTZ/Latxa-Qwen3.5-2B}"

OUT_ROOT="${OUT_ROOT:-data/hpc_85m_${RETENTION_MODE}}"
BASE_CKPT_DIR="${BASE_CKPT_DIR:-$OUT_ROOT/base}"
BERTSO_CKPT_DIR="${BERTSO_CKPT_DIR:-$OUT_ROOT/bertso}"
BPE_CKPT_DIR="${BPE_CKPT_DIR:-data/hpc_85m_bpe}"
TOKENIZER_PATH="${TOKENIZER_PATH:-data/models/bpe_eu_32k_latxa.json}"
PROMPTS_FILE="${PROMPTS_FILE:-data/eval/bertso_prompts_100.json}"

EXTRA_FLAGS=()
if [[ "$USE_FLA" == "1" ]]; then EXTRA_FLAGS+=(--use-fla); fi
if [[ "$COMPILE" == "1" ]]; then EXTRA_FLAGS+=(--compile); fi

ARCH_FLAGS=()
if [[ "$QK_NORM_PRE_ROPE" == "1" ]]; then ARCH_FLAGS+=(--qk-norm-pre-rope); fi

OPT_FLAGS=()
if [[ "$MUON_GATES_ADAMW" == "1" ]]; then OPT_FLAGS+=(--muon-gates-adamw); fi

latest_step_ckpt() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then return 0; fi
  ls -1 "$dir"/step_*.pt 2>/dev/null | sort -V | tail -n 1 || true
}

require_corpus() {
  for f in corpus_train.bin corpus_dev.bin manifest_dev.jsonl split_stats.json; do
    if [[ ! -f "$CORPUS_DIR/$f" ]]; then
      echo "ERROR: Missing $CORPUS_DIR/$f" >&2
      echo "Transfer data/corpus/latxa_open/ from local or run scripts/build_latxa.py first." >&2
      exit 1
    fi
  done
}

stage_check() {
  echo "=== [CHECK] Environment, GPU & data pre-flight ==="
  "$PY" - << 'EOF'
import importlib.util, torch
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU 0: {props.name} | VRAM: {props.total_memory / (1024**3):.1f} GB | bf16: {torch.cuda.is_bf16_supported()}")
for pkg in ("tokenizers", "transformers", "accelerate", "fla"):
    found = importlib.util.find_spec(pkg) is not None
    print(f"Optional/core pkg {pkg:14s}: {'OK' if found else 'missing'}")
EOF
  require_corpus
  echo "Corpus OK: $CORPUS_DIR ($(du -sh "$CORPUS_DIR" | cut -f1))"
  if [[ -f "data/bertsos.bin" && -f "data/bertsos_manifest.jsonl" ]]; then
    echo "Packed bertsos OK: data/bertsos.bin"
  elif [[ -f "data/bertsos_raw.jsonl" ]]; then
    echo "Raw bertsos OK: data/bertsos_raw.jsonl (will be packed in --stage sft)"
  else
    echo "WARN: Neither data/bertsos.bin nor data/bertsos_raw.jsonl found (needed for --stage sft)."
  fi
  if [[ -f "$PROMPTS_FILE" ]]; then
    echo "Frozen prompts OK: $PROMPTS_FILE"
  else
    echo "INFO: $PROMPTS_FILE not found yet (will be exported deterministically in --stage eval)."
  fi
}

stage_smoke() {
  require_corpus
  # Same graph as stage_pretrain: chunk size, gradient checkpointing and the
  # COMPILE / USE_FLA / ARCH / OPT flags, so a failure in those paths is
  # caught here and not hours into the long run.
  echo "=== [1/7 SMOKE] Overfit smoke gate ($RETENTION_MODE, bits & embedding, chunk $CHUNK_SIZE, flags: ${EXTRA_FLAGS[*]:-none} ${ARCH_FLAGS[*]:-} ${OPT_FLAGS[*]:-}) ==="
  "$PY" scripts/overfit_smoke.py \
    --corpus-path "$CORPUS_DIR/corpus_train.bin" \
    --retention-mode "$RETENTION_MODE" --optimizer "$OPTIMIZER" \
    --chunk-size "$CHUNK_SIZE" --gradient-checkpointing \
    --steps 50 --batch-size 4 --seq-len 2048 --input-layer bits \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"}
  "$PY" scripts/overfit_smoke.py \
    --corpus-path "$CORPUS_DIR/corpus_train.bin" \
    --retention-mode "$RETENTION_MODE" --optimizer "$OPTIMIZER" \
    --chunk-size "$CHUNK_SIZE" --gradient-checkpointing \
    --steps 50 --batch-size 4 --seq-len 2048 --input-layer embedding \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"}
}

stage_mfu() {
  echo "=== [2/7 MFU] Chunk-size throughput probe ($RETENTION_MODE) ==="
  "$PY" scripts/mfu_probe.py \
    --chunks 64,256,512,1024 --batch-size "$BATCH_SIZE" --seq-len 16384 \
    --peak-tflops "$PEAK_TFLOPS" --retention-mode "$RETENTION_MODE" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"}
}

stage_ab() {
  require_corpus
  echo "=== [3/7 AB] Paired BitLevelProjection vs nn.Embedding ablation ($RETENTION_MODE) ==="
  local ab_flags=()
  if [[ "$USE_FLA" == "1" ]]; then ab_flags+=(--use-fla); fi
  "$PY" scripts/ab_input_layer.py \
    --corpus-dir "$CORPUS_DIR" --retention-mode "$RETENTION_MODE" \
    --optimizer "$OPTIMIZER" --scheduler "$SCHEDULER" \
    --steps 2000 --eval-every 250 --seeds 0,1 --seq-len 4096 \
    --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --chunk-size "$CHUNK_SIZE" \
    --out-dir "$OUT_ROOT/ab" \
    ${ab_flags[@]+"${ab_flags[@]}"} ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"}
}

stage_pretrain() {
  require_corpus
  if [[ -f "$BASE_CKPT_DIR/final.pt" ]]; then
    echo "=== [4/7 PRETRAIN] Already complete: $BASE_CKPT_DIR/final.pt (skipping) ==="
    return 0
  fi
  local resume_flags=()
  if [[ "$AUTO_RESUME" == "1" ]]; then
    local last_ckpt
    last_ckpt="$(latest_step_ckpt "$BASE_CKPT_DIR")"
    if [[ -n "$last_ckpt" ]]; then
      echo "Auto-resuming pretrain from $last_ckpt"
      resume_flags=(--resume-from "$last_ckpt")
    fi
  fi
  echo "=== [4/7 PRETRAIN] 85M byte-level ($RETENTION_MODE + $OPTIMIZER + $SCHEDULER, $MAX_STEPS steps) ==="
  "$PY" scripts/train.py \
    --retention-mode "$RETENTION_MODE" --optimizer "$OPTIMIZER" --scheduler "$SCHEDULER" \
    --corpus-path "$CORPUS_DIR/corpus_train.bin" \
    --manifest-path "$CORPUS_DIR/manifest_train.jsonl" \
    --dev-corpus-path "$CORPUS_DIR/corpus_dev.bin" \
    --dev-manifest-path "$CORPUS_DIR/manifest_dev.jsonl" \
    --split-stats-path "$CORPUS_DIR/split_stats.json" \
    --max-steps "$MAX_STEPS" --warmup-steps "$WARMUP_STEPS" \
    --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" \
    --chunk-size "$CHUNK_SIZE" --num-workers "$NUM_WORKERS" \
    --gradient-checkpointing \
    --eval-every 1000 --checkpoint-every 2000 \
    --checkpoint-dir "$BASE_CKPT_DIR" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"} ${resume_flags[@]+"${resume_flags[@]}"}
}

stage_bpe() {
  require_corpus
  if [[ ! -f "$TOKENIZER_PATH" ]]; then
    echo "=== [5/7 BPE] Training train-only 32k BPE tokenizer on $CORPUS_DIR ==="
    "$PY" scripts/train_bpe_tokenizer.py \
      --train-bin "$CORPUS_DIR/corpus_train.bin" \
      --out "$TOKENIZER_PATH" --mb 200 --vocab 32000
  fi
  if [[ -f "$BPE_CKPT_DIR/final.pt" ]]; then
    echo "=== [5/7 BPE] Already complete: $BPE_CKPT_DIR/final.pt (skipping) ==="
    return 0
  fi
  local resume_flags=()
  if [[ "$AUTO_RESUME" == "1" ]]; then
    local last_ckpt
    last_ckpt="$(latest_step_ckpt "$BPE_CKPT_DIR")"
    if [[ -n "$last_ckpt" ]]; then
      echo "Auto-resuming BPE baseline from $last_ckpt"
      resume_flags=(--resume-from "$last_ckpt")
    fi
  fi
  echo "=== [5/7 BPE] Training matched 85M BPE baseline ($OPTIMIZER + $SCHEDULER, $BPE_STEPS steps) ==="
  "$PY" scripts/train_bpe_baseline.py \
    --optimizer "$OPTIMIZER" --scheduler "$SCHEDULER" \
    --corpus-path "$CORPUS_DIR/corpus_train.bin" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --dev-corpus-path "$CORPUS_DIR/corpus_dev.bin" \
    --dev-manifest-path "$CORPUS_DIR/manifest_dev.jsonl" \
    --split-stats-path "$CORPUS_DIR/split_stats.json" \
    --max-steps "$BPE_STEPS" --warmup-steps "$WARMUP_STEPS" \
    --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" \
    --gradient-checkpointing --eval-every 1000 --checkpoint-every 2000 \
    --checkpoint-dir "$BPE_CKPT_DIR" ${resume_flags[@]+"${resume_flags[@]}"}
}

stage_sft() {
  if [[ ! -f "data/bertsos.bin" || ! -f "data/bertsos_manifest.jsonl" ]]; then
    "$PY" scripts/pack_bertsos.py
  fi
  if [[ ! -f "$BASE_CKPT_DIR/final.pt" ]]; then
    echo "ERROR: Base checkpoint not found: $BASE_CKPT_DIR/final.pt (run --stage pretrain first)" >&2
    exit 1
  fi
  echo "=== [6/7 SFT] Phase 3 Bertsolaritza 85M SFT ($RETENTION_MODE, --oinak-dropout 0.2) ==="
  "$PY" scripts/finetune_bertsos.py --mode sft \
    --base-checkpoint "$BASE_CKPT_DIR/final.pt" \
    --retention-mode "$RETENTION_MODE" --optimizer "$OPTIMIZER" --scheduler "$SCHEDULER" \
    --seq-len "$SFT_SEQ_LEN" --chunk-size "$CHUNK_SIZE" --batch-size 16 \
    --max-steps "$SFT_STEPS" --warmup-steps 150 --lr 2e-4 \
    --oinak-dropout 0.2 --log-every 100 --eval-every 500 \
    --out-dir "$BERTSO_CKPT_DIR" \
    ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"} ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"}
}

stage_eval() {
  mkdir -p "$OUT_ROOT/eval"
  if [[ ! -f "$PROMPTS_FILE" ]]; then
    "$PY" scripts/eval_bertso_suite.py --export-prompts "$PROMPTS_FILE"
  fi
  if [[ -f "$BERTSO_CKPT_DIR/bertso_sft_best.pt" ]]; then
    echo "=== [7/7 EVAL] Pure vs [OINAK] vs Hybrid O(1) suite (100 prompts, K=16) ==="
    "$PY" scripts/eval_bertso_suite.py \
      --checkpoint "$BERTSO_CKPT_DIR/bertso_sft_best.pt" \
      --retention-mode "$RETENTION_MODE" \
      --prompts-file "$PROMPTS_FILE" --modes pure,oinak,hybrid --candidates 16 \
      --json-out "$OUT_ROOT/eval/suite_85m_sft_100p_k16.json" \
      ${ARCH_FLAGS[@]+"${ARCH_FLAGS[@]}"}
  else
    echo "WARN: $BERTSO_CKPT_DIR/bertso_sft_best.pt not found; skipping RETNET-EUS bertso suite."
  fi

  if [[ "$RUN_HF_EVAL" == "1" ]]; then
    if "$PY" -c "import transformers" 2>/dev/null; then
      echo "=== [7/7 EVAL] External HF upper bound & Layer-B semantic scorer ($HF_MODEL) ==="
      local suite_flags=()
      if [[ -f "$OUT_ROOT/eval/suite_85m_sft_100p_k16.json" ]]; then
        suite_flags=(--score-suite-json "$OUT_ROOT/eval/suite_85m_sft_100p_k16.json")
      fi
      "$PY" scripts/eval_hf_bpb.py \
        --model "$HF_MODEL" \
        --dev-bin "$CORPUS_DIR/corpus_dev.bin" \
        --dev-manifest "$CORPUS_DIR/manifest_dev.jsonl" \
        --split-stats "$CORPUS_DIR/split_stats.json" \
        --prompts-file "$PROMPTS_FILE" \
        ${suite_flags[@]+"${suite_flags[@]}"} \
        --json-out "$OUT_ROOT/eval/hf_upper_bound.json"
    else
      echo "INFO: 'transformers' not installed; skipping eval_hf_bpb.py (pip install transformers accelerate)."
    fi
  fi
}

case "$STAGE" in
  check)    stage_check ;;
  smoke)    stage_smoke ;;
  mfu)      stage_mfu ;;
  ab)       stage_ab ;;
  pretrain) stage_pretrain ;;
  bpe)      stage_bpe ;;
  sft)      stage_sft ;;
  eval)     stage_eval ;;
  all)
    stage_check
    stage_smoke
    stage_mfu
    stage_pretrain
    stage_sft
    stage_eval
    ;;
  *)
    echo "Unknown stage: $STAGE (expected check|smoke|mfu|ab|pretrain|bpe|sft|eval|all)" >&2
    exit 1
    ;;
esac
