#!/usr/bin/env python3
"""Phase 2 training CLI — reuses src.train (parameterized).

Usage (local smoke, tiny config):
    .venv/bin/python scripts/train.py --hidden-dim 64 --num-layers 1 \
        --num-heads 4 --ffn-dim 128 --max-seq-len 256 --seq-len 128 \
        --batch-size 2 --max-steps 5 --warmup-steps 2 --eval-every 0 \
        --checkpoint-every 0 --cpu --corpus-path <corpus.bin>

Usage (HPC, default 85M config):
    .venv/bin/python scripts/train.py --max-steps 100000 --batch-size 8 \
        --grad-accum 2 --gradient-checkpointing --checkpoint-dir data/checkpoints
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import main  # noqa: E402

if __name__ == "__main__":
    main()
