#!/bin/bash
# Evaluate a trained model run directory or checkpoint
# Usage:
#   bash scripts/evaluate.sh --run_dir checkpoints/train/<run_dir> [--device auto|cuda|cpu]
#   bash scripts/evaluate.sh --checkpoint checkpoints/train/<run_dir>/best.pt [--device auto]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python}"

RUN_DIR=""
CKPT=""
DEVICE="auto"

while [[ $# -gt 0 ]]; do
    case $1 in
        --run_dir) RUN_DIR="$2"; shift 2 ;;
        --checkpoint) CKPT="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --target|--split|--data)
            echo "Note: $1 is loaded automatically from <run_dir>/configs/."
            shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$RUN_DIR" && -n "$CKPT" ]]; then
    RUN_DIR="$(dirname "$CKPT")"
fi

if [[ -z "$RUN_DIR" ]]; then
    echo "Usage: bash scripts/evaluate.sh --run_dir <run_dir> [--checkpoint <path>] [--device auto|cuda|cpu]"
    exit 1
fi

echo "=== Evaluating model ==="
echo "  Run dir:    ${RUN_DIR}"
[[ -n "$CKPT" ]] && echo "  Checkpoint: ${CKPT}"
echo "  Device:     ${DEVICE}"

CMD=("$PYTHON" src/spectra/engine/eval.py --run_dir "$RUN_DIR" --device "$DEVICE")
if [[ -n "$CKPT" ]]; then
    CMD+=(--checkpoint "$CKPT")
fi

"${CMD[@]}"
