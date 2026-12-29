#!/bin/bash
# Train absorption (Abs) prediction model with MGIL + SFM
# Usage: bash scripts/train_absorption.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${TARGET:-abs}" exec bash "${SCRIPT_DIR}/train.sh" "$@"
