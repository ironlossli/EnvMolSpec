#!/bin/bash
# Train emission (EM) prediction model with MGIL + SFM
# Usage: bash scripts/train_emission.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${TARGET:-em}" exec bash "${SCRIPT_DIR}/train.sh" "$@"
