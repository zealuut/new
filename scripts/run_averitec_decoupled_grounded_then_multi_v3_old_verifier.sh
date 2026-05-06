#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/run_averitec_decoupled_grounded_verifier.sh
bash scripts/run_averitec_multi_v3_old_verifier.sh
