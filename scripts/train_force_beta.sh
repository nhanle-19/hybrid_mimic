#!/usr/bin/env bash
# Fresh FORCE v1 Beta policy, using the broad147 recipe and W&B.
set -euo pipefail
FORCE_BETA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FORCE_BETA_FLAGS=()
if [[ "${1:-}" == --dry-run ]]; then
  FORCE_BETA_FLAGS+=(--dry-run)
  shift
fi
exec bash "$FORCE_BETA_ROOT/scripts/train_force_broad147.sh" "${FORCE_BETA_FLAGS[@]}" \
  --task Tracking-WBC-FORCE-T1-v1 \
  --run_name force_beta_broad147_capchange015 \
  "$@"
