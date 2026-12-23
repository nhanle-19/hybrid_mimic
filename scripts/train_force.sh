#!/usr/bin/env bash
# Canonical FORCE restart; activate hybridmimic first. Arguments pass through.
set -euo pipefail
FORCE_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$FORCE_REPO_ROOT/scripts/train_force_broad147.sh" "$@"
