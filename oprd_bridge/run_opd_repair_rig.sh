#!/bin/bash
# Token-only OPD repair; original Bridge run and checkpoint remain untouched.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPRD=${OPRD:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
export OBJECTIVE=sampled-opd
export STUDENT=${REPAIR_STUDENT:-$OPRD/runs/train250-20261224-010955/step_00250}
export OUT=${OUT:-$OPRD/runs/opd-repair-$(date +%Y%m%d-%H%M%S)}
if [[ ! -f "$STUDENT/checkpoint_complete" ]]; then
  echo "Brak kompletnego checkpointu do naprawy: $STUDENT" >&2
  exit 1
fi
exec bash "$HERE/run_stage2_rig.sh" --opd-reward "${OPD_REWARD:-power}" --power-alpha "${POWER_ALPHA:-1}" "$@"
