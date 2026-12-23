#!/bin/bash
# Sciezki tylko dla tego procesu; nie zmienia bibliotek treningu ani instalacji SGLanga.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTERPRETER=${1:?Podaj sciezke do interpretera SGLanga}
shift
CUDA_LIB_DIRS=$("$INTERPRETER" "$HERE/cuda_lib_paths.py")
if [[ -n "$CUDA_LIB_DIRS" ]]; then
  export LD_LIBRARY_PATH="$CUDA_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Use exactly the trainer's NCCL for the cross-environment communicator.
# Preload wins over torch wheel RPATH; all other CUDA libraries stay local.
if [[ -n "${OPRD_NCCL_LIBRARY:-}" ]]; then
  [[ -f "$OPRD_NCCL_LIBRARY" ]] || { echo "Missing NCCL: $OPRD_NCCL_LIBRARY" >&2; exit 1; }
  export LD_PRELOAD="$OPRD_NCCL_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$INTERPRETER" "$@"
