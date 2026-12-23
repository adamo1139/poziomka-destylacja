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
exec "$INTERPRETER" "$@"
