#!/bin/bash
# Etap 2 OPRD-Bridge na riggu (8x 3090 Ti): GPU0 SGLang, GPU1 nauczyciel, GPU2-7 trening (FSDP, 6 rang).
# Wszystkie sciezki mozna nadpisac zmiennymi srodowiskowymi - domyslne sa z maszyny, na ktorej budowalismy most.
set -euo pipefail
# Wymagana konfiguracja rigga 8x3090 Ti: bez SHM, P2P przez topologie SYS.
export NCCL_SHM_DISABLE=1
export NCCL_P2P_LEVEL=SYS
# SGLang disables cuMem internally. The trainer must use the same allocation
# mode for the cross-process weight-update communicator (legacy CUDA IPC).
export NCCL_CUMEM_ENABLE=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPRD=${OPRD:-/media/adamo/21c5549f-7ee2-497f-9c44-8fec44fce4ba/projects/OPRD}
STUDENT=${STUDENT:-$OPRD/poziomka_instruct_eksperyment_bieg15_5214.}
TEACHER=${TEACHER:-$OPRD/instruktor-lotnictwa-7B-2-hf}
BRIDGE=${BRIDGE:-$OPRD/bridge-instruktor7b-bieg15/bridge.pt}
TRAIN_PROMPTS=${TRAIN_PROMPTS:-$OPRD/prompts-v8-jakosc50-train-16k.jsonl}
EVAL_PROMPTS=${EVAL_PROMPTS:-$OPRD/prompts-v8-jakosc50-2k.jsonl}   # split=val (200), jak przy budowie mostu
OUT=${OUT:-$OPRD/stage2-instruktor7b-bieg15-run1}
SGLANG_PY=${SGLANG_PY:-$OPRD/sglang-venv/bin/python}
PY=${PY:-python3}                         # srodowisko z torch>=2.10 (F.grouped_mm na SM86) i transformers
SG_PORT=${SG_PORT:-30000}
OBJECTIVE=${OBJECTIVE:-bridge}
TEACHER_PORT=${TEACHER_PORT:-30100}
SG_CONCURRENCY=${SG_CONCURRENCY:-128}
SG_MEM_FRACTION=${SG_MEM_FRACTION:-0.75}
SG_CONTEXT_LENGTH=${SG_CONTEXT_LENGTH:-4096}
if [[ -n "${CUDA_HOME_SGLANG:-}" ]]; then
  export CUDA_HOME="$CUDA_HOME_SGLANG"
  export PATH="$CUDA_HOME/bin:$PATH"
elif [[ -n "${CUDA_HOME:-}" && ! -d "$CUDA_HOME" ]]; then
  unset CUDA_HOME
fi
if [[ -e "$OUT/args.json" || -e "$OUT/metrics.jsonl" ]]; then
  echo "OUT zawiera poprzedni trening. Wybierz nowy katalog: $OUT" >&2
  exit 1
fi
# Different NCCL versions can stall during bootstrap before the first transfer.
# Reuse the trainer's actual library without installing into either environment.
export OPRD_NCCL_LIBRARY
OPRD_NCCL_LIBRARY=$("$PY" "$HERE/nccl_runtime.py" --library)
echo "Sprawdzanie wspolnej biblioteki NCCL (trener / SGLang):"
"$PY" "$HERE/nccl_runtime.py" --expect-library "$OPRD_NCCL_LIBRARY"
bash "$HERE/with_cuda_libs.sh" "$SGLANG_PY" "$HERE/nccl_runtime.py" \
  --expect-library "$OPRD_NCCL_LIBRARY"
"$PY" "$HERE/preflight.py" --student "$STUDENT" --teacher "$TEACHER" \
  --bridge "$BRIDGE" --objective "$OBJECTIVE" --sglang-python "$SGLANG_PY"
"$PY" - "$SG_PORT" "$TEACHER_PORT" <<'PY'
import socket, sys
for port in sys.argv[1:]:
    with socket.socket() as s:
        s.bind(('127.0.0.1', int(port)))
PY
mkdir -p "$OUT"

cleanup() { kill ${SG_PID:-} ${T_PID:-} 2>/dev/null || true; }
trap cleanup EXIT

CUDA_VISIBLE_DEVICES=0 SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  bash "$HERE/with_cuda_libs.sh" "$SGLANG_PY" -m sglang.launch_server --model-path "$STUDENT" --trust-remote-code \
  --host 127.0.0.1 --port "$SG_PORT" --context-length "$SG_CONTEXT_LENGTH" \
  --mem-fraction-static "$SG_MEM_FRACTION" --dtype bfloat16 \
  --max-running-requests "$SG_CONCURRENCY" --cuda-graph-max-bs "$SG_CONCURRENCY" \
  --chunked-prefill-size 2048 \
  > "$OUT/sglang.log" 2>&1 &
SG_PID=$!
CUDA_VISIBLE_DEVICES=1 "$PY" "$HERE/teacher_server.py" --teacher "$TEACHER" --bridge "$BRIDGE" --objective "$OBJECTIVE" \
  --port "$TEACHER_PORT" --batch-tokens "${TEACHER_BATCH_TOKENS:-16384}" > "$OUT/teacher.log" 2>&1 &
T_PID=$!

deadline=$((SECONDS + 1800))
until curl -sf -m 2 "http://127.0.0.1:$SG_PORT/v1/models" >/dev/null; do
  kill -0 "$SG_PID" || { tail -n 60 "$OUT/sglang.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "Timeout startu SGLanga"; exit 1; }
  sleep 3
done
until curl -sf -m 2 "http://127.0.0.1:$TEACHER_PORT/" >/dev/null; do
  kill -0 "$T_PID" || { tail -n 60 "$OUT/teacher.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "Timeout startu nauczyciela"; exit 1; }
  sleep 3
done
echo "SGLang i nauczyciel gotowi, start treningu $(date)"

# Variable sequence lengths otherwise leave poorly reusable allocator segments.
# Scope this to training only; SGLang retains its own allocator/graph settings.
TRAIN_ALLOC_CONF=${TRAIN_ALLOC_CONF:-backend:native,expandable_segments:True}
echo "Allocator treningu: $TRAIN_ALLOC_CONF"
PYTORCH_ALLOC_CONF="$TRAIN_ALLOC_CONF" PYTORCH_CUDA_ALLOC_CONF="$TRAIN_ALLOC_CONF" \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 "$PY" -m torch.distributed.run --standalone --nproc-per-node 6 "$HERE/train.py" \
  --student "$STUDENT" --bridge "$BRIDGE" --objective "$OBJECTIVE" --prompts "$TRAIN_PROMPTS" --eval-prompts "$EVAL_PROMPTS" \
  --out "$OUT" --sglang "http://127.0.0.1:$SG_PORT" \
  --teacher "http://127.0.0.1:$TEACHER_PORT" "$@" 2>&1 | tee -a "$OUT/train.log"
