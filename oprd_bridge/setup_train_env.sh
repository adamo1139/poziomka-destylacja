#!/bin/bash
# Male osobne venv: stary remote code wymaga Transformers 4, Torch pochodzi z istniejacego venv.
set -euo pipefail
: "${OPRD:?Najpierw source env.sh}"
BASE_PY=${BASE_TRAIN_PY:-/media/nvme_2tb/maked/zakrecona_sroka/trainer/.venv-train/bin/python}
TARGET="$OPRD/.venv-train"
if [[ -e "$TARGET" ]]; then
  echo "Katalog juz istnieje: $TARGET; nie zmieniam istniejacego srodowiska." >&2
  exit 1
fi
uv venv --python "$BASE_PY" "$TARGET"
# Instalujemy przed podlaczeniem bibliotek bazowych, aby instalator nie dotykal ich w ogole.
uv pip install --python "$TARGET/bin/python" --no-deps \
  'transformers==4.57.3' 'tokenizers==0.22.1' 'huggingface-hub==0.36.0'
BASE_SITE=$("$BASE_PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$TARGET/bin/python" - "$BASE_SITE" <<'PY'
import sys, sysconfig
from pathlib import Path
base = Path(sys.argv[1])
assert base.is_dir()
site = Path(sysconfig.get_path('purelib'))
(site / 'oprd_shared_packages.pth').write_text(str(base) + '\n')
PY
USE_TF=0 "$TARGET/bin/python" - <<'PY'
import torch, transformers, tokenizers, huggingface_hub, wandb, accelerate
print('torch', torch.__version__)
print('transformers', transformers.__version__)
print('tokenizers', tokenizers.__version__)
print('huggingface_hub', huggingface_hub.__version__)
print('wandb', wandb.__version__)
print('accelerate', accelerate.__version__)
assert transformers.__version__ == '4.57.3'
assert hasattr(torch.nn.functional, 'grouped_mm')
PY
echo "Gotowe: PY=$TARGET/bin/python"
