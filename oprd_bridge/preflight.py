"""Kontrola plikow, importow modelu i grouped_mm przed uruchomieniem serwerow."""
import argparse
import json
from pathlib import Path
import subprocess

import common  # USE_TF=0 przed importem transformers
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--bridge")
    p.add_argument("--objective", choices=['bridge', 'sampled-opd'], default='bridge')
    p.add_argument("--sglang-python", required=True)
    p.add_argument("--cpu-only", action="store_true", help="Pomin sprawdzenie GPU (tylko lokalna kontrola).")
    a = p.parse_args()
    for folder in (a.student, a.teacher):
        root = Path(folder)
        idx = root / "model.safetensors.index.json"
        weights = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
        for name in weights:
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
    config = AutoConfig.from_pretrained(a.student, trust_remote_code=True, local_files_only=True)
    cls = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], a.student, local_files_only=True)
    # Konstrukcja na meta sprawdza tez zgodnosc remote code z API transformers.
    with torch.device("meta"):
        model = cls(config)
    del model
    st = AutoTokenizer.from_pretrained(a.student, local_files_only=True)
    tt = AutoTokenizer.from_pretrained(a.teacher, local_files_only=True)
    common.check_same_vocab(st, tt)
    if st.chat_template != tt.chat_template:
        raise ValueError("Rozne szablony: sprawdz zgodnosc z mostem")
    if a.objective == 'bridge':
        if not a.bridge:
            p.error('--bridge is required for Bridge training')
        bridge = torch.load(a.bridge, map_location="cpu", weights_only=True)
        if bridge["b_S"] is not None:
            raise ValueError("Trening nie obsluguje mostu z biasem")
        tc = AutoConfig.from_pretrained(a.teacher, local_files_only=True)
        assert len(bridge["P_S"]) == config.num_hidden_layers
        for ps, pt, mu, layer in zip(bridge["P_S"], bridge["P_T"], bridge["mu_T"], bridge["phi"]):
            assert ps.shape == (bridge["r_max"], config.hidden_size)
            assert pt.shape == (bridge["r_max"], tc.hidden_size)
            assert mu.shape == (tc.hidden_size,) and 0 <= layer < tc.num_hidden_layers
            assert all(torch.isfinite(t).all().item() for t in (ps, pt, mu))
    print(f"Pliki, tokenizer i konstrukcja modelu: OK (objective={a.objective})", flush=True)
    if not a.cpu_only:
        if torch.cuda.device_count() < 8:
            raise RuntimeError("Launcher wymaga 8 dostepnych GPU")
        if not hasattr(F, "grouped_mm"):
            raise RuntimeError("Brak F.grouped_mm; wybierz nowsze srodowisko treningowe")
        x = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        offs = torch.tensor([16, 32], device="cuda", dtype=torch.int32)
        F.grouped_mm(x, w, offs=offs).float().square().mean().backward()
        torch.cuda.synchronize()
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
        print("8 GPU + grouped_mm forward/backward: OK", flush=True)
    subprocess.run(["bash", str(Path(__file__).with_name("with_cuda_libs.sh")),
                    a.sglang_python, "-c", """
import torch
# Najpierw jeden import kernela: registry inaczej powtarza blad dla kazdego modelu.
import sgl_kernel
from sglang.srt.models.registry import ModelRegistry
name = 'BailingMoeV2ForCausalLM'
if name not in ModelRegistry.get_supported_archs():
    raise RuntimeError('Ten SGLang nie obsluguje ' + name)
print('SGLang: BailingMoeV2ForCausalLM OK')
from sglang.srt.managers.io_struct import UpdateWeightsFromDistributedReqInput
UpdateWeightsFromDistributedReqInput(names=['probe'], dtypes=['bfloat16'], shapes=[[1]],
                                    load_format='flattened_bucket', flush_cache=False)
from sglang.srt.model_executor.model_runner import ModelRunner
if not hasattr(ModelRunner, '_update_bucketed_weights_from_distributed'):
    raise RuntimeError('SGLang nie obsluguje synchronizacji flattened_bucket')
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
if not getattr(FlattenedTensorBucket, 'supports_multi_dtypes', False):
    raise RuntimeError('Synchronizacja wymaga flattened_bucket z protokolem uint8 (supports_multi_dtypes)')
print('SGLang: distributed flattened_bucket weight sync API OK')
"""], check=True, timeout=300)


if __name__ == "__main__":
    main()
