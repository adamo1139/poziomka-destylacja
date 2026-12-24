#!/usr/bin/env python3
"""Etap 2 OPRD-Bridge: destylacja reprezentacji on-policy przez zamrozony most (rown. 14-15).

Krok (alg. 1, linie 16-19):
  1. rank 0: rollouty ucznia z SGLanga (/generate, t=1.0) - tokeny i logproby polityki
  2. rank 0: nauczyciel (teacher_server.py) - z_T = P_T (h_T - mu_T) i logproby tokenow
  3. wszystkie rangi: forward/backward ucznia, strata = srednia po warstwach z
     ||norm(P_S h_S) - norm(z_T)||^2 / r po tokenach odpowiedzi; krok AdamW
  4. strumien wag BF16 przez NCCL -> SGLang (bez dysku, porcje 64 MiB)

Most, LM head, koncowy norm i router MoE sa zamrozone (decyzja: najpierw sam Bridge,
bez OPD; router zamrozony, zeby strata na stanach posrednich nie rozjechala routingu).
Metryka: KL(uczen || nauczyciel) na rolloutach ucznia, estymatory k1 i k3 z logprobow
wylosowanych tokenow, na kazdym kroku (rollouty treningowe) i co --eval-every na val.

Rig (8x 3090 Ti): GPU0 SGLang, GPU1 teacher_server, GPU2-7 ten skrypt:
  CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --nproc-per-node 6 oprd_bridge/train.py ...
Lokalnie bez SGLanga i nauczyciela: --offline-cache (z teacher_server.py --dump),
--train-layers do ograniczenia pamieci.
"""

import argparse
import json
import os
import random
import shutil
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import common  # noqa: F401  (USE_TF=0)
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from common import LayerCapture, read_jsonl, render_prompt_ids
from moe_fast import moe_blocks, patch_model
from teacher_server import decode as decode_teacher
from training_utils import (fsdp_token_mean, prune_checkpoints, resolve_batch_size,
                            lr_multiplier, publish_rolling_checkpoint)
from weight_sync import ServingSync, sync_model, checkpoint_tensor, hf_views
from wandb_charts import TrainingCharts
from opd_loss import opd_loss, patch_opd_head, validate_reward, reward_stats


def post(url, payload, timeout=3600):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def log0(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


# ---------------------------------------------------------------- rollouty i nauczyciel (rank 0)

class Rollouts:
    def __init__(self, args, tok):
        self.args, self.tok = args, tok
        self.generate_seconds = self.teacher_seconds = 0.0
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.prompts = [r for r in read_jsonl(args.prompts) if r.get("split", "train") == "train"]
        self.eval_prompts = [r for r in read_jsonl(args.eval_prompts or args.prompts) if r.get("split") == "val"]
        # Zachowujemy pelna historie; odrzucamy za dlugie prompty zamiast ucinać rozmowe.
        budget = args.max_seq_len - args.max_new_tokens
        for name in ("prompts", "eval_prompts"):
            rows = getattr(self, name)
            kept = [p for p in rows if len(render_prompt_ids(tok, p["messages"], False)) <= budget]
            print(f"{name}: {len(kept)}/{len(rows)} miesci sie w limicie {budget} tokenow promptu", flush=True)
            setattr(self, name, kept)
        if not args.offline_cache and (not self.prompts or (args.eval_n and not self.eval_prompts)):
            raise ValueError("Brak promptow train/val po zastosowaniu limitu dlugosci")
        self.rng = random.Random(args.seed)
        self.order, self.pos = [], 0
        if args.offline_cache:
            self.cache = torch.load(args.offline_cache)["seqs"]

    def _next_prompts(self, n):
        out = []
        while len(out) < n:
            if self.pos >= len(self.order):
                self.order = list(range(len(self.prompts)))
                self.rng.shuffle(self.order)
                self.pos = 0
            out.append(self.prompts[self.order[self.pos]])
            self.pos += 1
        return out

    def generate(self, prompts, seed=None):
        a = self.args
        ids = [render_prompt_ids(self.tok, p["messages"], False) for p in prompts for _ in range(a.samples)]
        started = time.monotonic()
        print(f"ROLLOUT start: {len(ids)} odpowiedzi -> SGLang", flush=True)
        sp = {"temperature": a.temperature, "top_p": 1.0, "max_new_tokens": a.max_new_tokens,
              "stop_token_ids": [self.im_end]}
        if seed is not None:
            sp["sampling_seed"] = seed
        res = post(a.sglang + "/generate", {"input_ids": ids, "sampling_params": sp, "return_logprob": True})
        if len(res) != len(ids):
            raise ValueError("SGLang zwrocil niepelna liczbe odpowiedzi")
        seqs = []
        for prompt_ids, r in zip(ids, res):
            lp = r["meta_info"]["output_token_logprobs"]  # [(logprob, token_id, tekst)]
            out_ids = [t[1] for t in lp]
            if not out_ids:
                raise ValueError("Pusta odpowiedz SGLanga zmniejszylaby globalny batch; przerywam krok")
            seqs.append({"ids": prompt_ids + out_ids, "start": len(prompt_ids), "s_logp": [t[0] for t in lp],
                         "finish": (r["meta_info"].get("finish_reason") or {}).get("type")})
        if not seqs:
            raise ValueError("SGLang nie wygenerowal zadnych tokenow odpowiedzi")
        if any(len(s["ids"]) > a.max_seq_len for s in seqs):
            raise ValueError("SGLang przekroczyl limit dlugosci sekwencji")
        self.generate_seconds = time.monotonic() - started
        print(f"ROLLOUT done: {len(seqs)} odpowiedzi, {self.generate_seconds:.1f}s", flush=True)
        return seqs

    def score(self, seqs):
        a = self.args
        started = time.monotonic()
        print(f"TEACHER start: {len(seqs)} odpowiedzi -> /score (postep w teacher.log)", flush=True)
        res = decode_teacher(post(a.teacher + "/score", {
            "seqs": [{"ids": s["ids"], "start": s["start"]} for s in seqs],
            "layers": a.layers, "rank": a.rank})["results"])
        if len(res) != len(seqs):
            raise ValueError('Teacher returned an incomplete batch')
        for s, r in zip(seqs, res):
            s['t_logp'] = r['logp']
            if a.objective == 'bridge':
                s['z'] = torch.from_numpy(r['z'].copy())
        self.teacher_seconds = time.monotonic() - started
        print(f"TEACHER done: {len(seqs)} odpowiedzi, {self.teacher_seconds:.1f}s", flush=True)
        return seqs

    def batch(self):
        if self.args.offline_cache:  # stale rollouty (test mechaniki, nie on-policy)
            return [self.cache[self.rng.randrange(len(self.cache))] for _ in range(self.args.prompts_per_step * self.args.samples)]
        return self.score(self.generate(self._next_prompts(self.args.prompts_per_step)))


def kl_stats(seqs):
    """Reverse KL(uczen || nauczyciel) z logprobow wylosowanych tokenow (rollouty z t=1)."""
    parts = [np.asarray(s["s_logp"]) - np.asarray(s["t_logp"]) for s in seqs if s.get("s_logp")]
    if not parts:  # offline: brak logprobow polityki
        return {}
    d = np.concatenate(parts)
    return {"kl_k1": float(d.mean()), "kl_k3": float((np.exp(-d) - 1 + d).mean()),
            "kl_seq": float(d.sum() / len(seqs))}


# ---------------------------------------------------------------- model

def build_model(args, device):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.student, dtype=torch.bfloat16, attn_implementation=args.attn, trust_remote_code=True).to(device)
    patch_model(model, chunk_tokens=args.moe_chunk_tokens)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_layers = set(map(int, args.train_layers.split(","))) if args.train_layers else None
    token_opd = args.objective == 'sampled-opd'
    for name, p in model.named_parameters():
        frozen = (
            ((name.startswith("lm_head") or name == "model.norm.weight") and not token_opd)
            or ".mlp.gate.weight" in name  # router
            or (train_layers is not None and not any(name.startswith(f"model.layers.{l}.") for l in train_layers))
        )
        p.requires_grad_(not frozen)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    # master wagi w fp32; rzutujemy warstwa po warstwie, zeby nie trzymac calego modelu w fp32 na jednej karcie.
    # Decoder jest korzeniem FSDP. W Bridge glowa jest zamrozona w BF16;
    # sampled OPD ma dodatkowy shardowany, trenowalny LM head.
    # Zamrozone czesci zostaja w bf16 (przy --train-layers caly model w fp32 nie zmiescilby sie lokalnie).
    trainable = lambda m: any(p.requires_grad for p in m.parameters())
    for layer in model.model.layers:
        if trainable(layer):
            layer.float()
        fully_shard(layer, mp_policy=mp, reshard_after_forward=True)
        # Bound transient all-gather buffers on 24 GiB cards.
        layer.set_modules_to_forward_prefetch([])
        layer.set_modules_to_backward_prefetch([])
    if trainable(model.get_input_embeddings()):  # w Bailingu: model.word_embeddings
        model.get_input_embeddings().float()
    if token_opd:
        if model.get_output_embeddings().weight is model.get_input_embeddings().weight:
            raise ValueError('OPD head sharding requires untied input/output embeddings')
        model.model.norm.float()
        head = model.get_output_embeddings()
        patch_opd_head(head, args.opd_logit_chunk, args.opd_reward, args.power_alpha)
        head.float()
        # Keep cached rollout/teacher log-probs in FP32, not BF16 input autocast.
        head_mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       cast_forward_inputs=False)
        fully_shard(head, mp_policy=head_mp, reshard_after_forward=True)
        head.set_modules_to_forward_prefetch([])
        head.set_modules_to_backward_prefetch([])
    fully_shard(model.model, mp_policy=mp, reshard_after_forward=True)
    model.model.set_modules_to_forward_prefetch([])
    model.model.set_modules_to_backward_prefetch([])
    return model


def export_hf(model, out_dir, src_dir):
    """Pelne wagi (wszystkie rangi wolaja) -> rank 0 zapisuje katalog HF ladowalny przez SGLang/HF."""
    from safetensors.torch import save_file
    sd = {}
    for name, tensor in model.state_dict().items():
        full = checkpoint_tensor(name, tensor)
        if dist.get_rank() == 0:
            sd.update({key: value.contiguous() for key, value in hf_views(name, full.cpu())})
        del full
    if dist.get_rank() != 0:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(src_dir).iterdir():  # config, tokenizer, remote code - bez wag i indeksu
        if f.is_file() and not f.name.endswith((".safetensors", ".safetensors.index.json", ".bin")):
            shutil.copy2(f, out_dir / f.name)
    tmp = out_dir / "model.safetensors.tmp"
    save_file(sd, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out_dir / "model.safetensors")


# ---------------------------------------------------------------- strata

def microbatches(seqs, max_tokens, max_sequences=1):
    seqs = sorted(seqs, key=lambda s: len(s["ids"]))
    out, cur = [], []
    for s in seqs:
        if len(s["ids"]) > max_tokens:
            raise ValueError(f"Sekwencja {len(s['ids'])} przekracza --micro-tokens={max_tokens}")
        if cur and (len(s["ids"]) * (len(cur) + 1) > max_tokens or len(cur) >= max_sequences):
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def bridge_loss(model, mb, P_S, layers, device, pad_id):
    """Suma po tokenach (srednia po warstwach) + kosinusy per warstwa; normalizacja po stronie wywolujacego."""
    width = max(len(s["ids"]) for s in mb)
    ids = torch.full((len(mb), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(mb):
        ids[i, : len(s["ids"])] = torch.tensor(s["ids"])
        mask[i, : len(s["ids"])] = 1
    with LayerCapture(model, layers) as cap:
        model.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
    loss = 0.0
    cos = torch.zeros(len(layers), device=device)
    for j, l in enumerate(layers):
        h = torch.cat([cap.outputs[l][i, s["start"]: len(s["ids"])] for i, s in enumerate(mb)])
        zs = F.normalize(h.float() @ P_S[l].T, dim=-1)
        zt = F.normalize(torch.cat([s["z"][j] for s in mb]).to(device).float(), dim=-1)
        loss = loss + ((zs - zt) ** 2).mean(-1).sum() / len(layers)  # jak normalized_mse_loss w kodzie OPRD
        cos[j] = (zs * zt).sum(-1).sum().detach()
    return loss, cos


# ---------------------------------------------------------------- petla

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--bridge")
    p.add_argument("--objective", choices=['bridge', 'sampled-opd'], default='bridge')
    p.add_argument("--opd-logit-chunk", type=int, default=128)
    p.add_argument("--opd-reward", choices=['log-ratio', 'power'], default='log-ratio')
    p.add_argument("--power-alpha", type=float, default=1.0)
    p.add_argument("--prompts", required=True, help="JSONL z prompts.py (split=train).")
    p.add_argument("--eval-prompts", help="JSONL z promptami val (domyslnie split=val z --prompts).")
    p.add_argument("--out", required=True)
    p.add_argument("--sglang", default="http://127.0.0.1:30000")
    p.add_argument("--teacher", default="http://127.0.0.1:30100")
    p.add_argument("--sync-dir", help="Przestarzale; synchronizacja NCCL nie uzywa katalogu.")
    p.add_argument("--sync-bucket-mb", type=int, default=64)
    p.add_argument("--sync-port", type=int, default=0, help="Port grupy aktualizacji; 0 = wolny port.")
    p.add_argument("--offline-cache", help="Cache z teacher_server.py --dump zamiast SGLanga i nauczyciela.")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--global-batch-size", type=int, help="Liczba odpowiedzi na krok; domyslnie 256.")
    p.add_argument("--prompts-per-step", type=int, help="Alternatywnie: liczba promptow przed pomnozeniem przez samples.")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-seq-len", type=int, default=4096, help="Twardy limit prompt + odpowiedz.")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                   help="Po warmup: staly LR (domyslnie) lub cosine decay.")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--layers", default=",".join(map(str, range(1, 16))), help="Warstwy ucznia w stracie (bez 0).")
    p.add_argument("--train-layers", help="Tylko te warstwy trenowalne (lokalne testy pamieciowe).")
    p.add_argument("--micro-tokens", type=int, default=4096,
                   help="Tokeny (z paddingiem) na mikrobatch; wejscie ekspertow to x32 tyle wierszy.")
    p.add_argument("--micro-sequences", type=int, default=1, help="Maks. sekwencji na forward; reszta przez akumulacje.")
    p.add_argument("--moe-chunk-tokens", type=int, default=256, help="Limit tokenow w pojedynczym grouped GEMM; 0 = bez podzialu.")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="Gradient checkpointing warstw (domyslnie wlaczony).")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--save-every", type=int, default=85, help="Stale eksporty HF; dodatkowo ostatni krok.")
    p.add_argument("--rolling-save-every", type=int, default=10,
                   help="Zastepowany checkpoint samych wag; 0 = wylacz.")
    p.add_argument("--keep-checkpoints", type=int, default=0, help="Retencja stalych eksportow HF; 0 = wszystkie.")
    p.add_argument("--control-timeout-minutes", type=int, default=120)
    p.add_argument("--wandb-project", help="Wlacza logowanie metryk do W&B.")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    p.add_argument("--no-sync", action="store_true", help="Bez aktualizacji SGLanga (tylko testy).")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    try:
        validate_reward(args.opd_reward, args.power_alpha)
    except ValueError as exc:
        p.error(str(exc))
    if args.objective == 'bridge' and args.opd_reward != 'log-ratio':
        p.error('--opd-reward power requires --objective sampled-opd')
    if args.objective == 'bridge' and not args.bridge:
        p.error('--bridge is required for Bridge training')
    if args.objective == 'sampled-opd' and (args.offline_cache or args.train_layers or args.no_sync):
        p.error('sampled-opd requires fresh rollouts, weight sync and training the full backbone/head')
    if args.opd_logit_chunk < 1:
        p.error('--opd-logit-chunk must be positive')
    try:
        args.prompts_per_step, args.global_batch_size = resolve_batch_size(
            args.global_batch_size, args.prompts_per_step, args.samples)
    except ValueError as exc:
        p.error(str(exc))
    args.layers = [int(x) for x in args.layers.split(",")]
    if not 0 < args.max_new_tokens < args.max_seq_len <= args.micro_tokens:
        p.error("Wymagane: 0 < max-new-tokens < max-seq-len <= micro-tokens")
    if min(args.steps, args.prompts_per_step, args.samples, args.eval_every, args.save_every,
           args.control_timeout_minutes, args.micro_sequences, args.sync_bucket_mb) < 1 or min(
               args.eval_n, args.keep_checkpoints, args.moe_chunk_tokens, args.rolling_save_every) < 0:
        p.error("Nieprawidlowe liczby krokow, promptow lub checkpointow")
    if not 0 <= args.warmup < 1:
        p.error("warmup musi byc w przedziale [0, 1)")
    if args.temperature != 1.0:
        p.error("Estymatory KL wymagaja rolloutow z --temperature 1.0")

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    # Do NOT bind device_id: c10d would then split this communicator when rank 0
    # creates the independent serving group, waiting forever for the other ranks.
    # set_device above and the immediate tensor collective still verify NCCL early.
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    probe = torch.ones(1, device=device)
    dist.all_reduce(probe)
    if probe.item() != world:
        raise RuntimeError("Niepoprawny wynik poczatkowej kontroli NCCL")
    # Dlugie rollouty i ewaluacja czekaja na CPU, bez wiszacych kolektywow NCCL.
    control = dist.new_group(backend="gloo", timeout=timedelta(minutes=args.control_timeout_minutes))

    def rank0_call(fn):
        result = [None]
        if rank == 0:
            try:
                result[0] = (True, fn())
            except Exception as exc:
                result[0] = (False, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(result, src=0, group=control)
        ok, value = result[0]
        if not ok:
            raise RuntimeError(value)
        return value

    torch.manual_seed(args.seed)
    out = Path(args.out)
    def prepare_output():
        out.mkdir(parents=True, exist_ok=True)
        if (out / "args.json").exists() or (out / "metrics.jsonl").exists():
            raise ValueError(f"Katalog {out} zawiera poprzedni trening; wybierz nowy --out (brak resume)")
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    rank0_call(prepare_output)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.student)
    pad_id = tok.pad_token_id or 0
    P_S = None
    if args.objective == 'bridge':
        bridge = torch.load(args.bridge)
        P_S = {l: bridge["P_S"][l][: args.rank].to(device).float() for l in args.layers}
    model = build_model(args, device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)  # DTensor: numel globalny
    log0(f"world {world}, trenowalne parametry {n_train / 1e9:.2f}B, warstwy straty {args.layers}, r={args.rank}")
    log0(f'objective={args.objective}; ' + ('Bridge loss only' if args.objective == 'bridge' else
         f'sampled-token OPD, reward={args.opd_reward}, alpha={args.power_alpha}; LM head + final norm trainable, router frozen'))
    log0(f"global batch {args.global_batch_size} odpowiedzi = {args.prompts_per_step} promptow x {args.samples}; "
         f"{world} rang treningu, micro-sequences={args.micro_sequences}, akumulacja gradientow")
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999),
                            weight_decay=args.weight_decay, foreach=False)
    warm = max(1, int(args.warmup * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_multiplier(s, warm, args.steps, args.lr_schedule))

    # obciazenie ekspertow: histogram wyborow routera na warstwe
    load = {}
    def gate_hook(name):
        def hook(_m, _i, o):
            load[name] = load.get(name, 0) + torch.bincount(o[0].reshape(-1), minlength=_m.num_experts)
        return hook
    for name, block in moe_blocks(model):
        block.gate.register_forward_hook(gate_hook(name))

    ro = None
    def setup_rollouts():
        nonlocal ro
        ro = Rollouts(args, tok)
    rank0_call(setup_rollouts)
    sender = None
    def setup_sync():
        nonlocal sender
        if not args.no_sync and not args.offline_cache:
            sender = ServingSync(args.sglang, args.sync_bucket_mb, args.sync_port)
    rank0_call(setup_sync)
    if not args.no_sync and not args.offline_cache:
        log0("SYNC PROBE start: niezmienione model.norm.weight -> SGLang (NCCL)")
        sync_model(model, sender, rank0_call, names=["model.norm.weight"])
        log0("SYNC PROBE OK: transfer NCCL i flush KV zakonczone przed ewaluacja")
    metrics_f = open(out / "metrics.jsonl", "a") if rank == 0 else None
    wb = None
    charts = TrainingCharts(args.layers)
    def setup_wandb():
        nonlocal wb
        if args.wandb_project:
            import wandb
            wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                            name=args.wandb_name or out.name, config=vars(args),
                            dir=str(out), mode=args.wandb_mode)
            wb.define_metric("optimizer_step")
            wb.define_metric("train/*", step_metric="optimizer_step")
            wb.define_metric("eval/*", step_metric="optimizer_step")
            wb.define_metric("charts/*", step_metric="optimizer_step")
    rank0_call(setup_wandb)

    def record(m):
        metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        if wb is not None:
            values = charts.update(m)
            if m.get("eval") or m["step"] == 1 or m["step"] % args.eval_every == 0 or m["step"] == args.steps:
                import wandb
                values.update(charts.plots(wandb.plot))
            wb.log(values)

    def evaluate(step):
        if args.offline_cache or not args.eval_n:
            return
        prompts = ro.eval_prompts[: args.eval_n]
        seqs = ro.score(ro.generate(prompts, seed=12345))
        m = {"step": step, "eval": True, **kl_stats(seqs),
             "len": float(np.mean([len(s["ids"]) - s["start"] for s in seqs])),
             "truncated": float(np.mean([s["finish"] == "length" for s in seqs]))}
        print("EVAL", json.dumps(m), flush=True)
        record(m)

    model.train()
    rank0_call(lambda: evaluate(0))
    for step in range(1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats(device)
        alloc_retries_start = torch.cuda.memory_stats(device).get("num_alloc_retries", 0)
        t0 = time.time()
        log0(f"STEP {step}/{args.steps}: rollout + teacher, global batch={args.global_batch_size}")
        seqs = rank0_call(lambda: ro.batch())
        log0(f"STEP {step}: batch odebrany przez rangi; przygotowanie FSDP")
        t_roll = time.time() - t0
        # rownowazenie tokenow miedzy rangami, potem wspolna liczba mikrobatchy (FSDP wymaga rownych krokow)
        seqs_sorted = sorted(seqs, key=lambda s: -len(s["ids"]))
        mine = [s for i, s in enumerate(seqs_sorted) if i % world == rank]
        if len(seqs) != args.global_batch_size:
            raise ValueError(f"Niepelny global batch: {len(seqs)} != {args.global_batch_size}")
        mbs = microbatches(mine, args.micro_tokens, args.micro_sequences)
        n_mb = torch.tensor(len(mbs), device=device)
        dist.all_reduce(n_mb, op=dist.ReduceOp.MAX)
        n_tok = torch.tensor(float(sum(len(s["ids"]) - s["start"] for s in seqs)), device=device)
        load.clear()
        cos_sum = torch.zeros(len(args.layers) if args.objective == 'bridge' else 3, device=device)
        loss_sum = torch.zeros((), device=device)
        n_micro = int(n_mb)
        log0(f"STEP {step}: TRAIN start, {n_micro} mikrobatchy/range, "
             f"rank0 allocated={torch.cuda.memory_allocated(device) / 1024**3:.2f} GiB, "
             f"MoE chunk checkpointing=on (chunk={args.moe_chunk_tokens})")
        last_progress = time.monotonic()
        for k in range(n_micro):
            mb = mbs[k] if k < len(mbs) else [seqs_sorted[-1]]
            if args.objective == 'bridge':
                loss, cos = bridge_loss(model, mb, P_S, args.layers, device, pad_id)
            else:
                loss, cos = opd_loss(model, mb, device, pad_id)
            scale = 1.0 if k < len(mbs) else 0.0
            cos = cos * scale
            fsdp_token_mean(loss * scale, n_tok, world).backward()
            loss_sum += loss.detach() * scale
            cos_sum += cos
            del loss, cos
            if rank == 0 and (k == 0 or k + 1 == n_micro or time.monotonic() - last_progress >= 30):
                # Completion, not just CPU enqueue; only at sparse progress points.
                torch.cuda.synchronize(device)
                log0(f"STEP {step}: TRAIN mikrobatch {k + 1}/{n_micro}, "
                     f"czas kroku={time.time() - t0:.1f}s, "
                     f"allocated={torch.cuda.memory_allocated(device) / 1024**3:.2f} GiB")
                last_progress = time.monotonic()
        log0(f"STEP {step}: OPTIMIZER start")
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        used_lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        for t in (loss_sum, cos_sum):
            dist.all_reduce(t)
        expert = torch.stack([v for _, v in sorted(load.items())]).float()
        dist.all_reduce(expert)
        torch.cuda.synchronize(device)
        t_train = time.time() - t0 - t_roll

        t1 = time.time()
        sync_metrics = {}
        if not args.no_sync and not args.offline_cache:
            log0(f"STEP {step}: SYNC start (NCCL)")
            sync_metrics = sync_model(model, sender, rank0_call)
            log0(f"STEP {step}: SYNC done")
        t_sync = time.time() - t1
        memory = torch.tensor([torch.cuda.max_memory_allocated(device),
                               torch.cuda.max_memory_reserved(device),
                               torch.cuda.memory_stats(device).get("num_alloc_retries", 0) - alloc_retries_start],
                              device=device, dtype=torch.float64)
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)

        if rank == 0:
            cos_l = (cos_sum / n_tok).tolist()
            share = expert / expert.sum(1, keepdim=True)
            m = {"step": step, "loss": float(loss_sum / n_tok), "cos": float(np.mean(cos_l)),
                 "cos_layers": [round(c, 4) for c in cos_l], "grad_norm": float(grad_norm),
                 "lr": used_lr, "tokens": int(n_tok), **kl_stats(seqs),
                 "len": float(n_tok) / len(seqs),
                 "truncated": float(np.mean([s.get("finish") == "length" for s in seqs])),
                 "expert_max_share": float(share.max(1).values.mean() * share.shape[1]),  # 1.0 = rowno
                 "experts_unused": float((expert == 0).float().sum(1).mean()),
                 "t_rollout": round(t_roll, 1), "t_train": round(t_train, 1), "t_sync": round(t_sync, 1)}
            m.update(sync_metrics)
            if args.objective == 'sampled-opd':
                # The policy-gradient surrogate may be negative; not a KL estimate.
                m['opd_surrogate'] = m.pop('loss')
                m.pop('cos')
                m.pop('cos_layers')
                m.update(zip(('student_nll', 'teacher_nll', 'train_rollout_logp_abs_diff'), cos_l))
                m.update(reward_stats(seqs, args.opd_reward, args.power_alpha))
            m.update(t_generate=ro.generate_seconds, t_teacher=ro.teacher_seconds)
            m.update({"sequences": len(seqs), "microbatches_per_rank": int(n_mb),
                      "peak_allocated_gib": float(memory[0] / 1024**3),
                      "peak_reserved_gib": float(memory[1] / 1024**3)})
            m["alloc_retries_max"] = int(memory[2])
            print(json.dumps(m), flush=True)
            record(m)
        if step % args.eval_every == 0:
            rank0_call(lambda: evaluate(step))
        if args.rolling_save_every and step % args.rolling_save_every == 0:
            rolling = out / "rolling"
            export_hf(model, rolling / f".step_{step:05d}.tmp", args.student)
            rank0_call(lambda: publish_rolling_checkpoint(rolling, step))
            log0(f"rolling checkpoint {rolling / 'latest'} (step {step}, weights only)")
        if step % args.save_every == 0 or step == args.steps:
            export_hf(model, out / f"step_{step:05d}", args.student)
            def finish_checkpoint():
                (out / f"step_{step:05d}" / "checkpoint_complete").touch()
                prune_checkpoints(out, args.keep_checkpoints)
            rank0_call(finish_checkpoint)
            log0(f"checkpoint {out / f'step_{step:05d}'}")
    rank0_call(sender.close if sender is not None else lambda: None)
    if rank == 0:
        metrics_f.close()
        if wb is not None:
            wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
