"""Normalizacja FSDP, metryki i retencja eksportow treningu."""

from pathlib import Path
import re
import shutil
import math
import os


def lr_multiplier(step, warmup_steps, total_steps, schedule="constant"):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) /
                                 max(1, total_steps - warmup_steps)))
    raise ValueError(f"Unknown LR schedule: {schedule}")


def publish_rolling_checkpoint(root, step):
    """Publish a completed export before pruning the previous generation."""
    root = Path(root)
    name = f"step_{step:05d}"
    pending = root / ("." + name + ".tmp")
    if not (pending / "model.safetensors").is_file():
        raise FileNotFoundError(pending / "model.safetensors")
    (pending / "checkpoint_complete").touch()
    pending.rename(root / name)
    pointer = root / ".latest.tmp"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(name, target_is_directory=True)
    os.replace(pointer, root / "latest")
    prune_checkpoints(root, 1)


def resolve_batch_size(global_batch, prompts, samples):
    if samples < 1:
        raise ValueError("samples musi byc dodatnie")
    if global_batch is None:
        global_batch = prompts * samples if prompts is not None else 256
    if global_batch < 1 or global_batch % samples:
        raise ValueError("global-batch-size musi byc dodatnie i podzielne przez samples")
    if prompts is not None and prompts * samples != global_batch:
        raise ValueError("global-batch-size musi byc rowne prompts-per-step * samples")
    return global_batch // samples, global_batch


def fsdp_token_mean(loss_sum, global_tokens, world_size):
    # FSDP usrednia gradienty rang: kompensujemy dzielenie przez world_size.
    return loss_sum * world_size / global_tokens


def wandb_metrics(metrics, layers):
    prefix = "eval" if metrics.get("eval") else "train"
    out = {"optimizer_step": metrics["step"]}
    for key, value in metrics.items():
        if key == "cos_layers":
            out.update({f"{prefix}/cos_layer_{l}": v for l, v in zip(layers, value)})
        elif key not in ("step", "eval"):
            out[f"{prefix}/{key}"] = value
    if prefix == "train" and all(k in metrics for k in ("t_rollout", "t_train", "t_sync", "tokens")):
        seconds = sum(metrics[k] for k in ("t_rollout", "t_train", "t_sync"))
        out["train/step_seconds"] = seconds
        if seconds > 0:
            out["train/generated_tok_s"] = metrics["tokens"] / seconds
        if metrics.get("t_generate", 0) > 0:
            out["train/rollout_tok_s"] = metrics["tokens"] / metrics["t_generate"]
    return out


def prune_checkpoints(out, keep):
    if keep <= 0:
        return
    complete = sorted(p for p in Path(out).iterdir()
                      if re.fullmatch(r"step_\d{5,}", p.name) and not p.is_symlink()
                      and p.is_dir() and (p / "checkpoint_complete").is_file())
    for path in complete[:-keep]:
        shutil.rmtree(path)
