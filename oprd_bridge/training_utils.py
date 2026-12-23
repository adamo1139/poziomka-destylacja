"""Normalizacja FSDP, metryki i retencja eksportow treningu."""

from pathlib import Path
import re
import shutil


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
    return out


def prune_checkpoints(out, keep):
    if keep <= 0:
        return
    complete = sorted(p for p in Path(out).iterdir()
                      if re.fullmatch(r"step_\d{5,}", p.name) and not p.is_symlink()
                      and p.is_dir() and (p / "checkpoint_complete").is_file())
    for path in complete[:-keep]:
        shutil.rmtree(path)
