"""Small CPU-only histories for shared-axis W&B comparison charts."""
from collections import defaultdict


class TrainingCharts:
    def __init__(self, layers):
        self.layers = layers
        self.history = defaultdict(list)

    def update(self, metrics):
        from training_utils import wandb_metrics
        values = wandb_metrics(metrics, self.layers)
        for key, value in values.items():
            if key != "optimizer_step" and isinstance(value, (int, float)):
                self.history[key].append((metrics["step"], value))
        return values

    def plots(self, plot):
        groups = {
            "bridge_loss": ("Normalized Bridge loss", ["train/loss"]),
            "opd_surrogate": ("OPD policy-gradient surrogate (not KL)", ['train/opd_surrogate']),
            "opd_rewards": ("Token reward distribution", [f'train/reward_{key}' for key in
                              ('min', 'p05', 'median', 'p95', 'max', 'mean')]),
            "opd_reward_scale": ("Token reward scale", ['train/reward_std', 'train/reward_abs_mean']),
            "opd_nll": ("Response token NLL", ['train/student_nll', 'train/teacher_nll']),
            "train_serve_gap": ("Mean absolute trainer / rollout log-prob difference", ['train/train_rollout_logp_abs_diff']),
            "grad_norm": ("Gradient norm", ["train/grad_norm"]),
            "allocation_retries": ("Allocation retries per step (max across ranks)", ["train/alloc_retries_max"]),
            "learning_rate": ("Learning rate", ["train/lr"]),
            "bridge_cosine": ("Bridge cosine by layer", [f"train/cos_layer_{l}" for l in self.layers]),
            "kl": ("Sampled-token KL: train / eval", [f"{p}/{k}" for p in ("train", "eval") for k in ("kl_k1", "kl_k3")]),
            "step_time": ("Step stages (seconds)", [f"train/{k}" for k in ("t_generate", "t_teacher", "t_train", "t_sync")]),
            "weight_sync": ("Weight sync (seconds)", [f"train/{k}" for k in ("t_sync_gather", "t_sync_send")]),
            "vram": ("Peak VRAM across training ranks (GiB)", [f"train/{k}" for k in ("peak_allocated_gib", "peak_reserved_gib")]),
            "throughput": ("Response tokens per second", [f"train/{k}" for k in ("generated_tok_s", "rollout_tok_s")]),
            "response_length": ("Mean response length: train / eval", [f"{p}/len" for p in ("train", "eval")]),
            "truncated": ("Truncated response fraction: train / eval", [f"{p}/truncated" for p in ("train", "eval")]),
        }
        out = {}
        for name, (title, keys) in groups.items():
            keys = [k for k in keys if self.history[k]]
            if keys:
                out[f"charts/{name}"] = plot.line_series(
                    xs=[[x for x, _ in self.history[k]] for k in keys],
                    ys=[[y for _, y in self.history[k]] for k in keys],
                    keys=keys, title=title, xname="optimizer_step")
        return out
