"""Sampled-token OPD: frozen rollout reward times current log probability.

Minimize -sum(reward.detach() * log q_current).
Reward: log p_teacher - log q_rollout, or p_teacher**alpha - q_rollout**alpha.
One fresh batch, one optimizer update; no PPO reuse/clipping and no Bridge loss.
The scalar surrogate is not itself KL. KL is reported separately on rollouts.
"""
import math
import types

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sampled_logp(logits, labels):
    return -F.cross_entropy(logits.float(), labels, reduction='none')


def validate_reward(mode, alpha):
    if mode not in ('log-ratio', 'power'):
        raise ValueError('Unknown OPD reward mode')
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('power-alpha must be finite and positive')


def token_reward(rollout_logp, teacher_logp, mode='log-ratio', alpha=1.0):
    """Detached FP32 token reward; PowerOPD uses p_teacher**alpha - p_student**alpha.

    No division by alpha, clipping or batch normalization. Compute the difference
    with expm1 to preserve precision when teacher and student nearly agree.
    """
    validate_reward(mode, alpha)
    old, teacher = rollout_logp.detach().float(), teacher_logp.detach().float()
    if mode == 'log-ratio':
        return teacher - old
    a, b = alpha * teacher, alpha * old
    # Both exponents are nonpositive log probabilities. The difference is bounded.
    magnitude = torch.exp(torch.maximum(a, b)) * (-torch.expm1(-torch.abs(a - b)))
    return torch.sign(a - b) * magnitude


def reward_stats(seqs, mode, alpha):
    old = torch.tensor([v for s in seqs for v in s['s_logp']], dtype=torch.float32)
    teacher = torch.tensor([v for s in seqs for v in s['t_logp']], dtype=torch.float32)
    reward = token_reward(old, teacher, mode, alpha)
    quantiles = torch.quantile(reward, torch.tensor([0., .05, .5, .95, 1.]))
    result = dict(zip(('reward_min', 'reward_p05', 'reward_median', 'reward_p95', 'reward_max'),
                      quantiles.tolist()))
    result.update(reward_mean=reward.mean().item(), reward_std=reward.std(unbiased=False).item(),
                  reward_abs_mean=reward.abs().mean().item())
    return result


def surrogate(logp, rollout_logp, teacher_logp, mode='log-ratio', alpha=1.0):
    return -(logp * token_reward(rollout_logp, teacher_logp, mode, alpha)).sum()


def head_loss_forward(self, hidden, labels, rollout_logp, teacher_logp):
    # One FSDP head forward per microbatch, regardless of response length.
    # Chunks are inside that forward, so ranks have identical collective counts.
    def chunk(h, target, old, teacher):
        logp = sampled_logp(F.linear(h, self.weight, self.bias), target)
        return surrogate(logp, old, teacher, self.opd_reward, self.power_alpha), logp.detach()
    losses, current = [], []
    for start in range(0, hidden.shape[0], self.opd_chunk_tokens):
        end = start + self.opd_chunk_tokens
        loss, logp = checkpoint(chunk, hidden[start:end], labels[start:end],
                               rollout_logp[start:end], teacher_logp[start:end],
                               use_reentrant=False, preserve_rng_state=False)
        losses.append(loss)
        current.append(logp)
    return torch.stack(losses).sum(), torch.cat(current)


def patch_opd_head(head, chunk_tokens, reward="log-ratio", alpha=1.0):
    validate_reward(reward, alpha)
    if not isinstance(head, torch.nn.Linear):
        raise TypeError('Sampled OPD currently requires a linear LM head')
    if chunk_tokens < 1:
        raise ValueError('opd-logit-chunk must be positive')
    head.opd_chunk_tokens = chunk_tokens
    head.opd_reward = reward
    head.power_alpha = alpha
    head.forward = types.MethodType(head_loss_forward, head)


def response_inputs(last, seqs):
    """Hidden state at t-1 predicts response token at t; exclude prompt/padding."""
    hidden, labels, old, teacher = [], [], [], []
    for i, seq in enumerate(seqs):
        start, end = seq['start'], len(seq['ids'])
        if not 0 < start < end:
            raise ValueError('OPD requires a nonempty prompt and response')
        if len(seq['s_logp']) != end - start or len(seq['t_logp']) != end - start:
            raise ValueError('OPD log probabilities must match response tokens')
        hidden.append(last[i, start - 1:end - 1])
        labels.extend(seq['ids'][start:end])
        old.extend(seq['s_logp'])
        teacher.extend(seq['t_logp'])
    return (torch.cat(hidden), torch.tensor(labels, device=last.device, dtype=torch.long),
            torch.tensor(old, device=last.device, dtype=torch.float32),
            torch.tensor(teacher, device=last.device, dtype=torch.float32))


def opd_loss(model, seqs, device, pad_id):
    width = max(len(s['ids']) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(seqs):
        ids[i, :len(seq['ids'])] = torch.tensor(seq['ids'], device=device)
        mask[i, :len(seq['ids'])] = 1
    last = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    hidden, labels, old, teacher = response_inputs(last, seqs)
    if not torch.isfinite(old).all() or not torch.isfinite(teacher).all():
        raise ValueError('Non-finite rollout/teacher log probabilities')
    if (old > 0).any() or (teacher > 0).any():
        raise ValueError('Log probabilities must be nonpositive')
    loss, logp = model.get_output_embeddings()(hidden, labels, old, teacher)
    # Sum metrics: current-policy NLL, teacher NLL, train/serve logp discrepancy.
    metrics = torch.stack([-logp.sum(), -teacher.sum(), (logp - old).abs().sum()]).detach()
    return loss, metrics
