"""Sampled-token OPD: frozen rollout reward times current log probability.

Minimize sum((log q_rollout - log p_teacher).detach() * log q_current).
One fresh batch, one optimizer update; no PPO reuse/clipping and no Bridge loss.
The scalar surrogate is not itself KL. KL is reported separately on rollouts.
"""
import types

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sampled_logp(logits, labels):
    return -F.cross_entropy(logits.float(), labels, reduction='none')


def surrogate(logp, rollout_logp, teacher_logp):
    return (logp * (rollout_logp - teacher_logp).detach()).sum()


def head_loss_forward(self, hidden, labels, rollout_logp, teacher_logp):
    # One FSDP head forward per microbatch, regardless of response length.
    # Chunks are inside that forward, so ranks have identical collective counts.
    def chunk(h, target, old, teacher):
        logp = sampled_logp(F.linear(h, self.weight, self.bias), target)
        return surrogate(logp, old, teacher), logp.detach()
    losses, current = [], []
    for start in range(0, hidden.shape[0], self.opd_chunk_tokens):
        end = start + self.opd_chunk_tokens
        loss, logp = checkpoint(chunk, hidden[start:end], labels[start:end],
                               rollout_logp[start:end], teacher_logp[start:end],
                               use_reentrant=False, preserve_rng_state=False)
        losses.append(loss)
        current.append(logp)
    return torch.stack(losses).sum(), torch.cat(current)


def patch_opd_head(head, chunk_tokens):
    if not isinstance(head, torch.nn.Linear):
        raise TypeError('Sampled OPD currently requires a linear LM head')
    if chunk_tokens < 1:
        raise ValueError('opd-logit-chunk must be positive')
    head.opd_chunk_tokens = chunk_tokens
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
    loss, logp = model.get_output_embeddings()(hidden, labels, old, teacher)
    # Sum metrics: current-policy NLL, teacher NLL, train/serve logp discrepancy.
    metrics = torch.stack([-logp.sum(), -teacher.sum(), (logp - old).abs().sum()]).detach()
    return loss, metrics
