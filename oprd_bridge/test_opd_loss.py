import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from opd_loss import surrogate, sampled_logp, patch_opd_head, response_inputs, opd_loss, token_reward, reward_stats
from teacher_server import Teacher, encode, decode

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 5)
        self.norm = nn.LayerNorm(5)
    def forward(self, input_ids, attention_mask, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.norm(self.embed(input_ids)))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Decoder()
        self.head = nn.Linear(5, 11)
    def get_decoder(self):
        return self.model
    def get_output_embeddings(self):
        return self.head

def sequences():
    return [dict(ids=[1, 2, 3, 4], start=2, s_logp=[-2., -3.], t_logp=[-1., -2.]),
            dict(ids=[5, 6, 7], start=1, s_logp=[-3., -2.], t_logp=[-2., -1.])]

class OPDTests(unittest.TestCase):
    def test_expected_gradient_matches_reverse_kl(self):
        logits = torch.tensor([.4, -.7, 1.2], requires_grad=True)
        logq = logits.log_softmax(0)
        old = logq.detach().clone().requires_grad_()
        teacher = torch.tensor([.2, .5, .3]).log().requires_grad_()
        loss = surrogate(logq.exp().detach() * logq, old, teacher)
        got, = torch.autograd.grad(loss, logits, retain_graph=True)
        exact = (logq.exp() * (logq - teacher.detach())).sum()
        want, = torch.autograd.grad(exact, logits)
        torch.testing.assert_close(got, want)
        self.assertIsNone(old.grad)
        self.assertIsNone(teacher.grad)
        x = torch.randn(3, requires_grad=True)
        surrogate(x, old, old).backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_chunk_head_matches_dense_gradients(self):
        torch.manual_seed(7)
        head = nn.Linear(5, 11)
        dense = copy.deepcopy(head)
        patch_opd_head(head, 3)
        h = torch.randn(8, 5, requires_grad=True)
        hd = h.detach().clone().requires_grad_()
        labels = torch.arange(8)
        old, teacher = torch.randn(8), torch.randn(8)
        loss, lp = head(h, labels, old, teacher)
        dense_lp = sampled_logp(dense(hd), labels)
        ref = surrogate(dense_lp, old, teacher)
        loss.backward()
        ref.backward()
        torch.testing.assert_close(loss, ref)
        torch.testing.assert_close(lp, dense_lp)
        torch.testing.assert_close(h.grad, hd.grad)
        for p, q in zip(head.parameters(), dense.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        self.assertFalse(lp.requires_grad)

    def test_power_reward_bounds_sign_precision_and_detachment(self):
        old = torch.tensor([-10000., -1., -.2, -2., 0.], requires_grad=True)
        teacher = torch.tensor([-1., -10000., -.200001, -2., -10000.], requires_grad=True)
        for alpha in (.1, 1., 5., 100.):
            reward = token_reward(old, teacher, 'power', alpha)
            expected = (teacher.double().exp().pow(alpha) - old.double().exp().pow(alpha)).float()
            torch.testing.assert_close(reward, expected, atol=1e-7, rtol=2e-5)
            self.assertTrue(torch.isfinite(reward).all())
            self.assertTrue((reward.abs() <= 1).all())
            self.assertFalse(reward.requires_grad)
            self.assertEqual(reward[3].item(), 0.)
        for alpha in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                token_reward(old, teacher, 'power', alpha)

    def test_power_chunk_gradient_matches_dense_and_direction(self):
        torch.manual_seed(4)
        head = nn.Linear(5, 11)
        dense = copy.deepcopy(head)
        patch_opd_head(head, 3, reward='power', alpha=1.)
        h = torch.randn(8, 5, requires_grad=True)
        hd = h.detach().clone().requires_grad_()
        labels = torch.arange(8)
        old, teacher = -torch.rand(8) * 5, -torch.rand(8) * 5
        loss, _ = head(h, labels, old, teacher)
        lp = sampled_logp(dense(hd), labels)
        expected = -(lp * (teacher.exp() - old.exp())).sum()
        loss.backward()
        expected.backward()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(h.grad, hd.grad)
        for p, q in zip(head.parameters(), dense.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        # Teacher favors sampled token 0: gradient descent must raise its logit.
        logits = torch.zeros(2, requires_grad=True)
        surrogate(logits.log_softmax(0)[:1], torch.tensor([-.693147]),
                  torch.tensor([-.1]), 'power', 1.).backward()
        self.assertLess(logits.grad[0].item(), 0.)
        self.assertGreater(logits.grad[1].item(), 0.)

    def test_reward_stats_use_all_tokens(self):
        seqs = sequences()
        stats = reward_stats(seqs, 'power', 1.)
        reward = torch.tensor([t for s in seqs for t in s['t_logp']]).exp() - torch.tensor(
            [t for s in seqs for t in s['s_logp']]).exp()
        self.assertAlmostEqual(stats['reward_mean'], reward.mean().item())
        self.assertAlmostEqual(stats['reward_std'], reward.std(unbiased=False).item())
        self.assertLessEqual(stats['reward_min'], stats['reward_p05'])
        self.assertLessEqual(stats['reward_p95'], stats['reward_max'])

    def test_response_shift_and_padding(self):
        last = torch.arange(40).reshape(2, 4, 5).float()
        h, labels, old, teacher = response_inputs(last, sequences())
        torch.testing.assert_close(h, torch.cat([last[0, 1:3], last[1, :2]]))
        self.assertEqual(labels.tolist(), [3, 4, 6, 7])
        self.assertEqual(old.dtype, torch.float32)
        bad = sequences()
        bad[0]['s_logp'] = []
        with self.assertRaises(ValueError):
            response_inputs(last, bad)

    def test_backbone_norm_and_head_receive_gradient(self):
        model = Model()
        patch_opd_head(model.head, 2)
        loss, metrics = opd_loss(model, sequences(), 'cpu', 0)
        loss.backward()
        self.assertEqual(metrics.shape, (3,))
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0)

    def test_teacher_and_wire_formats(self):
        teacher = Teacher.__new__(Teacher)
        teacher.model = Model().eval()
        teacher.objective = 'sampled-opd'
        teacher.logit_chunk = 1
        teacher.batch_tokens = 20
        teacher.device = 'cpu'
        seqs = sequences()
        got = teacher.score(seqs, [], 0)
        self.assertEqual(decode(encode(got)), got)
        for seq, result in zip(seqs, got):
            ids = torch.tensor([seq['ids']])
            last = teacher.model.model(ids, torch.ones_like(ids)).last_hidden_state
            lp = sampled_logp(teacher.model.head(last[0, seq['start']-1:-1]), ids[0, seq['start']:])
            torch.testing.assert_close(torch.tensor(result['logp']), lp)
            self.assertNotIn('z', result)
        z = np.arange(12, dtype=np.float16).reshape(2, 3, 2)
        bridge = decode(encode([dict(z=z, logp=[-1., -2., -3.])]))[0]
        np.testing.assert_array_equal(bridge['z'], z)

if __name__ == '__main__':
    unittest.main()
