import tempfile
from pathlib import Path
import unittest

import torch

from training_utils import fsdp_token_mean, prune_checkpoints, wandb_metrics, resolve_batch_size
from train import microbatches
from training_utils import lr_multiplier, publish_rolling_checkpoint


class TrainingTests(unittest.TestCase):
    def test_constant_lr_after_warmup_including_last_update(self):
        p = torch.nn.Parameter(torch.ones(()))
        opt = torch.optim.AdamW([p], lr=1e-5)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_multiplier(s, 7, 250))
        used = []
        for _ in range(250):
            used.append(opt.param_groups[0]['lr'])
            p.grad = torch.ones_like(p)
            opt.step()
            sched.step()
        self.assertAlmostEqual(used[0], 1e-5 / 7)
        self.assertEqual(used[6:], [1e-5] * 244)

    def test_rolling_publish_retains_old_until_new_export_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            permanent = root / 'step_00085'
            permanent.mkdir()
            rolling = root / 'rolling'
            first = rolling / '.step_00010.tmp'
            first.mkdir(parents=True)
            (first / 'model.safetensors').write_bytes(b'first')
            publish_rolling_checkpoint(rolling, 10)
            second = rolling / '.step_00020.tmp'
            second.mkdir()
            with self.assertRaises(FileNotFoundError):
                publish_rolling_checkpoint(rolling, 20)
            self.assertEqual((rolling / 'latest' / 'model.safetensors').read_bytes(), b'first')
            (second / 'model.safetensors').write_bytes(b'second')
            publish_rolling_checkpoint(rolling, 20)
            self.assertFalse((rolling / 'step_00010').exists())
            self.assertEqual((rolling / 'latest' / 'model.safetensors').read_bytes(), b'second')
            self.assertTrue(permanent.is_dir())

    def test_global_batch_and_samples(self):
        self.assertEqual(resolve_batch_size(None, None, 1), (256, 256))
        self.assertEqual(resolve_batch_size(256, None, 2), (128, 256))
        self.assertEqual(resolve_batch_size(None, 6, 1), (6, 6))
        for args in [(256, 32, 1), (255, None, 2), (0, None, 1), (256, None, 0)]:
            with self.assertRaises(ValueError):
                resolve_batch_size(*args)

    def test_256_samples_accumulate_across_six_ranks(self):
        seqs = [{'ids': list(range(10 + i % 20))} for i in range(256)]
        seqs.sort(key=lambda s: -len(s['ids']))
        batches = [microbatches(seqs[rank::6], 100, 1) for rank in range(6)]
        self.assertEqual([len(x) for x in batches], [43, 43, 43, 43, 42, 42])
        self.assertEqual(sum(len(mb) for rank in batches for mb in rank), 256)

    def test_distributed_gradient_matches_global_mean(self):
        # Nierowne liczby tokenow i pusta ranga, jak przy dopelnianiu mikrobatchy.
        pieces = [torch.tensor([1., 2.]), torch.tensor([3.]), torch.tensor([]),
                  torch.tensor([4., 5., 6.]), torch.tensor([7.]), torch.tensor([8.])]
        total = sum(x.numel() for x in pieces)
        grads = []
        for x in pieces:
            w = torch.tensor(0.7, requires_grad=True)
            fsdp_token_mean(((w * x - 1) ** 2).sum(), total, len(pieces)).backward()
            grads.append(w.grad)
        w = torch.tensor(0.7, requires_grad=True)
        ((w * torch.cat(pieces) - 1) ** 2).mean().backward()
        torch.testing.assert_close(torch.stack(grads).mean(), w.grad)

    def test_retention_ignores_unfinished_and_unrelated_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ['step_00001', 'step_00002', 'step_00003', 'step_00004', 'sync']:
                (root / name).mkdir()
            for n in range(1, 4):
                (root / f'step_{n:05d}' / 'checkpoint_complete').touch()
            prune_checkpoints(root, 2)
            self.assertEqual({p.name for p in root.iterdir()},
                             {'step_00002', 'step_00003', 'step_00004', 'sync'})
            prune_checkpoints(root, 0)
            self.assertTrue((root / 'step_00002').exists())

    def test_wandb_train_eval_use_same_optimizer_axis(self):
        train = wandb_metrics({'step': 5, 'loss': .2, 'cos_layers': [.8, .9]}, [1, 15])
        ev = wandb_metrics({'step': 5, 'eval': True, 'kl_k3': .1}, [1, 15])
        self.assertEqual(train, {'optimizer_step': 5, 'train/loss': .2,
                                 'train/cos_layer_1': .8, 'train/cos_layer_15': .9})
        self.assertEqual(ev, {'optimizer_step': 5, 'eval/kl_k3': .1})

    def test_microbatch_padding_respects_budget(self):
        seqs = [{'ids': [0] * n} for n in [2, 5, 3, 5]]
        batches = microbatches(seqs, 10, 2)
        self.assertEqual(sum(map(len, batches)), 4)
        for batch in batches:
            self.assertLessEqual(max(len(s['ids']) for s in batch) * len(batch), 10)

    def test_overlong_sequence_rejected(self):
        with self.assertRaisesRegex(ValueError, 'micro-tokens'):
            microbatches([{'ids': [0] * 11}], 10)


if __name__ == '__main__':
    unittest.main()
