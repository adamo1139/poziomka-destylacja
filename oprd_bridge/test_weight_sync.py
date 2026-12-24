"""CPU checks for bounded export, wire format, failure handling and MoE gradients."""
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard

from moe_fast import FusedExperts, split_fused_state_dict
from weight_sync import (ServingSync, checked, full_bf16, hf_views,
                         init_update_group, tensor_buckets, sync_model,
                         require_independent_nccl)


def distributed_worker(rank, init_file, port_file):
    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    mesh = init_device_mesh('cpu', (2,))
    # Uneven shard size, as with 128 experts / 6 training ranks.
    expected = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 17
    tensor = distribute_tensor(expected, mesh, [Shard(0)])
    full = full_bf16(tensor)
    torch.testing.assert_close(full, expected.bfloat16(), rtol=0, atol=0)
    if rank == 0:
        store = dist.TCPStore('127.0.0.1', 0, 2, True, timedelta(seconds=30), wait_for_workers=False)
        Path(port_file).write_text(str(store.port))
    dist.barrier()
    if rank == 1:
        store = dist.TCPStore('127.0.0.1', int(Path(port_file).read_text()), 2, False,
                              timedelta(seconds=30))
    # Uses a separate TCP store even under torchrun's environment.
    os.environ['TORCHELASTIC_USE_AGENT_STORE'] = 'True'
    group = init_update_group(store, 'oprd-test', backend='gloo', rank=rank)
    payload = full.clone() if rank == 0 else torch.zeros_like(full)
    dist.broadcast(payload, src=0, group=group)
    torch.testing.assert_close(payload, expected.bfloat16(), rtol=0, atol=0)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


def reference_mm(x, w, offs):
    ends, start, out = offs.tolist(), 0, []
    for e, end in enumerate(ends):
        out.append(x[start:end] @ w[e])
        start = end
    return torch.cat(out)


class SyncTests(unittest.TestCase):
    def test_device_bound_default_group_rejected_before_server_request(self):
        group = SimpleNamespace(bound_device_id=torch.device('cuda:0'))
        with patch('weight_sync.dist.is_initialized', return_value=True), \
             patch('torch.distributed.distributed_c10d._get_default_group', return_value=group), \
             patch('weight_sync.post_json') as post:
            with self.assertRaisesRegex(RuntimeError, 'ncclCommSplit'):
                ServingSync('http://localhost:30000')
            post.assert_not_called()
            group.bound_device_id = None
            require_independent_nccl()

    def test_startup_probe_sends_only_unchanged_norm(self):
        norm = torch.arange(8, dtype=torch.bfloat16)
        state = {'model.norm.weight': norm, 'model.layers.0.weight': torch.ones(4, 4)}
        sender = Mock()
        with patch('weight_sync.torch.cuda.synchronize'):
            sync_model(SimpleNamespace(state_dict=lambda: state), sender, lambda fn: fn(),
                       names=['model.norm.weight'])
        sender.send.assert_called_once()
        self.assertEqual(sender.send.call_args.args[0], 'model.norm.weight')
        torch.testing.assert_close(sender.send.call_args.args[1], norm, rtol=0, atol=0)
        sender.finish.assert_called_once_with()

    def test_checkpoint_remains_loadable_with_original_expert_names(self):
        from safetensors.torch import load_file
        from train import export_hf
        state = {'model.layers.1.mlp.fused_experts.gate_up': torch.arange(240.).reshape(5, 8, 6),
                 'model.layers.1.mlp.fused_experts.down': torch.arange(120.).reshape(5, 6, 4),
                 'model.layers.1.mlp.gate.weight': torch.tensor([[1.000123, .1234567]])}
        with tempfile.TemporaryDirectory() as root:
            src, dst = Path(root) / 'src', Path(root) / 'out'
            src.mkdir()
            (src / 'config.json').write_text('{}')
            with patch('train.dist.get_rank', return_value=0):
                export_hf(SimpleNamespace(state_dict=lambda: state), dst, src)
            saved = load_file(dst / 'model.safetensors')
            expected = split_fused_state_dict(state)
            self.assertEqual(set(saved), set(expected))
            for name in expected:
                target = expected[name].float() if '.mlp.gate.' in name else expected[name].bfloat16()
                torch.testing.assert_close(saved[name], target, rtol=0, atol=0)
            self.assertTrue((dst / 'config.json').is_file())

    def test_sharded_bf16_gather_and_independent_group(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(distributed_worker, args=(root + '/init', root + '/port'), nprocs=2, join=True)

    def test_hf_layout_and_bucket_roundtrip(self):
        state = {'model.layers.1.mlp.fused_experts.gate_up': torch.arange(240.).reshape(5, 8, 6),
                 'model.layers.1.mlp.fused_experts.down': torch.arange(120.).reshape(5, 6, 4),
                 'model.norm.weight': torch.ones(6)}
        expected = split_fused_state_dict(state)
        actual = {}
        for name, value in state.items():
            for bucket in tensor_buckets(hf_views(name, value), 200):
                size = sum(t.numel() * t.element_size() for _, t in bucket)
                self.assertLessEqual(size, 200)
                flat = torch.cat([t.reshape(-1) for _, t in bucket])
                offset = 0
                for key, t in bucket:
                    actual[key] = flat[offset:offset + t.numel()].reshape(t.shape)
                    offset += t.numel()
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_sender_wire_format_and_failure(self):
        sender = ServingSync.__new__(ServingSync)
        sender.url, sender.group_name, sender.max_bytes = 'http://localhost:1', 'test', 200
        sender.group = object()
        sender.pool = ThreadPoolExecutor(max_workers=1)
        requests, tensors = [], []
        def fake_post(url, data):
            requests.append(data)
            return {'success': True}
        try:
            value = torch.arange(240.).reshape(5, 8, 6)
            with patch('weight_sync.post_json', side_effect=fake_post), \
                 patch('weight_sync.dist.broadcast', side_effect=lambda t, **kw: tensors.append(t.clone())), \
                 patch('weight_sync.torch.cuda.synchronize'):
                sender.send('model.layers.1.mlp.fused_experts.gate_up', value)
            self.assertEqual(len(requests), len(tensors))
            reconstructed = {}
            for req, flat in zip(requests, tensors):
                self.assertEqual(flat.dtype, torch.uint8)
                self.assertEqual(req['load_format'], 'flattened_bucket')
                self.assertFalse(req['flush_cache'])
                start = 0
                for name, shape, dtype in zip(req['names'], req['shapes'], req['dtypes']):
                    dtype = getattr(torch, dtype)
                    n = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                    reconstructed[name] = flat[start:start+n].view(dtype).reshape(shape)
                    start += n
                self.assertEqual(start, flat.numel())
            for name, value in hf_views('model.layers.1.mlp.fused_experts.gate_up', value):
                torch.testing.assert_close(reconstructed[name], value)
            with self.assertRaisesRegex(RuntimeError, 'do not generate'):
                checked({'success': False, 'message': 'partial update'})
        finally:
            sender.pool.shutdown()

    def test_chunked_moe_forward_and_all_gradients(self):
        torch.manual_seed(12)
        experts = torch.nn.ModuleList()
        for _ in range(4):
            e = torch.nn.Module()
            e.gate_proj = torch.nn.Linear(8, 5, bias=False)
            e.up_proj = torch.nn.Linear(8, 5, bias=False)
            e.down_proj = torch.nn.Linear(5, 8, bias=False)
            e.act_fn = torch.nn.functional.silu
            experts.append(e)
        base = FusedExperts(experts)
        chunked = copy.deepcopy(base)
        chunked.chunk_tokens = 3
        x = torch.randn(13, 8, requires_grad=True)
        xx = x.detach().clone().requires_grad_()
        idx = torch.randint(0, 4, (13, 2))
        weights = torch.randn(13, 2).softmax(-1).requires_grad_()
        ww = weights.detach().clone().requires_grad_()
        # CUDA histc accepts int input; CPU torch 2.9 needs float input.
        histc = torch.histc
        with patch('moe_fast._grouped_mm', side_effect=reference_mm), \
             patch('moe_fast.torch.histc', side_effect=lambda x, **kw: histc(x.float(), **kw)):
            a, b = base(x, idx, weights), chunked(xx, idx, ww)
            a.square().sum().backward()
            b.square().sum().backward()
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(x.grad, xx.grad)
        torch.testing.assert_close(weights.grad, ww.grad)
        for p, q in zip(base.parameters(), chunked.parameters()):
            torch.testing.assert_close(p.grad, q.grad)

        # Match the actual nesting: HF checkpoints the whole decoder layer.
        from torch.utils.checkpoint import checkpoint
        chunked.zero_grad(set_to_none=True)
        xx.grad = ww.grad = None
        with patch('moe_fast._grouped_mm', side_effect=reference_mm), \
             patch('moe_fast.torch.histc', side_effect=lambda x, **kw: histc(x.float(), **kw)):
            nested = checkpoint(chunked, xx, idx, ww, use_reentrant=False)
            nested.square().sum().backward()
        torch.testing.assert_close(a, nested)
        torch.testing.assert_close(x.grad, xx.grad)
        torch.testing.assert_close(weights.grad, ww.grad)
        for p, q in zip(base.parameters(), chunked.parameters()):
            torch.testing.assert_close(p.grad, q.grad)

        # Count tensors retained for backward, excluding shared parameter storage.
        def retained(checkpoint_chunks):
            chunked.checkpoint_chunks = checkpoint_chunks
            parameters = {p.untyped_storage().data_ptr() for p in chunked.parameters()}
            saved = {}
            def pack(t):
                storage = t.untyped_storage()
                if storage.data_ptr() not in parameters:
                    saved[storage.data_ptr()] = storage.nbytes()
                return t
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), \
                 patch('moe_fast._grouped_mm', side_effect=reference_mm), \
                 patch('moe_fast.torch.histc', side_effect=lambda x, **kw: histc(x.float(), **kw)):
                output = chunked(xx, idx, ww)
            return sum(saved.values())
        self.assertLess(retained(True), retained(False) / 2)


if __name__ == '__main__':
    unittest.main()
