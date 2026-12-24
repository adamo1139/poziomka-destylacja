"""Bounded BF16 weight streaming: FSDP -> rank 0 -> SGLang, no disk.

Only rank 0 joins the two-process serving group. The training ranks use Gloo
for acknowledgements, so they never start another NCCL collective while rank 0
is broadcasting to the server. No generation runs during a partial update.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import inspect
import json
import time
import urllib.request
import uuid

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def post_json(url, payload, timeout=180):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def checked(result):
    if not result.get("success"):
        raise RuntimeError(f"SGLang weight update failed; do not generate: {result}")
    return result


def require_independent_nccl():
    # c10d's helper inherits split_from from a device-bound default group, even
    # with a separate TCPStore and an empty global_ranks list. Only trainer rank
    # 0 joins this group; the other FSDP ranks cannot participate in CommSplit.
    from torch.distributed.distributed_c10d import _get_default_group
    if dist.is_initialized() and _get_default_group().bound_device_id is not None:
        raise RuntimeError(
            "Weight sync requires a default NCCL group created WITHOUT device_id; "
            "set CUDA device first and initialize NCCL with the all_reduce probe. "
            "Otherwise ncclCommSplit waits for FSDP ranks outside the serving group."
        )


def init_update_group(store, group_name, backend="nccl", rank=0, world_size=2):
    if backend == "nccl":
        require_independent_nccl()
    # Same store protocol as SGLang's init_custom_process_group. An explicit
    # TCPStore avoids torchrun's TORCHELASTIC_USE_AGENT_STORE rendezvous override.
    # Inspect the keyword rather than comparing version strings (2.14 < 2.6).
    from torch.distributed.distributed_c10d import (
        Backend, PrefixStore, _new_process_group_helper, _world,
    )
    option = ("backend_options" if "backend_options" in
              inspect.signature(_new_process_group_helper).parameters else "pg_options")
    pg, _ = _new_process_group_helper(
        world_size, rank, [], Backend(backend), PrefixStore(group_name, store),
        group_name=group_name, timeout=timedelta(seconds=180), **{option: None},
    )
    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    return pg


def full_bf16(tensor):
    """All ranks call. Cast local shards BEFORE gathering, not the full FP32 model."""
    tensor = tensor.detach()
    if tensor.is_floating_point():
        tensor = tensor.to(torch.bfloat16)
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def checkpoint_tensor(name, tensor):
    """HF export: routers FP32, other floating-point tensors BF16."""
    if ".mlp.gate." not in name:
        return full_bf16(tensor)
    tensor = tensor.detach().float()
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def hf_views(name, value):
    """Views, not copies, of the original HF parameters (including all experts)."""
    if name.endswith(".fused_experts.gate_up"):
        base = name.removesuffix(".fused_experts.gate_up")
        inter = value.shape[1] // 2
        for e in range(value.shape[0]):
            yield f"{base}.experts.{e}.gate_proj.weight", value[e, :inter]
            yield f"{base}.experts.{e}.up_proj.weight", value[e, inter:]
    elif name.endswith(".fused_experts.down"):
        base = name.removesuffix(".fused_experts.down")
        for e in range(value.shape[0]):
            yield f"{base}.experts.{e}.down_proj.weight", value[e]
    else:
        yield name, value


def tensor_buckets(named_tensors, max_bytes):
    """Bound receiver scratch memory; one indivisible HF tensor may exceed limit."""
    bucket, size, dtype = [], 0, None
    for name, value in named_tensors:
        nbytes = value.numel() * value.element_size()
        if bucket and (size + nbytes > max_bytes or value.dtype != dtype):
            yield bucket
            bucket, size = [], 0
        bucket.append((name, value))
        size += nbytes
        dtype = value.dtype
    if bucket:
        yield bucket


class ServingSync:
    """Rank-0 sender; SGLang TP=1 on a separate GPU, using native distributed API."""
    def __init__(self, url, bucket_mb=64, port=0):
        # Reject the unsafe configuration before starting the server rendezvous.
        require_independent_nccl()
        self.url = url.rstrip("/")
        self.max_bytes = bucket_mb * 1024**2
        self.group_name = "oprd_" + uuid.uuid4().hex
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.store = dist.TCPStore("127.0.0.1", port, 2, True,
                                   timedelta(seconds=180), wait_for_workers=False)
        pending = self.pool.submit(post_json, self.url + "/init_weights_update_group", {
            "master_address": "127.0.0.1", "master_port": self.store.port,
            "rank_offset": 1, "world_size": 2, "group_name": self.group_name,
            "backend": "nccl",
        })
        self.group = init_update_group(self.store, self.group_name)
        checked(pending.result(timeout=180))

    def send(self, name, full):
        for bucket in tensor_buckets(hf_views(name, full), self.max_bytes):
            # SGLang flattened_bucket reconstructs tensors in this exact order.
            flat = torch.cat([value.reshape(-1).view(torch.uint8) for _, value in bucket])
            pending = self.pool.submit(post_json, self.url + "/update_weights_from_distributed", {
                "names": [name for name, _ in bucket],
                "dtypes": [str(value.dtype).removeprefix("torch.") for _, value in bucket],
                "shapes": [list(value.shape) for _, value in bucket],
                "group_name": self.group_name, "load_format": "flattened_bucket",
                "flush_cache": False,
            })
            dist.broadcast(flat, src=0, group=self.group)
            torch.cuda.synchronize()
            checked(pending.result(timeout=180))
            del flat

    def finish(self):
        # All weights must be installed before invalidating KV and generating.
        # This endpoint returns plain text; failure is an HTTP error.
        with urllib.request.urlopen(self.url + "/flush_cache", timeout=180) as response:
            if response.status != 200:
                raise RuntimeError(f"SGLang KV flush failed: HTTP {response.status}")
            response.read()

    def close(self):
        pending = self.pool.submit(post_json, self.url + "/destroy_weights_update_group",
                                   {"group_name": self.group_name})
        dist.destroy_process_group(self.group)
        checked(pending.result(timeout=180))
        self.pool.shutdown(wait=True)


@torch.no_grad()
def sync_model(model, sender, rank0_call, names=None):
    gather_time, send_time, nbytes = 0.0, 0.0, 0
    state = model.state_dict()
    if names is not None:
        state = {name: state[name] for name in names}
    for name, tensor in state.items():
        start = time.perf_counter()
        full = full_bf16(tensor)
        torch.cuda.synchronize()
        gather_time += time.perf_counter() - start
        start = time.perf_counter()
        rank0_call(lambda: sender.send(name, full))
        send_time += time.perf_counter() - start
        nbytes += full.numel() * full.element_size()
        del full
    rank0_call(sender.finish if sender is not None else lambda: None)
    return {"t_sync_gather": gather_time, "t_sync_send": send_time,
            "sync_gib": nbytes / 1024**3}
