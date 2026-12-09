"""Allocation-only JIT, current-stream launches, caller-owned reusable buffers."""
import os
from pathlib import Path
import torch
from compression.reference import layout

_EXT = None


def build():
    global _EXT
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('CUDA build/use requires an allocation')
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        os.environ['TORCH_CUDA_ARCH_LIST'] = '7.5'
        os.environ.setdefault('MAX_JOBS', '4')
        _EXT = load_inline('paia_bfp8_v1', cpp_sources='''
#include <torch/extension.h>
void pack_into(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);
void unpack_into(torch::Tensor,torch::Tensor,torch::Tensor,int64_t);
void sum_into(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,bool);
''', cuda_sources=Path(__file__).with_name('codec.cu').read_text(),
            functions=['pack_into', 'unpack_into', 'sum_into'], extra_cuda_cflags=['-O3', '--ftz=false'], verbose=True)
    return _EXT


def buffers(n, block, world, device):
    shard, padded = layout(n, world, block)
    return (torch.empty(world*padded, dtype=torch.int8, device=device),
            torch.empty(world*padded//block, dtype=torch.int32, device=device),
            torch.empty(shard, dtype=torch.float32, device=device))


class ReduceScatter:
    """Standalone synchronous-on-current-stream operation; NOT an FSDP hook.

    Work.wait inserts NCCL completion dependencies on the current stream. Buffers
    stay owned by this instance; callers must finish prior work before reusing
    it on another stream. No async Work is exposed. No host readback in the path.
    """
    def __init__(self, n, block, device, group=None, average=False):
        import torch.distributed as dist
        self.group, self.average = group, average
        self.world = dist.get_world_size(group)
        self.n, self.block = n, block
        self.ext = build()
        self.q, self.e, self.out = buffers(n, block, self.world, device)
        self.rq, self.re = torch.empty_like(self.q), torch.empty_like(self.e)

    def pack(self, x):
        if x.numel() != self.n:
            raise ValueError('input length differs from allocated layout')
        self.ext.pack_into(x, self.q, self.e, self.block, self.world)

    def exchange(self):
        import torch.distributed as dist
        if not self.q.numel():
            return
        # NCCL supports int8 and int32; receive chunks are in SOURCE rank order.
        a = dist.all_to_all_single(self.rq, self.q, group=self.group, async_op=True)
        b = dist.all_to_all_single(self.re, self.e, group=self.group, async_op=True)
        a.wait()
        b.wait()

    def reduce(self):
        self.ext.sum_into(self.rq, self.re, self.out, self.block, self.world, self.average)

    def __call__(self, x):
        self.pack(x)
        self.exchange()
        self.reduce()
        return self.out
