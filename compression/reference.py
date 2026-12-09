"""CPU fp32 BFP8 oracle. Wire format: signed int8 values, one int32 power-of-two exponent per block."""
import math
import torch


def layout(n, world, block):
    if n < 0 or world < 1 or block not in (64, 256):
        raise ValueError('invalid layout')
    shard = (n + world - 1) // world
    padded = (shard + block - 1) // block * block
    return shard, padded


def pack(x, block=64, world=1):
    if x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != 1:
        raise ValueError('reference expects flat CPU fp32')
    shard, padded = layout(x.numel(), world, block)
    z = torch.zeros(world, padded, dtype=torch.float64)
    for r in range(world):
        part = x[r * shard:min((r + 1) * shard, x.numel())]
        z[r, :part.numel()] = part.double()
    z = z.reshape(-1, block)
    finite = torch.isfinite(z)
    maximum = torch.where(finite, z.abs(), 0).amax(1)
    _, power = torch.frexp(maximum)
    exponent = power - 7
    exponent += (torch.ldexp(torch.full_like(maximum, 127), exponent) < maximum).int()
    exponent[maximum == 0] = 0
    scaled = torch.ldexp(torch.where(finite, z, 0), -exponent[:, None])
    q = scaled.round().clamp(-127, 127).to(torch.int8)
    q[~finite] = -128  # poison survives transport and triggers scaler nonfinite checks
    return q.flatten(), exponent.to(torch.int32)


def unpack(q, exponent, block=64):
    if q.device.type != 'cpu' or exponent.device.type != 'cpu':
        raise ValueError('CPU oracle only')
    z = torch.ldexp(q.reshape(-1, block).double(), exponent[:, None])
    limit = torch.finfo(torch.float32).max
    z = z.clamp(-limit, limit).float()
    z[q.reshape(-1, block) == -128] = float('nan')
    return z.flatten()


def error(x, y):
    x, y = x.double(), y.double()
    delta = y - x
    norm = x.norm().item()
    ynorm = y.norm().item()
    return {'relative_l2': delta.norm().item() / max(norm, 1e-300),
            'max_abs': delta.abs().max().item() if delta.numel() else 0,
            'cosine': (x.dot(y).item() / (norm * ynorm)) if norm * ynorm else float(norm == ynorm),
            'norm_ratio': ynorm / norm if norm else float(ynorm == 0)}


def bound_ok(x, y, exponent, block):
    """Half a quantization step plus fp32 reconstruction rounding, even at extremes."""
    x, y = x.double(), y.double()
    step = torch.ldexp(torch.ones_like(exponent, dtype=torch.float64), exponent)
    bound = step.repeat_interleave(block) / 2 + x.abs() * 2**-23
    finite = torch.isfinite(x)
    return bool((torch.isfinite(y[finite]) & ((y[finite]-x[finite]).abs() <= bound[finite])).all()
                and torch.isnan(y[~finite]).all())
