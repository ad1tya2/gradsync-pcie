"""Per-phase NCCL CTA budget DDP comm hook.

High NCCL min_ctas (4) speeds up 350M where communication is exposed on the critical path, but hurts 124M where
communication is hidden under backward compute (extra CTAs steal SMs from backward GEMMs). Since NCCL configures
min_ctas/max_ctas per communicator (process group), this hook creates two process groups via dist.new_group():
  - pg_early: used for buckets reduced while backward compute is running (default CTAs or a small budget)
  - pg_late : used for the last `late_buckets` buckets reduced at the end of backward (e.g. min_ctas=4 or 8)

Bucket routing:
  DDP reduces parameters in reverse layer order and assigns bucket.index() = 0, 1, ..., N-1 in reduction order,
  marking the final bucket of each backward pass with bucket.is_last() == True. When bucket.is_last() fires, the
  hook records n_buckets = bucket.index() + 1 (learning N on the first iteration and updating it if DDP's bucket
  rebuild after iteration 1 changes N). A bucket is routed to pg_late iff:
      late_buckets > 0 and n_buckets is not None and bucket.index() >= n_buckets - late_buckets
  (Because bucket.is_last() updates n_buckets before the check, the final bucket is routed to pg_late even on the
  very first iteration whenever late_buckets >= 1.)

Plug-in usage with train/train.py:
    --hook train.phase_hooks:fp16 --hook-arg late_buckets=2 --hook-arg early_ctas=default --hook-arg late_ctas=4,32
    --hook train.phase_hooks:fp32 --hook-arg late_buckets=1 --hook-arg late_ctas=4,32
"""
import inspect

import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

from train.train import nccl_options

DTYPES = ("fp16", "fp32")


def _opt_int(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("", "none", "default"):
        return None
    return int(x)


def parse_ctas(val):
    """Parse a CTA spec into a (min_ctas, max_ctas) tuple of Optional[int]."""
    if val is None:
        return (None, None)
    if isinstance(val, (tuple, list)):
        if len(val) == 0:
            return (None, None)
        if len(val) == 1:
            return (_opt_int(val[0]), None)
        if len(val) == 2:
            return (_opt_int(val[0]), _opt_int(val[1]))
        raise ValueError(f"phase_hooks: expected (min, max) CTA tuple, got {val!r}")
    if isinstance(val, int):
        return (val, None)
    s = str(val).strip()
    if s.lower() in ("", "none", "default"):
        return (None, None)
    sep = "," if "," in s else (":" if ":" in s else None)
    if sep is not None:
        a, b = s.split(sep, 1)
        return (_opt_int(a), _opt_int(b))
    return (_opt_int(s), None)


def _normalize_ctas(ctas):
    min_c, max_c = parse_ctas(ctas)
    if min_c is not None and max_c is None:
        max_c = max(32, min_c)
    return (min_c, max_c)


def _make_group(base_pg, ctas):
    """Create a process group via dist.new_group; apply ProcessGroupNCCL.Options only when backend is nccl."""
    min_c, max_c = _normalize_ctas(ctas)
    pg = base_pg if base_pg is not None else dist.group.WORLD
    backend = dist.get_backend(pg)
    kw = {}
    if base_pg is not None and base_pg is not dist.group.WORLD:
        kw["ranks"] = dist.get_process_group_ranks(base_pg)
    if backend == "nccl":
        opts = nccl_options(max_ctas=max_c, min_ctas=min_c)
        if opts is not None:
            name = "pg_options" if "pg_options" in inspect.signature(dist.new_group).parameters else "backend_options"
            kw[name] = opts
    return dist.new_group(**kw)


class PhaseState:
    """State for phase_comm_hook holding the early and late process groups and bucket-count tracking."""

    def __init__(self, process_group=None, late_buckets=1, early_ctas=(None, None), late_ctas=(4, 32), dtype="fp16"):
        if dtype not in DTYPES:
            raise ValueError(f"phase_hooks: dtype {dtype!r} not in {DTYPES}")
        late_buckets = int(late_buckets)
        if late_buckets < 0:
            raise ValueError(f"phase_hooks: late_buckets must be >= 0, got {late_buckets}")
        self.base_pg = process_group if process_group is not None else dist.group.WORLD
        self.late_buckets = late_buckets
        self.early_ctas = _normalize_ctas(early_ctas)
        self.late_ctas = _normalize_ctas(late_ctas)
        self.dtype = dtype
        self.pg_early = _make_group(self.base_pg, self.early_ctas)
        self.pg_late = _make_group(self.base_pg, self.late_ctas)
        self._inner_hook = default_hooks.fp16_compress_hook if dtype == "fp16" else default_hooks.allreduce_hook
        self.n_buckets = None
        self._step_closed = True
        self.last_step_routes = []
        self.counts = {"early": 0, "late": 0, "steps": 0}

    def is_late_bucket(self, idx, is_last=False):
        if is_last:
            self.n_buckets = idx + 1
        elif self.n_buckets is not None and idx + 1 >= self.n_buckets:
            self.n_buckets = None
        return (
            self.late_buckets > 0
            and self.n_buckets is not None
            and idx >= self.n_buckets - self.late_buckets
        )

    def select_group(self, bucket):
        if self._step_closed:
            self.last_step_routes = []
            self._step_closed = False
        idx = bucket.index()
        is_last = bucket.is_last()
        late = self.is_late_bucket(idx, is_last=is_last)
        tag = "late" if late else "early"
        self.last_step_routes.append((idx, tag))
        self.counts[tag] += 1
        if is_last:
            self.counts["steps"] += 1
            self._step_closed = True
        return self.pg_late if late else self.pg_early


def phase_comm_hook(state: PhaseState, bucket: dist.GradBucket):
    """DDP comm hook: route bucket to state.pg_early or state.pg_late and run fp16_compress or fp32 all-reduce."""
    pg = state.select_group(bucket)
    return state._inner_hook(pg, bucket)


def parse_kv(kv, default_dtype="fp16"):
    out = {"late_buckets": 1, "early_ctas": (None, None), "late_ctas": (4, 32), "dtype": default_dtype}
    if not kv:
        return out
    early_min, early_max = None, None
    late_min, late_max = None, None
    for k, v in kv.items():
        if k == "late_buckets":
            out["late_buckets"] = int(v)
        elif k == "early_ctas":
            out["early_ctas"] = parse_ctas(v)
        elif k == "late_ctas":
            out["late_ctas"] = parse_ctas(v)
        elif k == "early_min_ctas":
            early_min = _opt_int(v)
        elif k == "early_max_ctas":
            early_max = _opt_int(v)
        elif k == "late_min_ctas":
            late_min = _opt_int(v)
        elif k == "late_max_ctas":
            late_max = _opt_int(v)
        elif k == "dtype":
            out["dtype"] = str(v)
        else:
            raise ValueError(f"phase_hooks: unknown option {k!r}")
    if early_min is not None or early_max is not None:
        ec = out["early_ctas"]
        out["early_ctas"] = (early_min if early_min is not None else ec[0],
                             early_max if early_max is not None else ec[1])
    if late_min is not None or late_max is not None:
        lc = out["late_ctas"]
        out["late_ctas"] = (late_min if late_min is not None else lc[0],
                            late_max if late_max is not None else lc[1])
    return out


def make_phase_hook(process_group=None, args=None, default_dtype="fp16", **overrides):
    kv = getattr(args, "hook_kv", None) or {}
    cfg = parse_kv(kv, default_dtype=default_dtype)
    cfg.update(overrides)
    state = PhaseState(process_group, **cfg)
    return state, phase_comm_hook


def fp16(process_group, args=None, **overrides):
    """train.py --hook train.phase_hooks:fp16 entry point (fp16_compress per bucket on early/late group)."""
    return make_phase_hook(process_group, args, default_dtype="fp16", **overrides)


def fp32(process_group, args=None, **overrides):
    """train.py --hook train.phase_hooks:fp32 entry point (fp32 all-reduce per bucket on early/late group)."""
    return make_phase_hook(process_group, args, default_dtype="fp32", **overrides)


def phase(process_group, args=None, **overrides):
    """Alias for fp16 (or dtype overridden via --hook-arg dtype=fp32)."""
    return make_phase_hook(process_group, args, default_dtype="fp16", **overrides)
