"""Standard DDP comm hooks as plug-ins for train.py (--hook train.baseline_hooks:<name>): baselines any new
route or scheduler must beat. Factories follow train.py's contract: factory(process_group, args) -> (state, hook)."""
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks


def fp16(process_group, args):
    """Cast each bucket to fp16, all-reduce, cast back: half the bytes of the fp32 all-reduce."""
    return process_group, default_hooks.fp16_compress_hook
