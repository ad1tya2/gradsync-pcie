"""Read-only snapshots OUTSIDE the timed region; no new CUDA synchronization."""
import os
import resource
import time


def snapshot(device):
    import torch
    usage = resource.getrusage(resource.RUSAGE_SELF)
    stats = torch.cuda.memory_stats(device) if device.type == 'cuda' else {}
    keys = ('num_alloc_retries', 'num_ooms', 'allocated_bytes.all.current',
            'allocated_bytes.all.peak', 'reserved_bytes.all.current', 'reserved_bytes.all.peak')
    return {'unix': time.time(), 'monotonic': time.monotonic(), 'pid': os.getpid(),
            'affinity': sorted(os.sched_getaffinity(0)),
            'cpu_user_seconds': usage.ru_utime, 'cpu_system_seconds': usage.ru_stime,
            'voluntary_context_switches': usage.ru_nvcsw, 'involuntary_context_switches': usage.ru_nivcsw,
            'allocator': {k: stats.get(k) for k in keys}}
