"""Shared pinned host memory and cross-rank ordering for the multi-process (one process per GPU) benchmarks.

Pieces:
  - SharedHostBuffer: one /dev/shm file mapped by every rank, laid out as `world` equal regions (one per rank),
    optionally cudaHostRegister'ed (Portable|Mapped) in each rank so copy engines and zero-copy kernels can use it.
  - Flags: int64 sequence numbers in shared memory, for "rank j has done/enqueued step k of iteration seq".
  - CrossRankEvents: interprocess CUDA events (handles exchanged once over gloo) + Flags, so a consumer stream can
    wait on a producer stream in another process.
  - numa_bind(): bind this rank's CPU threads to its GPU's socket, inside the job's allowed CPU set.

Why both events and flags: cudaStreamWaitEvent on an IPC-opened event waits for whatever record was the most recent
one *at the time of the host call*. If the consumer enqueues its wait before the producer has called record(), it
waits on the previous (finished) record and reads stale data. The producer therefore posts flag[rank, k] = seq right
after record(), and the consumer spins (host side, timeout -> error) on the flag before enqueueing the wait.
The GPU-side dependency stays a pure event wait; the spin only orders the two host calls.

NUMA: cudaHostRegister faults every page in, so placement is decided before registration:
  creator ftruncates (no touch) -> each rank binds and zero-fills its own region ('local') or rank 0 fills
  everything ('default') -> barrier -> every rank registers. numa_report() reads /proc/self/numa_maps as proof.
The file is unlinked as soon as every rank has mapped it, so a crashed job leaks nothing in /dev/shm.
"""
import mmap
import os
import time
import uuid

import torch
import torch.distributed as dist

CUDA_HOST_REGISTER_PORTABLE = 0x01
CUDA_HOST_REGISTER_MAPPED = 0x02
SHM_DIR = "/dev/shm"


# ---------------------------------------------------------------- NUMA / CPU affinity (numactl not assumed)

def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def parse_cpulist(s):
    """'0-9,20-29' -> {0..9, 20..29}."""
    out = set()
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def gpu_numa_node(device):
    """NUMA node of a CUDA device from sysfs, or None if unknown (WSL, missing torch props, numa_node=-1)."""
    p = torch.cuda.get_device_properties(device)
    if not all(hasattr(p, a) for a in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
        return None
    bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    n = _read(f"/sys/bus/pci/devices/{bdf}/numa_node")
    return int(n) if n is not None and int(n) >= 0 else None


def node_cpus(node):
    return parse_cpulist(_read(f"/sys/devices/system/node/node{node}/cpulist"))


def core_of(cpu):
    """Lowest CPU id among cpu's hyperthread siblings (sysfs), i.e. a physical-core key; cpu itself if unknown."""
    s = parse_cpulist(_read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
    return min(s) if s else cpu


def split_share(cpus, k, i, core=core_of):
    """The i-th of k disjoint near-equal shares of a CPU set, used when k ranks share one socket.
    Hyperthread siblings are kept together, so ranks get different physical cores (with 4 cores + their 4
    siblings per socket, a plain sorted split gave one rank the 4 cores and the other their 4 siblings)."""
    cpus = sorted(cpus, key=lambda c: (core(c), c))
    q, r = divmod(len(cpus), k)
    lo = i * q + min(i, r)
    return set(cpus[lo:lo + q + (1 if i < r else 0)])


def numa_bind(rank, world, device, group):
    """Bind this process to its share of (its GPU's socket CPUs ∩ the job's allowed CPUs).

    Ranks whose GPUs sit on the same socket get disjoint shares. Returns a dict for the result JSON.
    Must run before torch spawns its CPU thread pool (threads inherit the mask when created).
    """
    allowed = os.sched_getaffinity(0)
    node = gpu_numa_node(device)
    nodes = [None] * world
    dist.all_gather_object(nodes, node, group=group)
    info = {"gpu_numa_node": node, "allowed_cpus": len(allowed), "allowed_cpus_per_node": allowed_cpus_per_node(allowed),
            "bound": False}
    if node is None:
        info["warning"] = "GPU NUMA node unknown; not binding"
        return info
    mine = node_cpus(node) & allowed
    peers = [r for r in range(world) if nodes[r] == node]
    share = split_share(mine, len(peers), peers.index(rank)) if mine else set()
    if not share:
        # -c 16 once landed on socket 0 only, so 'local' silently put every rank's pages on node 0
        info["warning"] = f"no allowed CPUs on node {node}; not binding (numa=local cannot be honoured)"
        print(f"[hostmem] WARNING rank {rank}: {info['warning']}; allowed per node {info['allowed_cpus_per_node']}",
              flush=True)
        return info
    os.sched_setaffinity(0, share)
    torch.set_num_threads(len(share))  # torch sized its pool from the unbound mask; don't oversubscribe the share
    info.update(bound=True, cpus=sorted(share))
    return info


def allowed_cpus_per_node(allowed=None):
    """{'N0': k, 'N1': m}: how many of this process's allowed CPUs sit on each NUMA node."""
    allowed = allowed if allowed is not None else os.sched_getaffinity(0)
    out = {}
    for d in sorted(os.listdir("/sys/devices/system/node")) if os.path.isdir("/sys/devices/system/node") else []:
        if d.startswith("node") and d[4:].isdigit():
            out[f"N{d[4:]}"] = len(node_cpus(int(d[4:])) & allowed)
    return out


def page_nodes(addr, nbytes, samples=256):
    """{'N0': pages, ...} for up to `samples` evenly spaced pages of [addr, addr+nbytes), from the move_pages(2)
    syscall in query mode (nodes=NULL). Exact per address range, unlike numa_maps (whole mapping). Pages not yet
    faulted in count as 'absent'. None where unsupported (non-x86_64, no syscall)."""
    import ctypes
    import platform
    if platform.machine() != "x86_64" or nbytes <= 0:
        return None
    page = mmap.PAGESIZE
    npages = -(-nbytes // page)
    step = max(1, npages // samples)
    addrs = [addr - addr % page + i * page for i in range(0, npages, step)]
    arr = (ctypes.c_void_p * len(addrs))(*addrs)
    status = (ctypes.c_int * len(addrs))()
    libc = ctypes.CDLL(None, use_errno=True)
    SYS_move_pages = 279  # x86_64
    if libc.syscall(SYS_move_pages, 0, len(addrs), arr, None, status, 0) != 0:
        return None
    out = {}
    for s in status:
        k = f"N{s}" if s >= 0 else ("absent" if s == -2 else f"err{-s}")  # -ENOENT: page not present
        out[k] = out.get(k, 0) + 1
    return out


def numa_report(path_substr):
    """Pages per NUMA node of the mapping whose file name contains path_substr, from /proc/self/numa_maps."""
    txt = _read("/proc/self/numa_maps") or ""
    out = {}
    for line in txt.splitlines():
        if path_substr in line:
            for tok in line.split():
                if tok.startswith("N") and "=" in tok and tok[1:tok.index("=")].isdigit():
                    k, v = tok.split("=")
                    out[k] = out.get(k, 0) + int(v)
    return out


# ---------------------------------------------------------------- registration

def _rc(rc):
    return int(getattr(rc, "value", rc))  # torch.cuda.cudart() returns a pybind cudaError enum


def host_register(ptr, nbytes, what="buffer"):
    """cudaHostRegister(Portable|Mapped) in this process; returns the device pointer of the mapping.
    Needs a current CUDA device (torch.cuda.set_device) and a page-aligned ptr."""
    rc = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED)
    if _rc(rc) != 0:
        raise RuntimeError(f"cudaHostRegister({what}, {nbytes} B) failed: {rc} "
                           "(check ulimit -l and the job's --mem: /dev/shm counts against the cgroup)")
    from bench.kernels import ext  # the device-pointer query is not exposed by torch.cuda.cudart()
    dev_ptr = ext().host_device_ptr(ptr)
    if dev_ptr != ptr:
        # UVA should make them equal on 64-bit Linux; kernels use dev_ptr anyway, so only note it
        print(f"[hostmem] note: device ptr {dev_ptr:#x} != host ptr {ptr:#x} for {what}", flush=True)
    return dev_ptr


def host_unregister(ptr):
    torch.cuda.synchronize()
    rc = torch.cuda.cudart().cudaHostUnregister(ptr)
    if _rc(rc) != 0:
        print(f"[hostmem] warning: cudaHostUnregister({ptr:#x}) returned {rc}", flush=True)


# ---------------------------------------------------------------- shared host buffers

def shm_name(tag, group):
    """Same unique /dev/shm name on every rank (rank 0 picks it). Includes SLURM_JOB_ID for cleanup by the sbatch."""
    name = [f"paia_{os.environ.get('SLURM_JOB_ID', 'nojob')}_{tag}_{uuid.uuid4().hex[:8]}"]
    dist.broadcast_object_list(name, src=0, group=group)
    return name[0]


class SharedHostBuffer:
    """`world` regions of `region_bytes` each, in one shared mapping visible to all ranks.

    numa: 'local'  -> each rank first-touches its own region (call numa_bind() before, so pages land on its socket)
          'default'-> rank 0 first-touches the whole buffer, with whatever affinity it has
    register: cudaHostRegister(Portable|Mapped) in this rank (needs torch.cuda.set_device first).
    """

    def __init__(self, tag, region_bytes, rank, world, group, numa="local", register=True):
        assert numa in ("local", "default"), numa
        page = mmap.PAGESIZE
        self.region_bytes = -(-region_bytes // page) * page  # page-align regions so first-touch is per region
        self.nbytes = self.region_bytes * world
        self.rank, self.world, self.group = rank, world, group
        self.name = shm_name(tag, group)
        self.path = os.path.join(SHM_DIR, self.name)
        self.registered = False
        if rank == 0:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.ftruncate(fd, self.nbytes)  # sparse: no pages allocated yet
            os.close(fd)
        dist.barrier(group=group)
        fd = os.open(self.path, os.O_RDWR)
        self._mm = mmap.mmap(fd, self.nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        self.bytes = torch.frombuffer(self._mm, dtype=torch.uint8)  # CPU view of the whole mapping
        self.ptr = self.bytes.data_ptr()
        dist.barrier(group=group)
        if rank == 0:
            os.unlink(self.path)  # everyone has it mapped; nothing to leak if we crash from here on
        # first touch decides NUMA placement (tmpfs allocates on the faulting CPU's node)
        if numa == "local":
            self.region(rank).zero_()
        elif rank == 0:
            self.bytes.zero_()
        dist.barrier(group=group)
        self.numa_pages = numa_report(self.name)
        self.dev_ptr = None
        if register:
            self._register()
        dist.barrier(group=group)

    def _register(self):
        self.dev_ptr = host_register(self.ptr, self.nbytes, self.name)
        self.registered = True

    def region(self, r, dtype=torch.uint8, numel=None):
        """CPU tensor view of region r (first `numel` elements of `dtype`)."""
        lo = r * self.region_bytes
        v = self.bytes[lo:lo + self.region_bytes].view(dtype)
        return v if numel is None else v[:numel]

    def region_nodes(self, r=None):
        """Page placement of region r (default: this rank's), see page_nodes()."""
        r = self.rank if r is None else r
        return page_nodes(self.ptr + r * self.region_bytes, self.region_bytes)

    def region_ptr(self, r, offset_bytes=0):
        """Device-usable address of region r (+offset): what memcpy and zero-copy kernels get."""
        return (self.dev_ptr if self.dev_ptr is not None else self.ptr) + r * self.region_bytes + offset_bytes

    def info(self):
        return {"name": self.name, "nbytes": self.nbytes, "registered": self.registered,
                "dev_ptr_equals_host_ptr": self.dev_ptr == self.ptr if self.dev_ptr is not None else None,
                "numa_pages_after_first_touch": self.numa_pages}

    def close(self):
        if self.registered:
            host_unregister(self.ptr)
            self.registered = False
        self.bytes = None
        try:
            self._mm.close()
        except (BufferError, ValueError):
            pass  # a view is still alive somewhere; the mapping goes away with the process


class Flags:
    """world x n int64 sequence counters in shared memory. post() by the owner rank, wait() by anyone."""

    def __init__(self, tag, n, rank, world, group):
        self.n = n
        self.buf = SharedHostBuffer(tag, n * 8, rank, world, group, numa="default", register=False)
        self.v = [memoryview(self.buf._mm)[r * self.buf.region_bytes:r * self.buf.region_bytes + n * 8].cast("q")
                  for r in range(world)]
        self.rank = rank

    def post(self, k, seq):
        self.v[self.rank][k] = seq

    def wait(self, r, k, seq, timeout=60.0, spin=None):
        """Spin until flag[r][k] >= seq. `spin` (optional) is called once per iteration: the caller's progress
        engine (e.g. posting its own flags as its copies finish). Do not rely on another Python thread for
        progress while this spins: the spinning thread holds the GIL and hands it over only every
        sys.getswitchinterval() (5 ms), which gave cpu_reduce_pipe_* a ~25 ms floor."""
        v = self.v[r]
        if spin is not None:
            spin()
        if v[k] >= seq:
            return
        t0 = time.monotonic()
        while v[k] < seq:
            if spin is not None:
                spin()
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"rank {self.rank}: flag[{r}][{k}] = {v[k]} never reached {seq} in {timeout}s")

    def close(self):
        self.v = None
        self.buf.close()


class CrossRankEvents:
    """n interprocess CUDA events per rank, opened by every other rank, ordered with Flags (see module doc)."""

    def __init__(self, tag, n, rank, world, group, device):
        self.rank, self.world, self.n = rank, world, n
        self.own = [torch.cuda.Event(interprocess=True) for _ in range(n)]
        handles = [None] * world
        dist.all_gather_object(handles, [e.ipc_handle() for e in self.own], group=group)
        self.peer = [None if r == rank else [torch.cuda.Event.from_ipc_handle(device, h) for h in handles[r]]
                     for r in range(world)]
        self.flags = Flags(tag + "_flags", n, rank, world, group)

    def record(self, k, stream, seq):
        """Producer: event k completes when `stream` reaches this point of iteration seq."""
        self.own[k].record(stream)
        self.flags.post(k, seq)

    def wait(self, r, k, stream, seq):
        """Consumer: `stream` waits for rank r's event k of iteration seq (host spin until it is enqueued)."""
        self.flags.wait(r, k, seq)
        stream.wait_event(self.peer[r][k])

    def close(self):
        self.flags.close()
