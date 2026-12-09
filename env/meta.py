"""Provenance for every result file: commit, node, versions, job, command.

    from env.meta import collect_meta
    result = {"meta": collect_meta(), ...}

Also runnable: `python env/meta.py out.json`.
"""
import datetime
import json
import os
import socket
import subprocess
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # provenance must never crash a job
        return f"ERR {e}"


def synced_commit():
    try:
        with open(os.path.join(PROJ, "SYNCED_COMMIT")) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def collect_meta(extra=None):
    m = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "synced_commit": synced_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "python": sys.version.split()[0],
        "driver": _run("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
        "gpus": _run("nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv,noheader").splitlines(),
    }
    try:
        import torch

        m["torch"] = torch.__version__
        m["torch_cuda"] = torch.version.cuda
        m["nccl"] = ".".join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else None
    except Exception as e:
        m["torch"] = f"ERR {e}"
    if os.environ.get("SLURM_JOB_ID"):
        # who else is on this node: CPU/memory-bandwidth neighbours add noise to host-side routes
        m["node_neighbours"] = _run(f"squeue -h -w {socket.gethostname().split('.')[0]} -o '%i %C %b'").splitlines()
    if extra:
        m.update(extra)
    return m


if __name__ == "__main__":
    meta = collect_meta()
    text = json.dumps(meta, indent=2)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(text + "\n")
    print(text)
