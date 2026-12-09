"""TailSplit coalescing checks (CPU/gloo, 4 ranks).

One four-rank spawn covers repeated/unique/mixed IDs, changing sequence lengths and
counts, accumulation 1/2, fp32/fp16 gather, and three optimizer updates against the
existing TailSplit. test_reorder_tail_split.py covers the comparison against stock DDP.
"""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from reorder.check_coalescing import lookup_edge_checks, run_checks
from reorder.tail_split import TailSplit, parse_kv
from train.model import CONFIGS, GPT
from train.train import parse_args, run


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker(rank, tcp_port, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{tcp_port}", rank=rank, world_size=4)
    rows = run_checks(torch.device("cpu"), strict_cpu=True)
    assert all(r["passed"] for r in rows)
    for row in rows:
        stats = row["lookup_stats"]
        assert len(stats) == 6  # three fixed-weight probes + three updates; no_sync/no_grad do not add entries
        assert row["gradient_probes_at_identical_weights"] and row["optimizer_updates"] == 3
        assert len(row["gradient_probe_rel_errors"]) == 3
        if row["pattern"] == "mixed":
            assert len(set(stats[0]["unique_counts"])) > 1
        for stat in stats:
            assert stat["padded_rows_per_rank"] == max(stat["unique_counts"])
            n = stat["padded_rows_per_rank"]
            elem = 2 if row["dtype"] == "fp16" else 4
            assert stat["payload_bytes_per_rank"] == n * (64 * elem + 16)
            assert stat["metadata_bytes_per_rank"] == 8
            assert stat["received_bytes_per_rank"] == 3 * (stat["payload_bytes_per_rank"] + 8)

    assert lookup_edge_checks(torch.device("cpu"))["passed"]

    # Existing model-transform CLI wires the option into a complete train run and its report.
    run(parse_args(["--model", "tiny", "--device", "cpu", "--precision", "fp32",
                    "--threads", "1", "--micro-batch", "2", "--grad-accum", "2",
                    "--warmup", "3", "--windows", "1", "--window-steps", "2",
                    "--trace-buckets", "1", "--window-telemetry", "--bucket-cap-mb", "0.02",
                    "--model-transform", "reorder.tail_split:apply",
                    "--model-transform-arg", "lookup_coalesce=true",
                    "--out", os.path.join(out_dir, "run.json")]))
    dist.destroy_process_group()


def test_four_rank_coalescing(tmp_path):
    mp.spawn(worker, args=(port(), str(tmp_path)), nprocs=4, join=True)
    result = json.loads((tmp_path / "run.json").read_text())
    rep = result["model_transform_report"]
    assert rep["lookup_coalesce"] is True
    assert rep["counts"]["sync_steps"] == 6
    assert rep["counts"]["micro_steps"] == 12
    assert len(rep["lookup_stats"]) == 6
    assert result["timeline_problems"] == []
    for rank in result["ranks"]:
        assert len(rank["window_telemetry"]) == 1
        assert rank["window_telemetry"][0]["host_ms_per_step"] > 0
        assert rank["window_telemetry"][0]["before"]["affinity"]
    trace = rep["trace"][0]
    assert trace["head_launch_ms"] <= trace["lookup_bwd_start_ms"] <= trace["lookup_launch_ms"]
    assert trace["lookup_launch_ms"] <= trace["lookup_done_ms"] <= trace["finalize_end_ms"]


@pytest.mark.parametrize("option", ["yes", "1", "", 1, None])
def test_invalid_coalescing_option(option):
    with pytest.raises(ValueError, match="true or false"):
        TailSplit(GPT(CONFIGS["tiny"]), lookup_coalesce=option)


@pytest.mark.parametrize("mode", ["dense", "auto"])
def test_coalescing_requires_explicit_allgather(mode):
    with pytest.raises(ValueError, match="lookup_mode=allgather"):
        TailSplit(GPT(CONFIGS["tiny"]), lookup_mode=mode, lookup_coalesce=True)


def test_option_parsed_by_transform():
    assert parse_kv({"lookup_coalesce": "true"}) == {"lookup_coalesce": "true"}
    with pytest.raises(ValueError, match="unknown option"):
        parse_kv({"coalesce": "true"})
