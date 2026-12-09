"""bench/step_breakdown.py on a hand-made trace (no GPU)."""
import json

from bench import step_breakdown as sb


def _trace(tmp_path):
    ev = [{"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "ts": 0, "dur": 100, "tid": 1},
          {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#2", "ts": 100, "dur": 100, "tid": 1}]
    corr = [0]

    def k(name, a, b, launch_ts, tid, cat="cuda_runtime"):
        corr[0] += 1
        ev.append({"ph": "X", "cat": cat, "name": "cudaLaunchKernel", "ts": launch_ts, "dur": 1,
                   "tid": tid, "args": {"correlation": corr[0]}})
        ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": a, "dur": b - a, "args": {"correlation": corr[0]}})
    # step 1 (GPU 10..60): forward gemm 10-20, backward gemm 20-40 (autograd thread 2),
    # reduce-scatter 30-50 (hidden 30-40, exposed 40-50), adam 50-55, idle 55-60
    k("volta_h884gemm_fwd", 10, 20, 1, 1)
    k("volta_h884gemm_bwd", 20, 40, 5, 2)
    k("ncclDevKernel_ReduceScatter_Sum_f16_RING_LL", 30, 50, 6, 2, cat="cuda_driver")  # NCCL: cuLaunchKernelEx
    k("multi_tensor_apply_kernel_adam", 50, 55, 8, 1)
    # step 2 (GPU 60..90): all-gather alone 60-70, forward 70-90
    k("ncclDevKernel_AllGather_RING_LL", 60, 70, 101, 1, cat="cuda_driver")
    k("elementwise_kernel", 70, 90, 102, 1)
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": ev}))
    return str(p)


def test_breakdown(tmp_path):
    r = sb.analyze(_trace(tmp_path))
    s1, s2 = r["steps"]
    assert abs(s1["step_ms"] - 0.050) < 1e-9  # 10 -> 60 (next step's first kernel), us -> ms
    ex = s1["exclusive_ms"]
    assert abs(ex["forward"] - 0.010) < 1e-9 and abs(ex["backward"] - 0.020) < 1e-9
    assert abs(ex["rs_only"] - 0.010) < 1e-9 and abs(ex["optimizer"] - 0.005) < 1e-9
    assert abs(ex["idle"] - 0.005) < 1e-9
    assert abs(s1["rs_ms"] - 0.020) < 1e-9 and abs(s1["rs_hidden_ms"] - 0.010) < 1e-9
    assert abs(sum(ex.values()) - s1["step_ms"]) < 1e-9
    assert abs(s2["exclusive_ms"]["gather_only"] - 0.010) < 1e-9 and abs(s2["exclusive_ms"]["forward"] - 0.020) < 1e-9
    assert s1["kernel_ms_by_class"]["matmul"] > 0 and s1["kernel_ms_by_class"]["adam"] > 0


def test_orphan_kernel_lands_in_its_gpu_window(tmp_path):
    p = _trace(tmp_path)
    d = json.load(open(p))
    # a kernel with no launch record at GPU time 56-58 (inside step 1's idle tail)
    d["traceEvents"].append({"ph": "X", "cat": "kernel", "name": "_quant_k", "ts": 56, "dur": 2, "args": {}})
    open(p, "w").write(json.dumps(d))
    r = sb.analyze(p)
    assert r["n_orphan_kernels"] == 1
    ex = r["steps"][0]["exclusive_ms"]
    assert abs(ex["optimizer"] - 0.007) < 1e-9 and abs(ex["idle"] - 0.003) < 1e-9
    assert r["steps"][0]["kernel_ms_by_class"]["codec"] > 0


def test_codec_kernel_names():
    # dz weight codec, int8 and int4: codec class and optimizer phase; g8 gradient codec: codec class only
    for n in ("_quant_k", "_deq_add_k", "_quant4_k", "_deq4_add_k", "_gquant_k", "_gdeq_sum_k"):
        assert sb._klass(n) == "codec", n
    for n in ("_quant_k", "_deq_add_k", "_quant4_k", "_deq4_add_k"):
        assert sb.OPT_RE.search(n), n
    for n in ("_gquant_k", "_gdeq_sum_k"):
        assert not sb.OPT_RE.search(n), n


def test_by_kernel_overlap(tmp_path):
    r = sb.analyze(_trace(tmp_path))
    s1, s2 = r["steps"]
    bk = s1["by_kernel"]
    # step 1: the backward gemm (20-40, mid 30) starts its midpoint inside the reduce-scatter (30-50)
    assert bk["volta_h884gemm_bwd"]["n_rs"] == 1 and bk["volta_h884gemm_bwd"]["phase"] == "backward"
    assert bk["volta_h884gemm_fwd"]["n_none"] == 1 and abs(bk["volta_h884gemm_fwd"]["ms_none"] - 0.010) < 1e-9
    assert "ncclDevKernel_ReduceScatter_Sum_f16_RING_LL" not in bk  # comm kernels are not listed
    assert abs(s1["class_ms_by_phase"]["backward"]["matmul"] - 0.020) < 1e-9
    assert s2["by_kernel"]["elementwise_kernel"]["n_none"] == 1  # all-gather 60-70 ends before 70-90
    assert sb._inside([[0, 5], [10, 20]], 15) and not sb._inside([[0, 5], [10, 20]], 7)


def test_global_nccl_intervals(tmp_path):
    # an all-gather launched in step 1 (launch ts 8) that runs in step 2's window (72-80), beside step 2's
    # elementwise kernel (70-90): by_kernel and exclusive_global_ms must see it; exclusive_ms (launch-step) does not
    p = _trace(tmp_path)
    d = json.load(open(p))
    d["traceEvents"] += [
        {"ph": "X", "cat": "cuda_driver", "name": "cuLaunchKernelEx", "ts": 8, "dur": 1, "tid": 1,
         "args": {"correlation": 999}},
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllGather_RING_LL", "ts": 72, "dur": 8,
         "args": {"correlation": 999}}]
    open(p, "w").write(json.dumps(d))
    r = sb.analyze(p)
    s2 = r["steps"][1]
    assert s2["by_kernel"]["elementwise_kernel"]["n_ag"] == 1
    assert [0.012, 0.02] in s2["timeline"]["ag_ms"]
    assert abs(s2["timeline"]["phase_span_ms"]["forward"][1] - 0.030) < 1e-9
    assert abs(sum(s2["exclusive_global_ms"].values()) - s2["step_ms"]) < 1e-9


def test_global_compute_intervals(tmp_path):
    # step 1 launches an adam kernel (launch ts 9) that runs at 62-68, inside step 2's window while step 2's
    # all-gather runs (60-70): exclusive_global_ms must count it as optimizer, not gather-only
    p = _trace(tmp_path)
    d = json.load(open(p))
    d["traceEvents"] += [
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 9, "dur": 1, "tid": 1,
         "args": {"correlation": 998}},
        {"ph": "X", "cat": "kernel", "name": "multi_tensor_apply_kernel_adam2", "ts": 62, "dur": 6,
         "args": {"correlation": 998}}]
    open(p, "w").write(json.dumps(d))
    r = sb.analyze(p)
    s2 = r["steps"][1]
    eg = s2["exclusive_global_ms"]
    assert abs(eg["optimizer"] - 0.006) < 1e-9 and abs(eg["gather_only"] - 0.004) < 1e-9
    assert abs(s2["timeline"]["carry_in_compute_ms"] - 0.006) < 1e-9
    assert abs(sum(eg.values()) - s2["step_ms"]) < 1e-9
    # per-launch-step accounting keeps the old behaviour: step 2's own all-gather is 10 us gather-only
    assert abs(s2["exclusive_ms"]["gather_only"] - 0.010) < 1e-9
