"""train/ds_zeropp.py: the DeepSpeed config dict per --ds-config (pure function; DeepSpeed itself is not needed)."""
import pytest

from train.ds_zeropp import DS_CONFIGS, block_numel, ds_config
from train.model import CONFIGS

CFG = CONFIGS["774M"]


@pytest.mark.parametrize("name", DS_CONFIGS)
def test_common_keys(name):
    c = ds_config(name, micro_batch=2, grad_accum=3, world=4, cfg=CFG)
    assert c["train_batch_size"] == 2 * 3 * 4 and c["gradient_accumulation_steps"] == 3
    assert c["fp16"]["enabled"] and c["fp16"]["loss_scale"] == 0 and not c["bf16"]["enabled"]
    assert c["zero_allow_untested_optimizer"] and "optimizer" not in c  # client torch AdamW, no FusedAdam build
    z = c["zero_optimization"]
    assert z["stage"] == (2 if name == "z2" else 3)
    assert z["overlap_comm"] and z["contiguous_gradients"] and z["reduce_scatter"]
    assert z["reduce_bucket_size"] == int(2.5 * block_numel(CFG))


def test_zeropp_keys():
    zp = {"zero_quantized_weights", "zero_quantized_gradients", "zero_hpz_partition_size"}
    z = {n: ds_config(n, 2, 1, 4, CFG)["zero_optimization"] for n in DS_CONFIGS}
    assert not zp & set(z["z3"]) and not zp & set(z["z2"])
    assert z["z3_qw"]["zero_quantized_weights"] and "zero_quantized_gradients" not in z["z3_qw"]
    assert z["z3_qwqg"]["zero_quantized_weights"] and z["z3_qwqg"]["zero_quantized_gradients"]
    assert z["z3_hpz"]["zero_hpz_partition_size"] == 4 and "zero_quantized_weights" not in z["z3_hpz"]
    assert z["z3"]["stage3_prefetch_bucket_size"] == 2 * block_numel(CFG)


def test_unknown_config():
    with pytest.raises(ValueError):
        ds_config("z1", 2, 1, 4, CFG)
