import torch
import pytest
from compression.reference import pack, unpack, bound_ok, layout


@pytest.mark.parametrize('block', [64, 256])
def test_reference_bound_and_poison(block):
    limit = torch.finfo(torch.float32).max
    x = torch.tensor([0., -0., 1., -1., 1e-40, -1e-40, limit, -limit,
                      float('nan'), float('inf'), -float('inf')])
    q,e = pack(x, block)
    y = unpack(q,e,block)
    z = torch.zeros_like(y); z[:x.numel()] = x
    assert bound_ok(z,y,e,block)
    assert q.dtype == torch.int8 and e.dtype == torch.int32


@pytest.mark.parametrize('block', [64, 256])
def test_ties_subnormals_and_shards(block):
    x = torch.zeros(block); x[:6] = torch.tensor([127., .5, 1.5, 2.5, -.5, -1.5])
    q,e = pack(x,block)
    assert e.item() == 0 and q[:6].tolist() == [127,0,2,2,0,-2]
    x = torch.tensor([2**-149,-2**-149], dtype=torch.float32)
    q,e = pack(x,block)
    assert e.item() == -155
    assert torch.equal(unpack(q,e,block)[:2],x)
    for n in (0,1,3,5,257,1027):
        x = torch.arange(n,dtype=torch.float32).remainder(100)
        shard,padded = layout(n,4,block)
        q,e = pack(x,block,4)
        y = unpack(q,e,block).reshape(4,padded)
        for r in range(4):
            actual = x[r*shard:min((r+1)*shard,n)]
            assert torch.equal(y[r,:actual.numel()],actual)
            assert torch.count_nonzero(y[r,actual.numel():]) == 0
