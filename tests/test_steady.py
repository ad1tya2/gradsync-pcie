"""bench/steady.py: first step of each window dropped, slowest rank per window, median over windows."""
from bench.steady import steady_ms


def test_steady_drops_first_step_and_takes_slowest_rank():
    r0 = {"step_ms": [[5, 10, 10, 10], [5, 12, 12, 12], [5, 11, 11, 11]]}
    r1 = {"step_ms": [[6, 9, 9, 9], [6, 13, 13, 13], [6, 10, 10, 10]]}
    # per window slowest rank: 10, 13, 11 -> median 11 (the short first steps never count)
    assert steady_ms({"ranks": [r0, r1]}) == 11
