"""Steady-state step time from a train.py / ds_zeropp.py run JSON.

    python bench/steady.py run.json [more.json ...]

train.py times each window with CUDA events on the default stream. dz runs its last all-gather and int8 codec on
side streams after the optimizer, so the window's end event can fire before the last step's trailing gather is done;
that gather then runs in the untimed barrier between windows and the next window's first step starts with its
weights already in place, so train.py's `step_ms` reads slightly fast for dz (configs whose comm is waited on
inside the step are unaffected).
Steady definition: drop the first step of each window; per window the mean of the remaining steps, slowest rank;
median over windows. Applied to every config alike.
"""
import json
import statistics
import sys


def steady_ms(run):
    """run: parsed run JSON (status ok, with ranks[].step_ms = per-window lists of per-step ms)."""
    ranks = run["ranks"]
    n_win = len(ranks[0]["step_ms"])
    per_win = []
    for w in range(n_win):
        per_win.append(max(statistics.mean(r["step_ms"][w][1:]) for r in ranks))
    return statistics.median(per_win)


def main(argv):
    for p in argv:
        with open(p) as f:
            r = json.load(f)
        if r.get("status") != "ok":
            print(p, "status", r.get("status"))
            continue
        a, b = r["step_ms"]["median"], steady_ms(r)
        print(f"{p}: reported {a:.1f} steady {b:.1f} ({100 * (b / a - 1):+.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
