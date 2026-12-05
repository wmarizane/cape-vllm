"""Exact one-sided permutation test on per-run mean TTFT (H1: CAPE < LRU), from runs_tp2.csv.
usage: python stats.py   (run from this folder)"""
import csv, itertools, statistics as st

runs = list(csv.DictReader(open("runs_tp2.csv")))
for trace, slow in [("conversation", "7.5"), ("toolagent", "11"), ("conversation", "8"), ("conversation", "7")]:
    get = lambda m: [float(r["ttft_avg_s"]) for r in runs if r["trace"] == trace and r["slow"] == slow and r["mode"] == m]
    lru, cape = get("lru"), get("cape")
    pool, k = lru + cape, len(cape)
    obs = st.mean(cape) - st.mean(lru)
    splits = list(itertools.combinations(range(len(pool)), k))
    hits = sum(st.mean(pool[i] for i in s) - st.mean(pool[i] for i in range(len(pool)) if i not in s) <= obs + 1e-12
               for s in splits)
    print(f"{trace:12s} {slow:>3s}x  LRU {st.mean(lru):7.2f} s (n={len(lru)})  CAPE {st.mean(cape):7.2f} s (n={k})  "
          f"change {100 * obs / st.mean(lru):+6.1f}%  p = {hits}/{len(splits)} = {hits / len(splits):.3f}")
