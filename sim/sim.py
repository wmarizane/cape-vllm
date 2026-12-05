"""Trace-driven prefix-cache simulator (preliminary study).
Replays Mooncake traces (hash_ids = prefix-chained 512-token blocks) sequentially.
Hit = longest leading run of hash_ids resident in cache.
Metrics: token hit rate, compute-saved ratio (FLOP-weighted, attention grows with position)."""
import json, sys, heapq, os
from collections import OrderedDict, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
BS = 512
K = 30000.0  # ctx length where attention FLOPs ~= linear FLOPs (Llama-3-8B-like)

def load(p):
    reqs = []
    for line in open(p):
        r = json.loads(line); h = r["hash_ids"]; n = r["input_length"]
        toks = [min(BS, n - BS*i) for i in range(len(h))]
        toks = [max(t, 0) for t in toks]
        reqs.append((h, toks))
    return reqs

def bcost(i, t):  # FLOP-proportional recompute cost of block i with t tokens
    return t * (1.0 + (BS*i + t/2) / K)

def run(reqs, cap, policy, nxt=None):
    tot_t = hit_t = tot_c = hit_c = 0.0
    if policy == "lru":
        cache = OrderedDict()
        for h, toks in reqs:
            k = 0
            while k < len(h) and h[k] in cache: k += 1
            for i in range(len(h)):
                c = bcost(i, toks[i]); tot_t += toks[i]; tot_c += c
                if i < k: hit_t += toks[i]; hit_c += c
            # vLLM: freed blocks appended to tail in reverse order (tail evicted first)
            for i in reversed(range(len(h))):
                b = h[i]
                if b in cache: cache.move_to_end(b)
                else:
                    if len(cache) >= cap: cache.popitem(last=False)
                    cache[b] = 1
    elif policy == "belady":
        cache = {}; heap = []; pos = 0
        for ri, (h, toks) in enumerate(reqs):
            k = 0
            while k < len(h) and h[k] in cache: k += 1
            for i in range(len(h)):
                c = bcost(i, toks[i]); tot_t += toks[i]; tot_c += c
                if i < k: hit_t += toks[i]; hit_c += c
            for i in range(len(h)):
                b = h[i]; nu = nxt[(ri, i)]
                if b not in cache and len(cache) >= cap:
                    while True:
                        negnu, v = heapq.heappop(heap)
                        if v in cache and cache[v] == -negnu: break
                    del cache[v]
                cache[b] = nu; heapq.heappush(heap, (-nu, b))
    else:  # gdsf-style: H = L + f*cost, leaf-only eviction; gd/freq/noleaf are ablations
        use_f = policy != "gd"          # gd: cost only
        use_c = policy != "freq"        # freq: frequency only
        leaf = policy != "noleaf"       # noleaf: may evict blocks with cached children
        H = {}; freq = defaultdict(int); cst = {}; parent = {}; nchild = defaultdict(int)
        heap = []; L = 0.0; ver = defaultdict(int)
        def push(b): ver[b] += 1; heapq.heappush(heap, (H[b], ver[b], b))
        for h, toks in reqs:
            k = 0
            while k < len(h) and h[k] in H: k += 1
            for i in range(len(h)):
                c = bcost(i, toks[i]); tot_t += toks[i]; tot_c += c
                if i < k: hit_t += toks[i]; hit_c += c
            for i in range(len(h)):
                b = h[i]; freq[b] += 1
                if b not in H:
                    while len(H) >= cap:
                        hv, vv, v = heapq.heappop(heap)
                        if v not in H or vv != ver[v] or (leaf and nchild[v] > 0) or v in h: continue
                        L = max(L, hv); del H[v]  # GDSF clock never moves back
                        p = parent.pop(v, None)
                        if p is not None:
                            nchild[p] -= 1
                            if nchild[p] == 0 and p in H: push(p)
                    if i > 0: parent[b] = h[i-1]; nchild[h[i-1]] += 1
                    cst[b] = bcost(i, toks[i]) if use_c else 1.0
                H[b] = L + (freq[b] if use_f else 1) * cst[b]
                push(b)
    return hit_t / tot_t, hit_c / tot_c

def next_use(reqs):
    nxt = {}; last = {}
    for ri in range(len(reqs)-1, -1, -1):
        h = reqs[ri][0]
        for i in range(len(h)):
            nxt[(ri, i)] = last.get(h[i], 10**12)
        for i in range(len(h)): last[h[i]] = ri
    return nxt

if __name__ == "__main__":
    out = []
    for path in sys.argv[1:]:
        reqs = load(path); nxt = next_use(reqs)
        uniq = len({b for h, _ in reqs for b in h})
        print(path, "requests", len(reqs), "unique blocks", uniq, flush=True)
        for cap in [256, 512, 1024, 2048, 4096, 8192]:
            row = {"trace": path.split("/")[-1].replace(".jsonl",""), "cap": cap}
            for pol in ["lru", "gd", "freq", "noleaf", "cape", "belady"]:
                th, ch = run(reqs, cap, pol, nxt)
                row[pol + "_tok"] = th; row[pol + "_cmp"] = ch
            print(json.dumps({k: (round(v,4) if isinstance(v,float) else v) for k,v in row.items()}), flush=True)
            out.append(row)
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
