"""Split TTFT of the n2000 TP=2 runs into queue vs prefill time, and match requests cape vs lru."""
import glob, json, os, re, sys, statistics as st
R = sys.argv[1]
def prom(p):
    c = {}
    for l in open(p):
        m = re.match(r"^(vllm:[a-z_]+_(?:sum|count|total))(?:\{[^}]*\})? ([0-9.e+]+)$", l.strip())
        if m: c[m[1]] = c.get(m[1], 0.0) + float(m[2])
    return c
reqs = {}
for d in sorted(glob.glob(os.path.join(R, sys.argv[2] if len(sys.argv) > 2 else "*_n2000_*tp2*"))):
    b, e = prom(f"{d}/metrics_before.prom"), prom(f"{d}/metrics_after.prom")
    D = lambda k: e.get(k, 0) - b.get(k, 0)
    log = open(f"{d}/server.log").read()
    w = [int(x) for x in re.findall(r"Waiting: (\d+) reqs", log)]
    run = [int(x) for x in re.findall(r"Running: (\d+) reqs", log)]
    pt = [float(x) for x in re.findall(r"Avg prompt throughput: ([0-9.]+)", log)]
    n = D("vllm:request_queue_time_seconds_count")
    comp = D("vllm:request_prefill_kv_computed_tokens_sum")
    print(f"{os.path.basename(d):45s} queue {D('vllm:request_queue_time_seconds_sum')/n:6.2f}s  prefill {D('vllm:request_prefill_time_seconds_sum')/n:6.2f}s  "
          f"computed {comp/1e6:6.2f}M tok  prompt {D('vllm:request_prompt_tokens_sum')/1e6:6.2f}M  "
          f"iters {D('vllm:iteration_tokens_total_count'):7.0f}  avgWait {st.mean(w):5.2f}  avgRun {st.mean(run):5.2f}  busy-tput {st.mean([x for x in pt if x>0]):6.0f}")
    r = {}
    for l in open(f"{d}/aiperf/profile_export.jsonl"):
        j = json.loads(l); m = j["metrics"]; md = j["metadata"]
        if "error" in j: continue  # failed request: no TTFT or usage
        r[(md["conversation_id"], md["turn_index"])] = (m["time_to_first_token"]["value"], m.get("usage_prompt_cache_read_tokens", {}).get("value", 0), m["input_sequence_length"]["value"], md["credit_issued_ns"])
    reqs[os.path.basename(d)] = r
for tr in ("conversation", "toolagent"):
    L = next((v for k, v in reqs.items() if k.startswith(tr) and "_lru_" in k), None); C = next((v for k, v in reqs.items() if k.startswith(tr) and "_cape_" in k), None)
    if L is None or C is None: continue
    keys = sorted(set(L) & set(C), key=lambda k: L[k][3])
    more = [k for k in keys if C[k][1] > L[k][1]]; less = [k for k in keys if C[k][1] < L[k][1]]
    print(f"\n{tr}: matched {len(keys)}; CAPE cached more on {len(more)}, less on {len(less)}")
    for name, ks in (("cape hits more", more), ("cape hits less", less), ("same hits", [k for k in keys if C[k][1] == L[k][1]])):
        if ks: print(f"  {name:15s} n={len(ks):4d}  TTFT lru {st.mean(L[k][0] for k in ks)/1e3:6.2f}s cape {st.mean(C[k][0] for k in ks)/1e3:6.2f}s  cached-tok diff {st.mean(C[k][1]-L[k][1] for k in ks):8.0f}")
    q = len(keys) // 4
    for i in range(4):
        ks = keys[i*q:(i+1)*q]
        print(f"  quarter {i+1}: TTFT lru {st.mean(L[k][0] for k in ks)/1e3:6.2f}s cape {st.mean(C[k][0] for k in ks)/1e3:6.2f}s  hit lru {sum(L[k][1] for k in ks)/sum(L[k][2] for k in ks):.3f} cape {sum(C[k][1] for k in ks)/sum(C[k][2] for k in ks):.3f}")
