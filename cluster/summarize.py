"""Summarize replay runs (results/<run>/) into one row each; writes results/summary.json.
Token hit rate comes from vLLM's prefix-cache counters (delta over the run). Compute saved uses
the simulator's cost model per token, 1 + pos/K, applied to each request's cached leading prefix.
usage: python summarize.py RESULTS_DIR"""
import glob, json, os, re, sys

K = 35000.0  # Qwen2.5-7B: 2 * ~7B linear FLOPs / (4 * 3584 hidden * 28 layers) attention FLOPs per position

def counters(path):
    c = {}
    for line in open(path):
        m = re.match(r"^(vllm:[a-z_]+_total)(?:\{[^}]*\})? ([0-9.e+]+)$", line.strip())
        if m: c[m[1]] = c.get(m[1], 0.0) + float(m[2])
    return c

def cost(n):  # sum over positions 0..n-1 of (1 + pos/K)
    return n + n * (n - 1) / (2 * K)

rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*_[0-9]*"))):
    agg = os.path.join(d, "aiperf", "profile_export_aiperf.json")
    if not os.path.exists(agg) or not os.path.exists(os.path.join(d, "meta.json")): continue
    meta = json.load(open(os.path.join(d, "meta.json"))); a = json.load(open(agg))
    b, e = counters(os.path.join(d, "metrics_before.prom")), counters(os.path.join(d, "metrics_after.prom"))
    delta = lambda k: e.get(k, 0.0) - b.get(k, 0.0)
    q, h = delta("vllm:prefix_cache_queries_total"), delta("vllm:prefix_cache_hits_total")
    # per-request cached prefix length, if the server reported it (vLLM --enable-prompt-tokens-details)
    tot_c = hit_c = tot_t = hit_t = 0.0; seen = failed = 0
    for line in open(os.path.join(d, "aiperf", "profile_export.jsonl")):
        j = json.loads(line)
        if "error" in j: failed += 1; continue  # failed request (e.g. connection reset): no usage reported
        m = j["metrics"]; n = m["input_sequence_length"]["value"]
        k = next((v["value"] for key, v in m.items() if "cache_read" in key and "token" in key), None)  # AIPerf: usage_prompt_cache_read_tokens
        tot_c += cost(n); tot_t += n
        if k is not None: seen += 1; hit_c += cost(min(k, n)); hit_t += min(k, n)
    kv = re.search(r"GPU KV cache size: ([0-9,]+) tokens", open(os.path.join(d, "server.log")).read())
    t = a["time_to_first_token"]
    rows.append(dict(meta, kv_cache_tokens=int(kv[1].replace(",", "")) if kv else None,
        requests=a["request_count"]["avg"] if isinstance(a["request_count"], dict) else a["request_count"],
        errors=a.get("error_summary"), duration_s=round(a["benchmark_duration"]["avg"] if isinstance(a["benchmark_duration"], dict) else a["benchmark_duration"], 1),
        ttft_ms={p: round(t[p]) for p in ("avg", "p50", "p90", "p99")},
        latency_ms_avg=round(a["request_latency"]["avg"]),
        # vLLM counts a query each time the scheduler retries a waiting request, so h/q understates hits;
        # prefer the per-request cached prefix lengths when the server reported them
        token_hit_rate=round(hit_t / tot_t, 4) if seen else (round(h / q, 4) if q else 0.0),
        compute_saved=round(hit_c / tot_c, 4) if seen else None, cached_reported=seen, failed_requests=failed,
        preemptions=delta("vllm:num_preemptions_total")))

json.dump(rows, open(os.path.join(sys.argv[1], "summary.json"), "w"), indent=1)
print(f"{'run':44s} {'KV tok':>8s} {'TTFT avg':>9s} {'p50':>7s} {'p90':>7s} {'p99':>7s} {'hit%':>6s} {'saved%':>7s} {'preempt':>7s}")
for r in rows:
    name = f"{r['trace']} n{r['n']} x{r['slow']} tp{r.get('tp', 1)} {r['mode']}{' calib' if r['calib'] else ''} ({r['job']})"
    s = "-" if r["compute_saved"] is None else f"{100*r['compute_saved']:.1f}"
    print(f"{name:44s} {r['kv_cache_tokens'] or 0:8d} {r['ttft_ms']['avg']:9d} {r['ttft_ms']['p50']:7d} {r['ttft_ms']['p90']:7d} {r['ttft_ms']['p99']:7d} {100*r['token_hit_rate']:6.1f} {s:>7s} {r['preemptions']:7.0f}")
