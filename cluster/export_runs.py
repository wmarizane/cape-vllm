"""Write one CSV row per TP=2 replay run, for the figures: summary.json fields plus the
queue/prefill split of TTFT from vLLM's Prometheus histograms. Run summarize.py first.
usage: python export_runs.py RESULTS_DIR OUT.csv"""
import csv, glob, json, os, re, sys

R, OUT = sys.argv[1], sys.argv[2]

def prom(p):
    c = {}
    for l in open(p):
        m = re.match(r"^(vllm:[a-z_]+_(?:sum|count|total))(?:\{[^}]*\})? ([0-9.e+]+)$", l.strip())
        if m: c[m[1]] = c.get(m[1], 0.0) + float(m[2])
    return c

rows = []
for r in json.load(open(os.path.join(R, "summary.json"))):
    if r.get("tp", 1) != 2 or r["n"] != 2000 or r["calib"]: continue
    d = glob.glob(os.path.join(R, f"*_{r['job']}"))[0]
    b, e = prom(f"{d}/metrics_before.prom"), prom(f"{d}/metrics_after.prom")
    D = lambda k: e.get(k, 0) - b.get(k, 0)
    n = D("vllm:request_queue_time_seconds_count")
    rows.append(dict(trace=r["trace"], slow=r["slow"], mode=r["mode"], job=r["job"],
        ttft_avg_s=r["ttft_ms"]["avg"] / 1e3, ttft_p90_s=r["ttft_ms"]["p90"] / 1e3,
        hit_rate=r["token_hit_rate"], work_saved=r["compute_saved"],
        queue_s=round(D("vllm:request_queue_time_seconds_sum") / n, 3),
        prefill_s=round(D("vllm:request_prefill_time_seconds_sum") / n, 3),
        computed_tok=int(D("vllm:request_prefill_kv_computed_tokens_sum")),
        failed_requests=r["failed_requests"]))
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "runs ->", OUT)
