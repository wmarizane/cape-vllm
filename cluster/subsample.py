"""Take the first N requests of a Mooncake trace and stretch its arrival times.
One GPU cannot keep up with the traces' recorded rate (~41k/57k input tok/s), so the replay is
slowed down by SLOW: timestamps are multiplied, hash_ids and lengths are left untouched.
usage: python subsample.py IN.jsonl N SLOW OUT.jsonl"""
import json, sys

src, n, slow, dst = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
with open(src) as f, open(dst, "w") as g:
    for i, line in enumerate(f):
        if i == n: break
        r = json.loads(line); r["timestamp"] = int(r["timestamp"] * slow)
        g.write(json.dumps(r) + "\n")
