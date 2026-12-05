"""Timing variant: 16-token blocks (each 512-token trace block split in 32). Replay a Mooncake trace through the patched vLLM BlockPool (sequential, like sim.py) and
compare with the simulator. vLLM's own KVCacheBlock/FreeKVCacheBlockQueue are extracted from
kv_cache_utils.py; the other imports of block_pool.py are stubbed.
usage: python test_cape_pool.py VLLM_DIR SIM_DIR TRACE N CAP"""
import ast, dataclasses, os, sys, types
from types import SimpleNamespace
vdir, simdir, trace, N, CAP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])

src = open(os.path.join(vdir, "kv_cache_utils.py")).read()
keep = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name in ("KVCacheBlock", "FreeKVCacheBlockQueue")]
ku = types.ModuleType("vllm.v1.core.kv_cache_utils")
sys.modules[ku.__name__] = ku; ns = ku.__dict__; ns.update(BlockHashWithGroupId=bytes)
exec("from dataclasses import dataclass\n" + "\n".join(("@dataclass\n" if n.decorator_list else "") + ast.get_source_segment(src, n) for n in keep), ns)
for name in ["BlockHash", "BlockHashList", "BlockHashListWithBlockSize", "ExternalBlockHash", "generate_block_hash_extra_keys", "get_block_hash", "maybe_convert_block_hash"]:
    setattr(ku, name, object)
ku.BlockHashWithGroupId = bytes
ku.make_block_hash_with_group_id = lambda h, g: h + bytes([g])
import logging
stubs = {"vllm": {}, "vllm.distributed": {}, "vllm.v1": {}, "vllm.v1.core": {},
         "vllm.distributed.kv_events": dict(MEDIUM_GPU=0, AllBlocksCleared=object, BlockRemoved=object, BlockStored=object, KVCacheEvent=object),
         "vllm.logger": dict(init_logger=logging.getLogger), "vllm.v1.core.kv_cache_metrics": dict(KVCacheMetricsCollector=object),
         "vllm.v1.request": dict(Request=object)}
for k, v in stubs.items():
    m = types.ModuleType(k); m.__dict__.update(v); sys.modules[k] = m
sys.modules["vllm.v1.core.kv_cache_utils"] = ku
bp_ns = {"__name__": "block_pool"}
exec(compile(open(os.path.join(vdir, "block_pool.py")).read(), "block_pool.py", "exec"), bp_ns)
BlockPool = bp_ns["BlockPool"]

sys.path.insert(0, simdir); import sim
reqs = sim.load(trace)[:N]; BS = 512
logging.basicConfig(level=logging.INFO)

import time
SUB = 32  # 512 / 16
def replay(policy):
    os.environ["VLLM_CAPE_POLICY"] = policy; os.environ["VLLM_CAPE_K"] = str(sim.K)
    pool = BlockPool(CAP + 1, True, 16)
    t_pool = 0.0; nblk = 0; ntok = hit_tok = 0
    for h, toks in reqs:
        hashes = [(x * SUB + j).to_bytes(8, "little") for x in h for j in range(SUB)]
        hit = []
        t0 = time.perf_counter()
        for hb in hashes:
            b = pool.get_cached_block(hb, [0])
            if b is None: break
            hit.append(b[0])
        k = len(hit)
        pool.touch(hit)
        blocks = hit + pool.get_new_blocks(len(hashes) - k)
        pool.cache_full_blocks(SimpleNamespace(block_hashes=hashes), blocks, k, len(hashes), 16, 0)
        pool.free_blocks(reversed(blocks))
        t_pool += time.perf_counter() - t0
        nblk += len(hashes) - k; ntok += len(hashes); hit_tok += k
    return t_pool, nblk, hit_tok / ntok, getattr(pool, "_cape_fallbacks", 0), len(getattr(pool, "_cape_heap", []))

for pol in ["lru", "cape", "lru", "cape"]:
    t, n, hr, fb, heap = replay(pol)
    print(f"{pol:5s} pool time {t:7.2f}s for {n/1e6:.2f}M new blocks = {1e6*t/n:5.2f} us/block  hit {100*hr:5.2f}%  fallbacks {fb}  heap {heap}", flush=True)
