"""Replay a Mooncake trace through the patched vLLM BlockPool (sequential, like sim.py) and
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

def replay(policy):
    os.environ["VLLM_CAPE_POLICY"] = policy; os.environ["VLLM_CAPE_K"] = str(sim.K)
    pool = BlockPool(CAP + 1, True, BS)  # +1 for the null block
    tot_t = hit_t = tot_c = hit_c = 0.0
    for h, toks in reqs:
        hashes = [x.to_bytes(8, "little") for x in h]
        hit = []
        for hb in hashes:
            b = pool.get_cached_block(hb, [0])
            if b is None: break
            hit.append(b[0])
        k = len(hit)
        for i in range(len(h)):
            c = sim.bcost(i, toks[i]); tot_t += toks[i]; tot_c += c
            if i < k: hit_t += toks[i]; hit_c += c
        pool.touch(hit)
        blocks = hit + pool.get_new_blocks(len(h) - k)
        pool.cache_full_blocks(SimpleNamespace(block_hashes=hashes), blocks, k, len(h), BS, 0)
        pool.free_blocks(reversed(blocks))
        assert pool.get_num_free_blocks() == CAP
    return hit_t / tot_t, hit_c / tot_c, getattr(pool, "_cape_fallbacks", 0)

nxt = sim.next_use(reqs)
for pol in ["lru", "gd", "freq", "noleaf", "cape"]:
    pt, pc, fb = replay(pol)
    st, sc = sim.run(reqs, CAP, pol, nxt)
    print(f"{pol:7s} pool hit {100*pt:5.2f} saved {100*pc:5.2f} fallbacks {fb} | sim hit {100*st:5.2f} saved {100*sc:5.2f}", flush=True)
