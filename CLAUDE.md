# COMP 7116 course project: CAPE (Cost-Aware Prefix-cache Eviction for vLLM)

Wesley Marizane. Individual project, Theme 5 (LLM serving & KV-cache management).
The proposal was presented 10/8/2026. Deliverables are in `proposal/`.

## Idea
vLLM V1 evicts cached prefix KV blocks in LRU order. The free-block queue lives in
`vllm/v1/core/block_pool.py` and `kv_cache_utils.py`, and vLLM has no pluggable eviction policy.
CAPE gives each block a score: H(b) = L + f(b)·c(b).
- f = reuse count
- c = FLOP-weighted recompute cost, which grows with the block's position because of attention
- L = aging clock (GreedyDual-Size-Frequency)

Only leaf blocks may be evicted (a block with no cached child), which keeps every prefix chain usable.

## Preliminary results (`sim/`)
`sim/sim.py` replays the Mooncake FAST'25 traces sequentially. Those traces use prefix-chained `hash_ids` with 512-token blocks.
Trace URLs: raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/{conversation,toolagent}_trace.jsonl

Prefill compute saved at 4096 blocks:

| Trace | LRU | CAPE | Belady |
|---|---|---|---|
| conversation | 7.1% | 12.6% | 30.5% |
| tool-agent | 31.2% | 36.1% | 49.7% |

Caveats:
- requests replayed one at a time (no concurrency)
- 512-token blocks (vLLM uses 16)
- cost is modeled, not measured
- the Belady reference does not respect prefix chains

## Success criteria (from the proposal)
On real GPUs under memory pressure, CAPE must reach at least one of these on at least one trace:
- ≥10% lower mean TTFT than LRU
- ≥15% more compute saved than LRU

It must also cause no regression above 1% and add less than 1% overhead per scheduler step.

Baselines:
- LRU
- prefix caching off
- Belady (in the simulator)
- ablations: cost-only, frequency-only, no leaf rule

## Plan
| When | Task |
|---|---|
| W1 (10/12) | vLLM + AIPerf on the cluster; LRU baselines |
| W2 (10/19) | simulator ablations and a synthetic RAG mix |
| W3 (10/26) | policy interface + CAPE in a pinned vLLM fork |
| W4 (11/2) | real-GPU runs; **milestone report due 11/5** (1–2 pp: progress with ≥1 result, deviations, obstacles, remaining plan, risk call) |
| W5 (11/9) | ablations and overhead |
| 11/24 | final talk (10 min + 3 Q&A) |
| 12/2 | report (4 pp, ACM sigconf) + code repo with README |

- GPUs: university cluster with RTX 5000, RTX 6000 and H100. Model: Llama-3.1-8B class.
- Main risk: vLLM block-pool/scheduler coupling. Fallback: calibrate the simulator with measured per-GPU prefill latency.
- Related work: Liu, Yu & Yang, "When Fancy Eviction Fails" (arXiv 2609.28870); Shen et al., vllm-ARC (arXiv 2606.21238); Wang et al., "KVCache Cache in the Wild" (arXiv 2506.02634).
- AI use must be acknowledged in every hand-in and in the README.
