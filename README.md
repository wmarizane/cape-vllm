# CAPE: Cost-Aware Prefix-Cache Eviction for vLLM

COMP 7116 (Advanced Database Systems), Fall 2026, individual project. Wesley Marizane.

vLLM evicts cached prefix KV blocks in least-recently-used (LRU) order. CAPE replaces that with
a GreedyDual-Size-Frequency score, H = L + f·c:

- f: how many requests have reused the block
- c: its recompute cost; a token at position p costs about 1 + p/K, where K ≈ 35,000 for Qwen2.5-7B
- L: an aging clock

CAPE evicts the lowest-scoring leaf, a block with no cached child, so every cached prefix stays usable.
It is a 160-line patch to `vllm/v1/core/block_pool.py` of vLLM v0.19.1.

Headline result, chat trace at 7.5× slowdown, 4 runs per policy:

| | LRU | CAPE |
|---|---|---|
| prefill work saved | 3.4% | 5.8% (+71%) |
| mean TTFT | 9.61 s | 8.57 s (−10.9%, p = 0.014) |

The report is submitted separately. The talk slides are `CAPE Cost-Aware Prefix-Cache Eviction for vLLM.pptx`.

## Layout

| Path | What it is |
|---|---|
| `cluster/cape_block_pool.patch` | the CAPE patch to vLLM v0.19.1 (`block_pool.py` only) |
| `cluster/setup_env.sbatch` | one-time setup: vLLM v0.19.1 checkout, AIPerf 0.13.0, Qwen2.5-7B-Instruct weights |
| `cluster/replay.sbatch` | one run: start vLLM, replay a trace with AIPerf, save logs and metrics |
| `cluster/subsample.py` | takes the first N requests of a trace and stretches its arrival times by SLOW |
| `cluster/summarize.py` | one summary row per run → `results/summary.json` |
| `cluster/export_runs.py` | per-run CSV with the queue/prefill split → `report/figures/runs_tp2.csv` |
| `cluster/diag_tp2.py` | diagnostics: queue vs prefill time, request-level LRU vs CAPE matching |
| `cluster/test_cape_pool.py` | replays a trace through the patched vLLM `BlockPool` on CPU and compares with the simulator |
| `cluster/time_pool.py` | the same harness with 16-token blocks, timing the block pool (overhead numbers) |
| `sim/sim.py` | trace simulator: LRU, CAPE, ablations, Belady |
| `sim/fetch_traces.sh` | downloads the Mooncake FAST'25 traces into `data/` (pinned commit, SHA-256 checked) |
| `report/figures/runs_tp2.csv` | per-run results of all 44 GPU runs (TP=2) |
| `report/figures/make_figs.py` | all figures, from `runs_tp2.csv` |
| `report/figures/stats.py` | exact permutation tests, from `runs_tp2.csv` |

## Policies

`VLLM_CAPE_POLICY` chooses the policy when the vLLM server starts:

| Value | Policy |
|---|---|
| unset or `lru` | stock vLLM (the LRU baseline; none of the CAPE code runs) |
| `cape` | CAPE |
| `gd` | ablation: cost only (f = 1) |
| `freq` | ablation: frequency only (c = 1) |
| `noleaf` | ablation: no leaf rule |

`VLLM_CAPE_K` sets K (default 35000).

## Without a GPU: figures, statistics, simulator, harness

Python 3.12 with matplotlib.

```bash
cd report/figures && python make_figs.py && python stats.py
```

`make_figs.py` writes `paper/*.pdf` (report) and `slides/*.png` (talk). `stats.py` prints the
permutation tests (chat 7.5×: p = 1/70 = 0.014; agent 11×: p = 2/70 = 0.029).

```bash
sim/fetch_traces.sh
python sim/sim.py data/conversation_trace.jsonl data/toolagent_trace.jsonl
```

This writes `sim/results.json`, the simulator numbers in the report (cache sizes 256–8192 blocks of 512 tokens).

The harness needs a patched vLLM checkout (next section) but no GPU:

```bash
python cluster/test_cape_pool.py vllm/vllm/v1/core sim data/conversation_trace.jsonl 2000 2048
```

It prints the hit rate and work saved for each policy, from the real block pool and from the simulator, side by side.

## Reproducing the headline result on the GPUs

These scripts were written for the iTiger Slurm cluster. Before running them elsewhere, change:

- `CAPE=`, the conda path, and the `#SBATCH -p`, `--gres` and `-o` lines in both `.sbatch` files
- the repository location: it must be `$CAPE`, because the scripts read `$CAPE/data` and `$CAPE/cluster`

1. Set up and apply the patch:

   ```bash
   sim/fetch_traces.sh
   sbatch cluster/setup_env.sbatch
   cd vllm && git apply ../cluster/cape_block_pool.patch && cd ..
   ```

2. Run 4 LRU and 4 CAPE runs of the chat trace at 7.5× (2× RTX 6000 Ada, tensor parallel, about 90 min each):

   ```bash
   for MODE in lru cape lru cape lru cape lru cape; do
     sbatch --gres=gpu:rtx_6000:2 --export=ALL,TRACE=conversation,N=2000,SLOW=7.5,TP=2,KV_BLOCKS=65536,MODE=$MODE cluster/replay.sbatch
   done
   ```

   The agent result uses `TRACE=toolagent,SLOW=11`. The load sweep uses `SLOW=8` and `SLOW=7`.
   The ablations use `MODE=gd|freq|noleaf` at `SLOW=8`. `MODE=off` turns prefix caching off.
   Every run writes `results/<trace>_n<N>_x<SLOW>_tp<TP>_<MODE>_<job>/`. The server log shows
   the active policy and any fallbacks to LRU (none in our runs).

3. Summarize, then make the figures and tests:

   ```bash
   python cluster/summarize.py results
   python cluster/export_runs.py results report/figures/runs_tp2.csv
   cd report/figures && python make_figs.py && python stats.py
   ```

Expect noise between runs. Queueing near saturation varies by several percent between identical runs.

## Versions

- vLLM v0.19.1 (commit b1388b1fbf5aaef47937fabe98931211684666a6). The CUDA kernels come from the official 0.19.1 wheel; the patch is pure Python.
- AIPerf 0.13.0, in its own conda environment
- Qwen/Qwen2.5-7B-Instruct, with YaRN factor 4 (131k context)
- Mooncake traces at commit 3cca71d, the first 2,000 requests of each

## AI use

Claude Code (Anthropic) helped write the vLLM patch, the simulator, the cluster and analysis
scripts, the figures, the slides, this README and a draft of the report. I reviewed all of it,
checked every number against the run logs, and am responsible for its correctness.
