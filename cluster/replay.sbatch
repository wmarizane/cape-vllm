#!/bin/bash
# Serve Qwen2.5-7B with vLLM on one GPU and replay a Mooncake trace subsample with AIPerf.
# Parameters come in as environment variables, e.g.
#   sbatch --export=ALL,TRACE=conversation,N=1000,SLOW=6,MODE=lru cluster/replay.sbatch
# MODE: lru (vLLM prefix caching, default eviction) | off (prefix caching disabled)
#       | cape | gd | freq | noleaf (CAPE and its ablations; needs cape_block_pool.patch)
# TP=2: tensor parallel over 2 GPUs; also pass --gres=gpu:rtx_6000:2 to sbatch.
# KV_BLOCKS: optional fixed number of 16-token KV blocks (--num-gpu-blocks-override).
# CALIB=1: ignore timestamps and keep 16 requests in flight, to measure prefill capacity.
#SBATCH -J cape-replay
#SBATCH -p bigTiger
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o /project/wkmrzane/cape/logs/%x-%j.out
set -euo pipefail
: "${TRACE:?}" "${N:?}" "${MODE:?}"; SLOW=${SLOW:-1}; CALIB=${CALIB:-0}; TP=${TP:-1}; KV_BLOCKS=${KV_BLOCKS:-}
source /project/wkmrzane/miniconda3/etc/profile.d/conda.sh
CAPE=/project/wkmrzane/cape
MODEL=Qwen/Qwen2.5-7B-Instruct
PORT=$((8000 + SLURM_JOB_ID % 1000))
SUFFIX=""; [ "$CALIB" = 1 ] && SUFFIX=_calib   # not $(... && ...): under set -e a false test there kills the job
NAME="${TRACE}_n${N}_x${SLOW}_tp${TP}_${MODE}${SUFFIX}_${SLURM_JOB_ID}"
OUT="$CAPE/results/$NAME"; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1
conda activate cape
VLLM_COMMIT=$(git -C "$CAPE/vllm" rev-parse HEAD)   # git only exists in the cape env on compute nodes
python "$CAPE/cluster/subsample.py" "$CAPE/data/${TRACE}_trace.jsonl" "$N" "$SLOW" "$OUT/trace.jsonl"

# Qwen2.5 is 32k native; its documented YaRN factor 4 covers the traces' longest requests (~127k).
case $MODE in
  lru) CACHE=--enable-prefix-caching ;;
  off) CACHE=--no-enable-prefix-caching ;;
  cape|gd|freq|noleaf) CACHE=--enable-prefix-caching
    grep -q CAPE_POLICIES "$CAPE/vllm/vllm/v1/core/block_pool.py" || { echo "CAPE patch not applied"; exit 1; } ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
export VLLM_CAPE_POLICY=lru; case $MODE in cape|gd|freq|noleaf) VLLM_CAPE_POLICY=$MODE ;; esac
EXTRA=(); [ -n "$KV_BLOCKS" ] && EXTRA=(--num-gpu-blocks-override "$KV_BLOCKS")
vllm serve "$MODEL" --port "$PORT" --seed 0 $CACHE --enable-prompt-tokens-details \
  --tensor-parallel-size "$TP" ${EXTRA[@]+"${EXTRA[@]}"} \
  --max-model-len 131072 --gpu-memory-utilization 0.90 \
  --hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000.0}}' \
  > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 "$OUT/server.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not ready after 15 min"; exit 1; }
curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_before.prom"

if [ "$CALIB" = 1 ]; then SCHED=(--no-fixed-schedule --concurrency 16 --request-count "$N"); else SCHED=(--fixed-schedule); fi
conda activate aiperf
aiperf profile -m "$MODEL" --tokenizer "$MODEL" -u "http://127.0.0.1:$PORT" \
  --endpoint-type completions --streaming \
  --custom-dataset-type mooncake-trace --input-file "$OUT/trace.jsonl" "${SCHED[@]}" \
  --extra-inputs ignore_eos:true --random-seed 42 \
  --request-timeout-seconds 3600 \
  --output-artifact-dir "$OUT/aiperf" > "$OUT/aiperf.log" 2>&1 || echo "aiperf exit $?"

curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_after.prom"
cat > "$OUT/meta.json" <<EOF
{"trace": "$TRACE", "n": $N, "slow": $SLOW, "mode": "$MODE", "calib": $CALIB, "tp": $TP, "kv_blocks": "$KV_BLOCKS", "model": "$MODEL",
 "vllm_commit": "$VLLM_COMMIT", "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)",
 "node": "$(hostname)", "job": "$SLURM_JOB_ID"}
EOF
grep -m1 -E "GPU KV cache size" "$OUT/server.log" || true
grep -m1 -E "CAPE eviction policy" "$OUT/server.log" || true
grep -E "CAPE fell back" "$OUT/server.log" | tail -1 || true
echo "RUN DONE $OUT"
