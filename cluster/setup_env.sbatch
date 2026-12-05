#!/bin/bash
# One-time setup on the iTiger cluster: vLLM (editable, pinned) + AIPerf + model weights.
# Submit from /project/wkmrzane/cape:  sbatch cluster/setup_env.sbatch
#SBATCH -J cape-setup
#SBATCH -p bigTiger
#SBATCH --gres=gpu:rtx_5000:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o /project/wkmrzane/cape/logs/%x-%j.out
set -euo pipefail
source /project/wkmrzane/miniconda3/etc/profile.d/conda.sh
CAPE=/project/wkmrzane/cape
VLLM_TAG=v0.19.1      # commit b1388b1fbf5aaef47937fabe98931211684666a6
AIPERF_VERSION=0.13.0
MODEL=Qwen/Qwen2.5-7B-Instruct   # Llama-3.1-8B is gated and the HF account is not approved

# vLLM: editable checkout so the CAPE patch is a plain git diff; CUDA kernels come precompiled
# (block_pool.py and kv_cache_utils.py are pure Python, so nothing needs compiling).
conda env list | grep -q '^cape ' || conda create -y -n cape -c conda-forge --override-channels python=3.12
conda activate cape
command -v git >/dev/null || conda install -y -c conda-forge --override-channels git  # compute nodes have no git
[ -d "$CAPE/vllm" ] || git clone --depth 1 --branch "$VLLM_TAG" https://github.com/vllm-project/vllm.git "$CAPE/vllm"
# Take the kernels from the official release wheel: left to itself, VLLM_USE_PRECOMPILED picked a
# nightly wheel that was missing vllm/_C.abi3.so and _moe_C.abi3.so.
WHEEL_DIR="$CAPE/wheels"; mkdir -p "$WHEEL_DIR"
ls "$WHEEL_DIR"/vllm-0.19.1-*.whl >/dev/null 2>&1 || pip download --no-deps -d "$WHEEL_DIR" "vllm==${VLLM_TAG#v}"
cd "$CAPE/vllm" && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls "$WHEEL_DIR"/vllm-0.19.1-*.whl)" pip install -e .
python -c "import vllm._C, vllm._moe_C"  # fails loudly if the kernels are missing
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0), '| bf16 matmul ok', (torch.ones(8, 8, device='cuda', dtype=torch.bfloat16) @ torch.ones(8, 8, device='cuda', dtype=torch.bfloat16)).sum().item() == 512)"

# AIPerf in its own env: its dependencies clash with vLLM's.
conda env list | grep -q '^aiperf ' || conda create -y -n aiperf -c conda-forge --override-channels python=3.12
conda activate aiperf
pip install "aiperf==$AIPERF_VERSION"
aiperf --version || true

# Model weights into the shared HF cache (~15 GB). Download the whole repo: the replay jobs run
# with HF_HUB_OFFLINE=1, which rejects a snapshot missing any file (even README.md).
conda activate cape
python -c "from huggingface_hub import snapshot_download as d; print(d('$MODEL'))"
echo SETUP DONE
