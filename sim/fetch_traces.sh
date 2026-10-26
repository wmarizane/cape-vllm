#!/usr/bin/env bash
# Download the Mooncake FAST'25 traces into ../data/ (git-ignored).
# Pinned to a commit and checked by SHA-256 so every run uses the same bytes.
set -euo pipefail
COMMIT=3cca71daccf2a7afb8fe3f0295358f70e3a69fdb  # kvcache-ai/Mooncake, 2025-02-21
BASE=https://raw.githubusercontent.com/kvcache-ai/Mooncake/$COMMIT/FAST25-release/traces
DATA="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA"
while read -r sum name; do
  [ -f "$DATA/$name" ] || curl -fsSL -o "$DATA/$name" "$BASE/$name"
  echo "$sum  $DATA/$name" | shasum -a 256 -c -
done <<EOF
b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df conversation_trace.jsonl
48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71 toolagent_trace.jsonl
EOF
