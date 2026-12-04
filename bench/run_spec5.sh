#!/usr/bin/env bash
# DeepSeek-V4.1-Flash 实测启动脚本（8 × Ascend950DT，DP8/TP1/EP8 + Engram offload）
# 与官方 950DT 单机命令一致；唯一差别是 num_speculative_tokens=5（7 不合法：n_predict=5）。
#
#   MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
#   SPEC_TOKENS=5 GRAPH=1 CPU_BIND=false KV_POOL=1 bash run_spec5.sh
#
# 开关:
#   GRAPH=0      退化为 --enforce-eager（截图/调试用，性能会差数倍）
#   CPU_BIND=1   打开 enable_cpu_binding（本容器会因 cpuset 不匹配在 HCCL 建链时崩，见报告 §2）
#   KV_POOL=0    关掉 Mooncake KV 池（对照实验用）
set -uo pipefail

MODEL=${MODEL_DIR:?set MODEL_DIR to the checkpoint directory}
PORT=${PORT:-8100}
SPEC_TOKENS=${SPEC_TOKENS:-5}
GRAPH=${GRAPH:-1}
CPU_BIND=${CPU_BIND:-false}
KV_POOL=${KV_POOL:-1}
RUN_DIR=${RUN_DIR:-./logs/run_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN_DIR"

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=0
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}
export ASCEND_GLOBAL_LOG_LEVEL=2

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 2>/dev/null || \
  source /usr/local/Ascend/nnal/atb/set_env.sh

if [ "$KV_POOL" = "1" ]; then
  export MOONCAKE_CONFIG_PATH=${MOONCAKE_CONFIG_PATH:-./mooncake.json}
  KV_ARGS=(--kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0"}}')
else
  KV_ARGS=()
fi
if [ "$GRAPH" = "1" ]; then GRAPH_ARGS=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'); else GRAPH_ARGS=(--enforce-eager); fi
SPEC_CONFIG=$(printf '{"method":"dspark","num_speculative_tokens":%s,"enforce_eager":false}' "$SPEC_TOKENS")
ADD_CONF=$(printf '{"enable_cpu_binding": %s, "multistream_engram_overlap": true, "multistream_overlap_shared_expert": true, "multistream_dsv4_dsa_overlap": true, "combine_quant_mode": 4}' "$CPU_BIND")

echo "=== launch $(date -Is) RUN_DIR=$RUN_DIR spec=$SPEC_TOKENS graph=$GRAPH cpu_bind=$CPU_BIND kv_pool=$KV_POOL ==="
exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port "$PORT" \
  --served-model-name "${SERVED_NAME:-dsv41}" \
  --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
  --max-model-len "${MAX_MODEL_LEN:-32768}" --max-num-batched-tokens 4096 --max-num-seqs "${MAX_NUM_SEQS:-64}" \
  --gpu-memory-utilization 0.90 --block-size 128 \
  --quantization deepseek_v4_fp8 --tokenizer-mode deepseek_v41 --trust-remote-code \
  "${GRAPH_ARGS[@]}" \
  --speculative-config "$SPEC_CONFIG" \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  "${KV_ARGS[@]}" \
  --additional-config "$ADD_CONF"
