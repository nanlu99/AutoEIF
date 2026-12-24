#!/bin/bash
# Local-model collection: serve ONE model with vLLM on loopback inside this job, collect the listed arms, exit.
# Adapt partition, GPU type, paths and environments to your site. Resumable (finished slot files are skipped).
# Needs: REPO (repository root), VPY (python with vLLM), APY (python with the autoeif dependencies), MODELS_DIR (local model copies),
# UR_DIR (work directory with requests/ built by `ur.py build`).
# Run `mkdir -p unified_run/logs` in the submit directory before sbatch (or pass -o PATH): Slurm opens the -o file before the script runs.
#   sbatch -p YOUR_GPU_PARTITION --array=0-3 --export=ALL,MODEL=qwen27b,ARMS=C2,NSHARD=4 -t 12:00:00 serve_collect.sbatch
# (a bare sbatch --export value cannot hold commas: use ARMS=D-P1+D-P5R+C2 with '+' separators)
#SBATCH -J ur
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o unified_run/logs/%x-%A_%a.out
set -uo pipefail
REPO="${REPO:?set REPO to the repository root}"
export UR_DIR="${UR_DIR:-$PWD/unified_run}"
UR=$UR_DIR; mkdir -p "$UR/logs"
VPY="${VPY:?python with vLLM}"
APY="${APY:?python with the autoeif dependencies}"
HL="${MODELS_DIR:?directory with the local model copies}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
MODEL="${MODEL:?}"; ARMS="${ARMS:?}"; ARMS="${ARMS//+/,}"
NSHARD="${NSHARD:-1}"; SHARD_K="${SLURM_ARRAY_TASK_ID:-0}"
EXTRA=(); TP=1
case "$MODEL" in
  qwen27b)  MD="$HL/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"; SERVED=Qwen3.8-27B; MAXLEN=155648; EXTRA=(--reasoning-parser qwen3);;
  llama8b)  MD="$HL/Llama-3.1-8B-Instruct/0e9e39f249a16976918f6564b8830bc894c89659"; SERVED=Llama-3.1-8B-Instruct; MAXLEN=40960;;
  llama70b) MD="$HL/Llama-3.1-70B-Instruct/1605565b47bb9346c5515c34102e054115b4f98b"; SERVED=Llama-3.1-70B-Instruct; MAXLEN=40960; TP=4;;
  *) echo "bad MODEL"; exit 2;;
esac
SEQS="${SEQS:-48}"
TAG="$MODEL-${SLURM_JOB_ID}"
umask 077
KEYF="$UR/logs/$TAG.key"; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEYF"
PORT=$(( 20000 + RANDOM % 20000 ))
echo "[job] $(date -u +%FT%TZ) job=$SLURM_JOB_ID model=$MODEL arms=$ARMS shard=$SHARD_K/$NSHARD node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s)
unset PYTHONPATH  # keep the vLLM env free of other package paths
"$VPY" -m vllm.entrypoints.openai.api_server --model "$MD" --served-model-name "$SERVED" \
  --dtype bfloat16 --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --tensor-parallel-size $TP \
  --gpu-memory-utilization 0.90 --seed 0 --enforce-eager --generation-config vllm "${EXTRA[@]}" \
  --host 127.0.0.1 --port "$PORT" --api-key "$(cat $KEYF)" > "$UR/logs/vllm-$TAG.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; rm -f "$KEYF"' EXIT
trap 'echo "SIGTERM $(date -Is)"; kill $SERVER 2>/dev/null; rm -f "$KEYF"; exit 143' TERM
for _ in $(seq 1 480); do
  curl -sf -H "Authorization: Bearer $(cat $KEYF)" "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM died"; tail -30 "$UR/logs/vllm-$TAG.log"; exit 1; }
  sleep 5
done
echo "server up after $(( $(date +%s) - T0 )) s"
VV=$("$VPY" -c "import vllm;print(vllm.__version__)")
PYTHONPATH="$REPO/src" "$APY" "$REPO/experiments/module_replacement/unified_rerun/ur.py" collect --model "$MODEL" --arms "$ARMS" \
  --shard "$SHARD_K/$NSHARD" --base-url "http://127.0.0.1:$PORT/v1" --key-file "$KEYF" --vllm-version "$VV" \
  --concurrency "$SEQS" ${LIMIT:+--limit $LIMIT} &
CL=$!; wait $CL; RC=$?
echo "=== client rc=$RC elapsed $(( $(date +%s) - T0 )) s"
exit $RC
