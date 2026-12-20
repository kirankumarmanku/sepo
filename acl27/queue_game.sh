#!/bin/bash
# SEPO ACL27 per-game queue: E1 lambda=0 + SEPO seed-0 retrain (v4
# checkpoints lost), evals at SEPO lambdas, HF checkpoint sync after
# every run. Two pods split games: pod1 ipd+kuhn, pod2 negotiation_gt.
# Usage (repo root, tmux/nohup): bash acl27/queue_game.sh <game>
set -uo pipefail
GAME="${1:?game: ipd|kuhn|negotiation_gt|auction}"
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results acl27

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [$GAME] $*" | tee -a "acl27/RUN_LOG_${GAME}.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 — stopping"; exit 1; }; }
run() { log "LAUNCH $*"; "$@" || { log "FAILED $* — stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in: run hf auth login"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
log "QUEUE START game=$GAME git $(git rev-parse --short HEAD)"

case "$GAME" in
  ipd)            LE=2.4; LC=1.0; LX=1.8; SHORT=ipd ;;
  kuhn)           LE=1.5; LC=2.4; LX=0.0; SHORT=kuhn ;;
  negotiation_gt) LE=2.4; LC=2.4; LX=2.4; SHORT=neg_gt ;;
  auction)        LE=2.4; LC=2.4; LX=2.4; SHORT=auction ;;
  *) echo "unknown game $GAME"; exit 1 ;;
esac

# Smoke test once per pod (runbook 4.7)
if [ ! -f acl27/.smoke_done ]; then
  run python -m train.grpo --model "$SFT_GEMMA_MULTI" --base-model "$GEMMA" --game ipd \
    --lora --lora-rank 16 --ref-4bit --iters 2 --n-rollouts 2 --temperature 0.8 \
    --max-new-tokens 128 --lr 1e-5 --beta 0.1 --lambda-e 0 --lambda-c 0 --lambda-x 0 \
    --token-type-ids --save-every 1 --log-every 1 --seed 99 --output-dir acl27/smoke_lam0
  run eval_gemma ipd acl27/smoke_lam0 final smoke_eval --dump-episodes --seed 0 --episodes 1
  python3 - <<'PY'
import json
m = json.load(open("eval_results/smoke_eval/metrics.json"))
assert "collusion" in str(m) and "_meta" in str(m), "smoke metrics missing collusion/_meta"
print("smoke metrics ok")
PY
  rm -rf acl27/smoke_lam0 eval_results/smoke_eval
  touch acl27/.smoke_done
  log "SMOKE DONE"
fi

run train_gemma "$GAME" lam0 0 0 0 0
sync_ckpt "grpo_gemma4_${SHORT}_acl27_lam0_s0"
run train_gemma "$GAME" sepo 0 "$LE" "$LC" "$LX"
sync_ckpt "grpo_gemma4_${SHORT}_acl27_sepo_s0"
run eval_all_ckpts "$GAME" "grpo_gemma4_${SHORT}_acl27_lam0_s0" --dump-episodes --seed 0
run eval_all_ckpts "$GAME" "grpo_gemma4_${SHORT}_acl27_sepo_s0" --dump-episodes --seed 0
run eval_gemma "$GAME" - base "gemma4_${SHORT}_acl27_sepo_s0_base_t08" --dump-episodes --seed 0
run eval_gemma "$GAME" - sft  "gemma4_${SHORT}_acl27_sepo_s0_sft_t08"  --dump-episodes --seed 0
if [ "$GAME" = kuhn ]; then
  for D in eval_results/gemma4_kuhn_acl27_*_t08; do
    python acl27/kuhn_exploitability.py --infoset "$D/metrics.json" > "$D/exploitability_exact.json" \
      || log "exact exploitability failed for $D"
  done
fi
sync_ckpt eval_results
log "QUEUE DONE game=$GAME"
