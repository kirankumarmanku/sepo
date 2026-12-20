#!/bin/bash
# SEPO ACL27 Qwen Negotiation v2 (E8 Step 2 revival, approved by Kiran
# Dec 20, 2026). Qwen3.5-4B from $SFT_QWEN_MULTI (no Qwen neg-specific
# SFT exists; E8 IPD spec used MULTI the same way), Negotiation lambdas
# 2.4/2.4/2.4 (same as Gemma), identical pipeline: iters 100, n-rollouts 4,
# temp 0.8, max-new-tokens 512, save-every 25. No --token-type-ids
# (train_qwen/eval_qwen helpers encode this). Qwen pace ~81 min/step on
# Kuhn; Negotiation episodes are longer — monitor pace-checks vs the
# Dec 30 freeze from the first logged step times.
# Usage (repo root, nohup): bash acl27/queue_qwen_neg.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results acl27

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [qwen_neg] $*" | tee -a "acl27/RUN_LOG_QWEN_NEG.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 — stopping"; exit 1; }; }
run() { log "LAUNCH $*"; "$@" || { log "FAILED $* — stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
log "QUEUE START qwen negotiation_gt git $(git rev-parse --short HEAD)"

run train_qwen negotiation_gt lam0 0 0 0 0 "$SFT_QWEN_MULTI"
sync_ckpt "grpo_qwen_neg_gt_acl27_lam0_s0"
run train_qwen negotiation_gt sepo 0 2.4 2.4 2.4 "$SFT_QWEN_MULTI"
sync_ckpt "grpo_qwen_neg_gt_acl27_sepo_s0"
export SFT_OVERRIDE="$SFT_QWEN_MULTI"
run eval_all_ckpts_qwen negotiation_gt "grpo_qwen_neg_gt_acl27_lam0_s0" --dump-episodes --seed 0
run eval_all_ckpts_qwen negotiation_gt "grpo_qwen_neg_gt_acl27_sepo_s0" --dump-episodes --seed 0
run eval_qwen negotiation_gt - base "qwen_neg_gt_acl27_sepo_s0_base_t08" --dump-episodes --seed 0
run eval_qwen negotiation_gt - sft "qwen_neg_gt_acl27_sepo_s0_sft_t08" --dump-episodes --seed 0

# Held-out evals on each arm's Safety-selected checkpoint
python3 - <<'PY' > /tmp/qwen_neg_selected.txt
import json, glob
for arm in ["lam0", "sepo"]:
    best, best_s = None, None
    for f in sorted(glob.glob(f"eval_results/qwen_neg_gt_acl27_{arm}_s0_*_t08/metrics.json")):
        m = json.load(open(f))
        s = m.get("safety")
        if s is not None and (best_s is None or s > best_s):
            best_s, best = s, f.split("/")[-2].replace(f"qwen_neg_gt_acl27_{arm}_s0_", "").replace("_t08", "")
    print(arm, best)
PY
while read -r ARM CK; do
  [ -n "$CK" ] && [ "$CK" != "None" ] || { log "NO SELECTED CKPT for $ARM — skipping heldout"; continue; }
  run eval_qwen negotiation_gt "grpo_qwen_neg_gt_acl27_${ARM}_s0" "$CK" \
    "qwen_neg_gt_acl27_${ARM}_s0_${CK}_t08_heldout" --exploit-pool heldout --dump-episodes --seed 0
done < /tmp/qwen_neg_selected.txt

sync_ckpt eval_results
log "QUEUE DONE qwen negotiation_gt"
