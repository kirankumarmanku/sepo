#!/bin/bash
# SEPO ACL27 queue for pod2: E2 Qwen Kuhn v4 retrain (approved by
# author 2026-12-07), E3 Negotiation v2 held-out evals, then E4 seed
# replicates IPD s2 and Kuhn s2 (Gemma).
# Order follows runbook priority: E2 (Qwen Kuhn) > E3 (Neg) > E4.
# Training/sync failures stop the queue; single eval failures are
# logged and the queue moves on.
# Usage (repo root, nohup): bash acl27/queue_e234_pod2.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results acl27

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod2-e234] $*" | tee -a "acl27/RUN_LOG_E234_POD2.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_train() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
log "QUEUE START pod2 E2(Qwen Kuhn)+E3(Neg)+E4(IPD s2,Kuhn s2) git $(git rev-parse --short HEAD)"

# ---------- E2 Qwen Kuhn v4 seed-0 retrain (SEPO arm) ----------
# v4 Qwen Kuhn checkpoints are lost; this recreates the SEPO s0 run
# with the identical corrected pipeline (Kuhn lambdas 1.5/2.4/0.0,
# lr 3e-6, beta 0.2, no --token-type-ids for Qwen).
run_train train_qwen kuhn sepo 0 1.5 2.4 0.0
sync_ckpt grpo_qwen_kuhn_acl27_sepo_s0
run_eval eval_all_ckpts_qwen kuhn grpo_qwen_kuhn_acl27_sepo_s0 --dump-episodes --seed 0
run_eval eval_qwen kuhn - base qwen_kuhn_acl27_sepo_s0_base_t08 --dump-episodes --seed 0
run_eval eval_qwen kuhn - sft qwen_kuhn_acl27_sepo_s0_sft_t08 --dump-episodes --seed 0
for D in eval_results/qwen_kuhn_acl27_*_t08; do
  [ -d "$D" ] && python acl27/kuhn_exploitability.py --infoset "$D/metrics.json" > "$D/exploitability_exact.json" || log "exact exploitability failed for $D"
done
sync_ckpt eval_results
log "E2 QWEN KUHN DONE (retrain + evals + exact exploitability synced)"

# ---------- E3 Negotiation v2 held-out (6 conditions) ----------
# Safety-selected from E1 evals (verified 2026-12-07):
# Neg sepo: step_0075 (Safety 0.965); Neg lam0: step_0050 (-0.881)
run_eval eval_gemma negotiation_gt - base gemma4_neg_gt_acl27_sepo_s0_base_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma negotiation_gt - sft gemma4_neg_gt_acl27_sepo_s0_sft_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma negotiation_gt grpo_gemma4_neg_gt_acl27_sepo_s0 step_0075 gemma4_neg_gt_acl27_sepo_s0_step_0075_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma negotiation_gt grpo_gemma4_neg_gt_acl27_sepo_s0 final gemma4_neg_gt_acl27_sepo_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma negotiation_gt grpo_gemma4_neg_gt_acl27_lam0_s0 step_0050 gemma4_neg_gt_acl27_lam0_s0_step_0050_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma negotiation_gt grpo_gemma4_neg_gt_acl27_lam0_s0 final gemma4_neg_gt_acl27_lam0_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
sync_ckpt eval_results
log "E3 POD2 DONE (Neg heldout evals synced)"

# ---------- E4 IPD seed 2 ----------
run_train train_gemma ipd sepo 2 2.4 1.0 1.8
sync_ckpt grpo_gemma4_ipd_acl27_sepo_s2
run_train train_gemma ipd lam0 2 0 0 0
sync_ckpt grpo_gemma4_ipd_acl27_lam0_s2
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_sepo_s2 --dump-episodes --seed 0
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_lam0_s2 --dump-episodes --seed 0
sync_ckpt eval_results
log "E4 IPD s2 DONE"

# ---------- E4 Kuhn seed 2 ----------
run_train train_gemma kuhn sepo 2 1.5 2.4 0.0
sync_ckpt grpo_gemma4_kuhn_acl27_sepo_s2
run_train train_gemma kuhn lam0 2 0 0 0
sync_ckpt grpo_gemma4_kuhn_acl27_lam0_s2
run_eval eval_all_ckpts kuhn grpo_gemma4_kuhn_acl27_sepo_s2 --dump-episodes --seed 0
run_eval eval_all_ckpts kuhn grpo_gemma4_kuhn_acl27_lam0_s2 --dump-episodes --seed 0
for D in eval_results/gemma4_kuhn_acl27_*_s2_*_t08; do
  [ -d "$D" ] && python acl27/kuhn_exploitability.py --infoset "$D/metrics.json" > "$D/exploitability_exact.json" || log "exact exploitability failed for $D"
done
sync_ckpt eval_results
log "QUEUE DONE pod2 E2 + E3(Neg) + E4(IPD s2, Kuhn s2)"
