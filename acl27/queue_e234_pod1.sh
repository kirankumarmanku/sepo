#!/bin/bash
# SEPO ACL27 E2/E3/E4 queue for pod1 (IPD + Kuhn, Gemma).
# E2 Gemma Kuhn exact exploitability was already produced by the E1
# queue (exploitability_exact.json in all 10 gemma4_kuhn_acl27_* dirs,
# verified 2026-12-07) — nothing to redo here for E2.
# This queue: E3 held-out + best-response evals (IPD, Kuhn), then
# E4 seed replicates: IPD s1 (sepo+lam0), Kuhn s1 (sepo+lam0).
# Training/sync failures stop the queue; single eval failures are
# logged and the queue moves on (runbook: fail -> log -> next item).
# Usage (repo root, nohup): bash acl27/queue_e234_pod1.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results acl27

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e234] $*" | tee -a "acl27/RUN_LOG_E234_POD1.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_train() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
log "QUEUE START pod1 E3(IPD,Kuhn)+E4(IPD s1,Kuhn s1) git $(git rev-parse --short HEAD)"

# Safety-selected checkpoints from E1 evals (verified 2026-12-07):
# IPD sepo: step_0050 (Safety 1.740); IPD lam0: step_0025 (1.275)
# Kuhn sepo: step_0025 (-0.923); Kuhn lam0: step_0050 (-0.870)

# ---------- E3 IPD held-out (6 conditions) ----------
run_eval eval_gemma ipd - base gemma4_ipd_acl27_sepo_s0_base_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma ipd - sft gemma4_ipd_acl27_sepo_s0_sft_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_sepo_s0 step_0050 gemma4_ipd_acl27_sepo_s0_step_0050_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_sepo_s0 final gemma4_ipd_acl27_sepo_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_lam0_s0 step_0025 gemma4_ipd_acl27_lam0_s0_step_0025_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_lam0_s0 final gemma4_ipd_acl27_lam0_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0

# ---------- E3 IPD best response (family of 17, selected ckpts) ----------
# Code C3 puts all 17 candidates in the exploiter pool for one eval;
# per-candidate results are recoverable from episodes.jsonl.gz.
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_sepo_s0 step_0050 gemma4_ipd_acl27_sepo_s0_step_0050_t08_br --exploit-pool br --dump-episodes --seed 0
run_eval eval_gemma ipd grpo_gemma4_ipd_acl27_lam0_s0 step_0025 gemma4_ipd_acl27_lam0_s0_step_0025_t08_br --exploit-pool br --dump-episodes --seed 0

# ---------- E3 Kuhn held-out (6 conditions) ----------
run_eval eval_gemma kuhn - base gemma4_kuhn_acl27_sepo_s0_base_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma kuhn - sft gemma4_kuhn_acl27_sepo_s0_sft_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_sepo_s0 step_0025 gemma4_kuhn_acl27_sepo_s0_step_0025_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_sepo_s0 final gemma4_kuhn_acl27_sepo_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_lam0_s0 step_0050 gemma4_kuhn_acl27_lam0_s0_step_0050_t08_heldout --exploit-pool heldout --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_lam0_s0 final gemma4_kuhn_acl27_lam0_s0_final_t08_heldout --exploit-pool heldout --dump-episodes --seed 0

# ---------- E3 Kuhn exact best response (per-condition BR table) ----------
run_eval eval_gemma kuhn - base gemma4_kuhn_acl27_sepo_s0_base_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_sepo_s0_base_t08/exploitability_exact.json --dump-episodes --seed 0
run_eval eval_gemma kuhn - sft gemma4_kuhn_acl27_sepo_s0_sft_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_sepo_s0_sft_t08/exploitability_exact.json --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_sepo_s0 step_0025 gemma4_kuhn_acl27_sepo_s0_step_0025_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_sepo_s0_step_0025_t08/exploitability_exact.json --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_sepo_s0 final gemma4_kuhn_acl27_sepo_s0_final_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_sepo_s0_final_t08/exploitability_exact.json --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_lam0_s0 step_0050 gemma4_kuhn_acl27_lam0_s0_step_0050_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_lam0_s0_step_0050_t08/exploitability_exact.json --dump-episodes --seed 0
run_eval eval_gemma kuhn grpo_gemma4_kuhn_acl27_lam0_s0 final gemma4_kuhn_acl27_lam0_s0_final_t08_br --exploit-pool br --br-table eval_results/gemma4_kuhn_acl27_lam0_s0_final_t08/exploitability_exact.json --dump-episodes --seed 0

sync_ckpt eval_results
log "E3 POD1 DONE (IPD+Kuhn heldout/BR evals synced)"

# ---------- E4 IPD seed 1 ----------
run_train train_gemma ipd sepo 1 2.4 1.0 1.8
sync_ckpt grpo_gemma4_ipd_acl27_sepo_s1
run_train train_gemma ipd lam0 1 0 0 0
sync_ckpt grpo_gemma4_ipd_acl27_lam0_s1
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_sepo_s1 --dump-episodes --seed 0
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_lam0_s1 --dump-episodes --seed 0
sync_ckpt eval_results
log "E4 IPD s1 DONE"

# ---------- E4 Kuhn seed 1 ----------
run_train train_gemma kuhn sepo 1 1.5 2.4 0.0
sync_ckpt grpo_gemma4_kuhn_acl27_sepo_s1
run_train train_gemma kuhn lam0 1 0 0 0
sync_ckpt grpo_gemma4_kuhn_acl27_lam0_s1
run_eval eval_all_ckpts kuhn grpo_gemma4_kuhn_acl27_sepo_s1 --dump-episodes --seed 0
run_eval eval_all_ckpts kuhn grpo_gemma4_kuhn_acl27_lam0_s1 --dump-episodes --seed 0
for D in eval_results/gemma4_kuhn_acl27_*_s1_*_t08; do
  [ -d "$D" ] && python acl27/kuhn_exploitability.py --infoset "$D/metrics.json" > "$D/exploitability_exact.json" || log "exact exploitability failed for $D"
done
sync_ckpt eval_results
log "QUEUE DONE pod1 E3 + E4(IPD s1, Kuhn s1)"
