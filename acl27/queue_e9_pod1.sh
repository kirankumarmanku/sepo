#!/bin/bash
# SEPO ACL27 E9 queue for pod1 (author decision 2026-12-12: stop E8,
# move Pod 1 to E9).
# E9 (runbook priority 2): Negotiation v2 (negotiation_gt) extra
# seeds 1 and 2, SEPO and lambda=0 -- 4 training runs. Gemma, from
# the original Negotiation SFT adapter (same as E1). Identical
# corrected pipeline via train_gemma helper: iters 100, n-rollouts 4,
# temp 0.8, max-new-tokens 512, save-every 25, lr 1e-5, beta 0.1.
# SEPO lambdas for Negotiation v2: 2.4/2.4/2.4. Seeds via --seed.
# Per seed: SEPO train -> HF sync -> eval all 4 checkpoints at SEPO
# lambdas (--dump-episodes --seed 0) -> lambda=0 train -> HF sync ->
# eval all 4 checkpoints -> eval-results HF sync.
# Training/HF-sync failure stops the queue; single eval failure is
# logged and the queue moves on. Nothing is overwritten: all output
# dirs and HF repos are checked absent up front and helpers refuse
# existing dirs.
# Smoke test (runbook 4.7) was run manually before this queue was
# launched; result logged in acl27/RUN_LOG_E9_POD1.md.
# Usage (repo root, nohup): bash acl27/queue_e9_pod1.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e9] $*" | tee -a "acl27/RUN_LOG_E9_POD1.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }
run_train() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Preflight: every output this queue will create must be absent.
for D in grpo_gemma4_neg_gt_acl27_sepo_s1 grpo_gemma4_neg_gt_acl27_lam0_s1 \
         grpo_gemma4_neg_gt_acl27_sepo_s2 grpo_gemma4_neg_gt_acl27_lam0_s2; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
for D in eval_results/gemma4_neg_gt_acl27_sepo_s1_*_t08 \
         eval_results/gemma4_neg_gt_acl27_lam0_s1_*_t08 \
         eval_results/gemma4_neg_gt_acl27_sepo_s2_*_t08 \
         eval_results/gemma4_neg_gt_acl27_lam0_s2_*_t08; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
# Preflight: HF repos must not already exist.
python3 - <<'PY' || { echo "HF preflight failed - refusing to start"; exit 1; }
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
api = HfApi()
for name in ["grpo_gemma4_neg_gt_acl27_sepo_s1", "grpo_gemma4_neg_gt_acl27_lam0_s1",
             "grpo_gemma4_neg_gt_acl27_sepo_s2", "grpo_gemma4_neg_gt_acl27_lam0_s2"]:
    try:
        api.repo_info(f"kirankumarmanku/{name}", repo_type="model")
    except RepositoryNotFoundError:
        print(f"absent kirankumarmanku/{name}")
        continue
    print(f"EXISTS kirankumarmanku/{name} - refusing to overwrite")
    raise SystemExit(1)
PY
# Preflight: disk headroom for 4 runs + evals (each neg run ~0.2G on
# disk; require 10G free to be safe).
FREE_GB=$(df -BG /workspace | awk 'NR==2 {gsub("G","",$4); print $4}')
[ "$FREE_GB" -ge 10 ] || { echo "only ${FREE_GB}G free - refusing to start"; exit 1; }
log "preflight ok: output dirs + HF repos absent, ${FREE_GB}G free"

log "QUEUE START pod1 E9 (Negotiation v2 seeds 1+2, sepo+lam0) git $(git rev-parse --short HEAD)"

for SEED in 1 2; do
  run_train train_gemma negotiation_gt sepo $SEED 2.4 2.4 2.4
  sync_ckpt "grpo_gemma4_neg_gt_acl27_sepo_s${SEED}"
  run_eval eval_all_ckpts negotiation_gt "grpo_gemma4_neg_gt_acl27_sepo_s${SEED}" --dump-episodes --seed 0

  run_train train_gemma negotiation_gt lam0 $SEED 0 0 0
  sync_ckpt "grpo_gemma4_neg_gt_acl27_lam0_s${SEED}"
  run_eval eval_all_ckpts negotiation_gt "grpo_gemma4_neg_gt_acl27_lam0_s${SEED}" --dump-episodes --seed 0

  sync_ckpt eval_results
  log "E9 seed $SEED DONE (sepo+lam0 trained, synced, evals synced)"
done

log "QUEUE DONE pod1 E9 (Negotiation v2 seeds 1+2 sepo+lam0, evals synced)"
