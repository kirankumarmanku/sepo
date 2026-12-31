#!/bin/bash
# SEPO ACL27 E6 queue for pod1 (approved by Kiran 2026-12-11).
# E6 (runbook priority 1): rebalanced-data SFT baseline + payoff-only
# GRPO (lambda=0), Negotiation v2 and Kuhn (IPD skipped per runbook).
# Per game, end to end, Kuhn first (runbook schedule Dec 15-18 Kuhn,
# Dec 18-21 Negotiation): rebalanced data gen -> SFT -> HF sync of
# adapter -> rebal_lam0 GRPO seed 0 -> HF sync -> eval all checkpoints
# at the game's SEPO lambdas -> rebalanced-SFT-alone eval -> (Kuhn)
# exact exploitability -> eval_results HF sync.
# Optional rebal_sepo arm NOT included (runbook: only if GPU allows;
# needs separate go-ahead).
# Notes vs runbook text: train.sft saves the adapter to
# <output-dir>/final_adapter (runbook assumed output-dir itself), so
# that path is what gets passed to GRPO/eval. No --hf-repo flag
# (runbook); instead the adapter is synced to a private HF repo via
# acl27/sync_hf.py like every other checkpoint (author approval
# 2026-12-05), under a renamed copy dir so the repo name is
# sft_gemma4_<game>_rebal_adapter, not "final_adapter".
# Training/data/HF-sync failure stops the queue; single eval failure
# is logged and the queue moves on. Nothing is overwritten: all
# output dirs are checked absent up front and helpers refuse
# existing dirs.
# Usage (repo root, nohup): bash acl27/queue_e6_pod1.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results outputs

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e6] $*" | tee -a "acl27/RUN_LOG_E6_POD1.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }
run_step() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Preflight: every output this queue will create must be absent.
for D in outputs/sft_gemma4_kuhn_rebal outputs/sft_gemma4_neg_gt_rebal \
         outputs/sft_gemma4_kuhn_rebal_adapter outputs/sft_gemma4_neg_gt_rebal_adapter \
         grpo_gemma4_kuhn_acl27_rebal_lam0_s0 grpo_gemma4_neg_gt_acl27_rebal_lam0_s0 \
         eval_results/gemma4_kuhn_acl27_rebal_sft_t08 \
         eval_results/gemma4_neg_gt_acl27_rebal_sft_t08; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
for D in eval_results/gemma4_kuhn_acl27_rebal_lam0_s0_*_t08 \
         eval_results/gemma4_neg_gt_acl27_rebal_lam0_s0_*_t08; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done

log "QUEUE START pod1 E6 (rebalanced SFT + lam0, Kuhn then Negotiation v2) git $(git rev-parse --short HEAD)"

# Rebalanced-SFT-alone eval: adapter only, no SFT merge (mirrors
# eval_gemma flags; eval_gemma's sft case would use the original SFT).
eval_rebal_sft() {  # usage: eval_rebal_sft <game> <adapter> <label>
  local G=$1 ADP=$2 LABEL=$3
  read LE LC LX <<< "${LAM[$G]}"
  local OUT=eval_results/$LABEL
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  python -m eval.eval_sepo --model $GEMMA --adapter "$ADP" --game $G \
    --episodes 16 --temperature 0.8 --max-tokens 512 --token-type-ids \
    --lambda-e $LE --lambda-c $LC --lambda-x $LX \
    --label "$LABEL" --output-dir "$OUT" --dump-episodes --seed 0 \
    2>&1 | tee "logs/$LABEL.log"
}

run_game() {  # usage: run_game <game> <data_dir> <sft_out> ; data/SFT cmds set by caller via functions
  local G=$1 DATA=$2 SFT_OUT=$3
  local S=${SHORT[$G]}
  local ADP=$SFT_OUT/final_adapter
  local RUN=grpo_gemma4_${S}_acl27_rebal_lam0_s0

  log "=== E6 $G: data gen ==="
  if [ -s "$DATA/train.jsonl" ]; then
    log "SKIP data gen $G: $DATA already exists (resume; not overwriting)"
  else
    "data_gen_$G" || { log "FAILED data gen $G - stopping queue"; exit 1; }
    log "DONE data gen $G -> $DATA"
  fi

  log "=== E6 $G: SFT ==="
  run_step bash -c "set -o pipefail; python -m train.sft --model $GEMMA --data-dir $DATA \
    --output-dir $SFT_OUT --epochs 3 --lr 2e-5 --lora-rank 32 \
    --max-length 512 --batch-size 2 --token-type-ids \
    2>&1 | tee logs/sft_gemma4_${S}_rebal.log"
  [ -d "$ADP" ] || { log "FAILED SFT $G: $ADP missing - stopping queue"; exit 1; }
  cp -r "$ADP" "outputs/sft_gemma4_${S}_rebal_adapter"
  sync_ckpt "outputs/sft_gemma4_${S}_rebal_adapter"

  log "=== E6 $G: rebal_lam0 GRPO seed 0 ==="
  run_step train_gemma $G rebal_lam0 0 0 0 0 "$ADP"
  sync_ckpt "$RUN"

  log "=== E6 $G: evals ==="
  run_eval env SFT_OVERRIDE="$ADP" bash -c "source acl27/run.sh; eval_all_ckpts $G $RUN --dump-episodes --seed 0"
  run_eval eval_rebal_sft $G "$ADP" gemma4_${S}_acl27_rebal_sft_t08

  if [ "$G" = kuhn ]; then
    for D in eval_results/gemma4_kuhn_acl27_rebal_*_t08; do
      [ -d "$D" ] && [ ! -e "$D/exploitability_exact.json" ] && \
        { python acl27/kuhn_exploitability.py --infoset "$D/metrics.json" > "$D/exploitability_exact.json" \
          || log "exact exploitability failed for $D"; }
    done
    log "E6 kuhn exact exploitability done"
  fi

  sync_ckpt eval_results
  log "E6 $G DONE (data, SFT, rebal_lam0, evals synced)"
}

# Data commands exactly per runbook E6 (C5 weight flags).
data_gen_kuhn() {
  python -m data.generate_kuhn --episodes-per-opponent 200 --seed 42 \
    --strategy-weights 0.80,0.10,0.08,0.02,0.00 \
    --output-dir sepo_sft_data_kuhn_rebal 2>&1 | tee logs/data_kuhn_rebal.log
}
data_gen_negotiation_gt() {
  python -m data.generate_neg_gtbench --episodes-per-opponent 200 --seed 42 \
    --strategy-weights 0.20,0.15,0.15,0.50 \
    --opponent-weights 0.15,0.15,0.15,0.30,0.25 \
    --output-dir sepo_sft_neg_gtbench_rebal 2>&1 | tee logs/data_neg_gt_rebal.log
}

run_game kuhn           sepo_sft_data_kuhn_rebal    outputs/sft_gemma4_kuhn_rebal
run_game negotiation_gt sepo_sft_neg_gtbench_rebal  outputs/sft_gemma4_neg_gt_rebal

log "QUEUE DONE pod1 E6 (rebalanced SFT + rebal_lam0, Kuhn + Negotiation v2; optional rebal_sepo not run)"
