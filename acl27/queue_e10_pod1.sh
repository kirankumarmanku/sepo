#!/bin/bash
# SEPO ACL27 E10 queue for pod1 (stretch; chained behind E9 by
# acl27/wait_e9_then_e10.sh under the standing auto-start rule).
# E10 (runbook): post-normalization group weighting on IPD. Depends
# on code change C6 (--group-weight-mode lambda in train/grpo.py):
# multiply each group's normalized advantages by a pool weight after
# normalization -- train 1.0, exploiter lam_e/max(lam), collusive
# lam_c/max(lam). Default "none" is byte-identical original behavior.
# Runbook: skip if not started by Dec 20. This script re-checks the
# date gate at start and refuses to run on/after 2026-12-20 UTC.
# Stages: date gate -> preflight (outputs + HF repo absent) ->
# install C6 (staged file acl27/c6_grpo.py copied over
# train/grpo.py, original backed up to acl27/grpo_pre_c6_backup.py;
# installed only now, after E9 has finished, so E9 never ran new
# code) -> py_compile + CPU weight-arithmetic test -> smoke test
# with --group-weight-mode lambda (runbook 4.7 shape, SEPO lambdas)
# + smoke eval -> train_gemma ipd gw 0 2.4 1.0 1.8 with the new flag
# -> HF sync -> eval all checkpoints (--dump-episodes --seed 0) ->
# eval-results HF sync.
# Output naming per runbook 3.3: arm "gw", so
# grpo_gemma4_ipd_acl27_gw_s0 and
# eval_results/gemma4_ipd_acl27_gw_s0_<ckpt>_t08.
# Training/HF-sync/smoke failure stops the queue; single eval
# failure is logged and the queue moves on. E11 is NOT started by
# this script under any circumstances.
# Usage (repo root, nohup): bash acl27/queue_e10_pod1.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e10] $*" | tee -a "acl27/RUN_LOG_E10_POD1.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }
run_step() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Date gate (runbook: skip E10 if not started by Dec 20).
TODAY_UTC=$(date -u +%F)
if [[ ! "$TODAY_UTC" < "2026-12-20" ]]; then
  log "E10 SKIPPED: start date $TODAY_UTC is not before 2026-12-20 (runbook gate)"
  exit 0
fi

# Preflight: every output this queue will create must be absent.
for D in grpo_gemma4_ipd_acl27_gw_s0; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
for D in eval_results/gemma4_ipd_acl27_gw_s0_*_t08; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
python3 - <<'PY' || { echo "HF preflight failed - refusing to start"; exit 1; }
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
api = HfApi()
try:
    api.repo_info("kirankumarmanku/grpo_gemma4_ipd_acl27_gw_s0", repo_type="model")
except RepositoryNotFoundError:
    print("absent kirankumarmanku/grpo_gemma4_ipd_acl27_gw_s0")
else:
    print("EXISTS kirankumarmanku/grpo_gemma4_ipd_acl27_gw_s0 - refusing to overwrite")
    raise SystemExit(1)
PY
FREE_GB=$(df -BG /workspace | awk 'NR==2 {gsub("G","",$4); print $4}')
[ "$FREE_GB" -ge 5 ] || { echo "only ${FREE_GB}G free - refusing to start"; exit 1; }
log "preflight ok: outputs + HF repo absent, ${FREE_GB}G free, date gate passed ($TODAY_UTC)"

log "QUEUE START pod1 E10 (IPD group weighting, gw s0) git $(git rev-parse --short HEAD)"

# --- Install C6 (only now that E9 is finished) ---
if grep -q "group-weight-mode" train/grpo.py; then
  log "C6 already present in train/grpo.py - skipping install"
else
  [ -s acl27/c6_grpo.py ] || { log "FAILED C6 install: acl27/c6_grpo.py missing - stopping"; exit 1; }
  if [ ! -e acl27/grpo_pre_c6_backup.py ]; then
    cp train/grpo.py acl27/grpo_pre_c6_backup.py
    log "backed up pre-C6 train/grpo.py to acl27/grpo_pre_c6_backup.py"
  fi
  cp acl27/c6_grpo.py train/grpo.py
  log "C6 installed: acl27/c6_grpo.py -> train/grpo.py"
fi
run_step python -m py_compile train/grpo.py
run_step python3 - <<'PY'
import numpy as np
def apply_weight(adv, pool, le, lc, lx, mode):
    if mode == "lambda":
        lam_max = max(le, lc, lx)
        denom = lam_max if lam_max > 0 else 1.0
        pool_weight = {"train": 1.0, "exploiter": le / denom, "collusive": lc / denom}[pool]
        adv = adv * pool_weight
    return adv
adv = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
assert np.allclose(apply_weight(adv.copy(), "train", 2.4, 1.0, 1.8, "lambda"), adv)
assert np.allclose(apply_weight(adv.copy(), "exploiter", 2.4, 1.0, 1.8, "lambda"), adv)
assert np.allclose(apply_weight(adv.copy(), "collusive", 2.4, 1.0, 1.8, "lambda"), adv * (1.0 / 2.4))
assert np.array_equal(apply_weight(adv.copy(), "collusive", 2.4, 1.0, 1.8, "none"), adv)
assert np.allclose(apply_weight(adv.copy(), "exploiter", 0, 0, 0, "lambda"), np.zeros_like(adv))
assert np.allclose(apply_weight(adv.copy(), "train", 0, 0, 0, "lambda"), adv)
print("C6 weight arithmetic: all assertions pass (IPD weights train 1.0, exploiter 1.0, collusive 0.4167)")
PY

# --- Smoke test with the new flag (runbook 4.7 shape) ---
rm -rf acl27/smoke_gw eval_results/smoke_gw_eval
run_step bash -c "set -o pipefail; python -m train.grpo --model $SFT_GEMMA_MULTI --base-model $GEMMA --game ipd \
  --lora --lora-rank 16 --ref-4bit --iters 2 --n-rollouts 2 --temperature 0.8 \
  --max-new-tokens 128 --lr 1e-5 --beta 0.1 --lambda-e 2.4 --lambda-c 1.0 --lambda-x 1.8 \
  --group-weight-mode lambda \
  --token-type-ids --save-every 1 --log-every 1 --seed 99 --output-dir acl27/smoke_gw \
  2>&1 | tee logs/smoke_gw.log"
grep -q "Step" logs/smoke_gw.log || { log "FAILED smoke: no Step lines in logs/smoke_gw.log - stopping"; exit 1; }
run_step eval_gemma ipd acl27/smoke_gw final smoke_gw_eval --dump-episodes --episodes 1
python3 - <<'PY' || { log "FAILED smoke eval metrics check - stopping"; exit 1; }
import json
with open("eval_results/smoke_gw_eval/metrics.json") as f:
    d = json.load(f)
m = d["ipd"]
for k in ["collusion", "coop_rate_train"]:
    assert k in m, f"missing {k} in ipd metrics"
assert "_meta" in d, "missing top-level _meta"
print("smoke eval metrics ok: collusion/coop_rate_train present, top-level _meta present")
PY
rm -rf acl27/smoke_gw eval_results/smoke_gw_eval
log "smoke test (group-weight-mode lambda) passed; smoke dirs removed"

# --- E10 train: train_gemma ipd gw 0 2.4 1.0 1.8 + new flag ---
train_gemma_gw() {
  local OUT=grpo_gemma4_ipd_acl27_gw_s0
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  python -m train.grpo --model "$SFT_GEMMA_MULTI" --base-model $GEMMA --game ipd \
    --lora --lora-rank 16 --ref-4bit --iters 100 --n-rollouts 4 \
    --temperature 0.8 --max-new-tokens 512 --lr 1e-5 --beta 0.1 \
    --lambda-e 2.4 --lambda-c 1.0 --lambda-x 1.8 --group-weight-mode lambda \
    --token-type-ids --save-every 25 --log-every 5 --seed 0 \
    --output-dir "$OUT" 2>&1 | tee "logs/$OUT.log"
}
run_step train_gemma_gw
sync_ckpt grpo_gemma4_ipd_acl27_gw_s0
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_gw_s0 --dump-episodes --seed 0
sync_ckpt eval_results

log "QUEUE DONE pod1 E10 (IPD gw s0 trained, synced, evals synced; E11 not run)"
