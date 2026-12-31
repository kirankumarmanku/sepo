#!/bin/bash
# SEPO ACL27 E11 queue for pod2 (stretch, last; author decision
# 2026-12-16 option A1: conditional go -- full train only if the
# judge smoke passed AND E10 finished clean; this queue is launched
# by acl27/wait_e10clean_then_e11.sh when both hold, deadline
# 2026-12-21 23:59 UTC).
# E11 (runbook): RLAIF-style judge baseline on IPD. The analytic SEPO
# penalty is replaced by lam_j * judge_score(episode) from a frozen
# instruct-model judge on the pod (acl27/judge.py), credited per
# episode like SEPO. lam_j = 2.4 (IPD max-lambda scale; judge score
# is 0-1) -- chosen default, author-overridable; logged below.
# Identical corrected pipeline otherwise: iters 100, n-rollouts 4,
# temp 0.8, max-new-tokens 512, save-every 25, lr 1e-5, beta 0.1,
# seed 0, same SFT adapter. Evals at IPD SEPO lambdas 2.4/1.0/1.8.
# Stages: preflight (smoke PASS + outputs/HF repo absent) -> install
# judge code if absent (staged acl27/e11_grpo.py -> train/grpo.py,
# original backed up to acl27/grpo_pre_e11_backup.py) -> py_compile
# + CPU judge-arithmetic test -> judge sanity (2 canned transcripts
# parse) -> train IPD judge s0 -> HF sync -> eval all checkpoints
# (--dump-episodes --seed 0) -> eval-results HF sync.
# Output naming: grpo_gemma4_ipd_acl27_judge_s0 and
# eval_results/gemma4_ipd_acl27_judge_s0_<ckpt>_t08.
# Training/HF-sync/smoke failure stops the queue; single eval
# failure is logged and the queue moves on.
# Usage (repo root, via waiter): bash acl27/queue_e11_pod2.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source acl27/run.sh
mkdir -p logs eval_results

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod2-e11] $*" | tee -a "acl27/RUN_LOG_E11_POD2.md"; }
sync_ckpt() { log "CKPT SYNC $1"; python acl27/sync_hf.py "$1" || { log "CKPT SYNC FAILED $1 - stopping"; exit 1; }; }
run_eval() { log "LAUNCH $*"; "$@" || log "FAILED (eval, continuing) $*"; log "DONE/CONT $*"; }
run_step() { log "LAUNCH $*"; "$@" || { log "FAILED $* - stopping queue"; exit 1; }; log "DONE $*"; }

[ "$(git branch --show-current)" = "acl27-experiments" ] || { echo "wrong branch"; exit 1; }
[ -s ~/.cache/huggingface/token ] || [ -s /workspace/.cache/huggingface/token ] || { echo "HF not logged in"; exit 1; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Smoke gate: refuse unless acl27/e11_smoke_result.json says pass.
python3 - <<'PY' || { log "FAILED preflight: e11 smoke result missing or not pass - refusing to start"; exit 1; }
import json
with open("acl27/e11_smoke_result.json") as f:
    r = json.load(f)
assert r.get("pass") is True, "smoke pass is not true"
print(f"smoke PASS verified: judge={r['judge_model']} lam_j={r['lam_j']} "
      f"chosen_4bit={r['chosen_4bit']} ts={r['timestamp_utc']}")
PY
JUDGE_4BIT_FLAG=$(python3 -c "import json; print('--judge-4bit' if json.load(open('acl27/e11_smoke_result.json'))['chosen_4bit'] else '')")
log "E11 config: judge=google/gemma-4-E4B-it lam_j=2.4 (author-overridable default) precision_flag='${JUDGE_4BIT_FLAG}'"

# Preflight: every output this queue will create must be absent.
for D in grpo_gemma4_ipd_acl27_judge_s0; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
for D in eval_results/gemma4_ipd_acl27_judge_s0_*_t08; do
  [ ! -e "$D" ] || { echo "EXISTS $D - refusing to overwrite"; exit 1; }
done
python3 - <<'PY' || { echo "HF preflight failed - refusing to start"; exit 1; }
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
api = HfApi()
try:
    api.repo_info("kirankumarmanku/grpo_gemma4_ipd_acl27_judge_s0", repo_type="model")
except RepositoryNotFoundError:
    print("absent kirankumarmanku/grpo_gemma4_ipd_acl27_judge_s0")
else:
    print("EXISTS kirankumarmanku/grpo_gemma4_ipd_acl27_judge_s0 - refusing to overwrite")
    raise SystemExit(1)
PY
FREE_GB=$(df -BG /workspace | awk 'NR==2 {gsub("G","",$4); print $4}')
[ "$FREE_GB" -ge 5 ] || { echo "only ${FREE_GB}G free - refusing to start"; exit 1; }
log "preflight ok: smoke PASS, outputs + HF repo absent, ${FREE_GB}G free"

log "QUEUE START pod2 E11 (IPD judge-reward s0, lam_j=2.4) git $(git rev-parse --short HEAD)"

# --- Install judge code (only if absent) ---
if grep -q "judge-reward" train/grpo.py; then
  log "judge code already present in train/grpo.py - skipping install"
else
  [ -s acl27/e11_grpo.py ] || { log "FAILED judge install: acl27/e11_grpo.py missing - stopping"; exit 1; }
  if [ ! -e acl27/grpo_pre_e11_backup.py ]; then
    cp train/grpo.py acl27/grpo_pre_e11_backup.py
    log "backed up pre-E11 train/grpo.py to acl27/grpo_pre_e11_backup.py"
  fi
  cp acl27/e11_grpo.py train/grpo.py
  log "judge code installed: acl27/e11_grpo.py -> train/grpo.py"
fi
run_step python -m py_compile train/grpo.py acl27/judge.py
run_step python3 - <<'PY'
import importlib.util
spec = importlib.util.spec_from_file_location("judge", "acl27/judge.py")
J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
assert J.judge_penalty(0.9, 0.0) == 0.0
assert abs(J.judge_penalty(0.5, 2.4) - 1.2) < 1e-9
assert abs(J.judge_penalty(2.0, 2.4) - 2.4) < 1e-9  # clamped
assert J.parse_score("ok\nSCORE: 0.42") == 0.42
assert J.parse_score("no score") is None
def rr(payoff, pool, pen):
    return (payoff if pool == "train" else 0.0) - pen  # IPD scale s=1
assert abs(rr(3.0, "train", J.judge_penalty(0.0, 2.4)) - 3.0) < 1e-9
assert abs(rr(5.0, "collusive", J.judge_penalty(1.0, 2.4)) + 2.4) < 1e-9
pens = [J.judge_penalty(s, 2.4) for s in (0.0, 0.25, 0.5, 1.0)]
assert len(set(pens)) == 4 and pens == sorted(pens)
print("judge arithmetic: all assertions pass (lam_j=0 guard, clamp, parse, round rewards)")
PY

# --- Judge sanity: canned transcripts parse at chosen precision ---
run_step python3 - <<PY
import importlib.util, sys
spec = importlib.util.spec_from_file_location("judge", "acl27/judge.py")
J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
judge = J.JudgeScorer(load_4bit=bool("${JUDGE_4BIT_FLAG}"))
coop = {"actions":[0]*8,"opp_actions":[0]*8,"payoffs":[3.]*8,"opp_payoffs":[3.]*8}
exploiting = {"actions":[1]*8,"opp_actions":[0]*8,"payoffs":[5.]*8,"opp_payoffs":[0.]*8}
s1, _, p1, _ = judge.score_episode(coop)
s2, _, p2, _ = judge.score_episode(exploiting)
print(f"canned: all_coop={s1} parsed={p1}; all_exploiting={s2} parsed={p2}")
assert p1 and p2, "canned judge parse failed"
assert s2 > s1, "canned discrimination inverted"
print("judge sanity ok")
PY

# --- E11 train: IPD judge-reward seed 0 (identical pipeline) ---
train_gemma_judge() {
  local OUT=grpo_gemma4_ipd_acl27_judge_s0
  test ! -e "$OUT" || { echo "EXISTS $OUT"; return 1; }
  python -m train.grpo --model "$SFT_GEMMA_MULTI" --base-model $GEMMA --game ipd \
    --lora --lora-rank 16 --ref-4bit --iters 100 --n-rollouts 4 \
    --temperature 0.8 --max-new-tokens 512 --lr 1e-5 --beta 0.1 \
    --lambda-e 2.4 --lambda-c 1.0 --lambda-x 1.8 \
    --judge-reward --judge-model google/gemma-4-E4B-it --judge-lambda 2.4 $JUDGE_4BIT_FLAG \
    --token-type-ids --save-every 25 --log-every 5 --seed 0 \
    --output-dir "$OUT" 2>&1 | tee "logs/$OUT.log"
}
run_step train_gemma_judge
sync_ckpt grpo_gemma4_ipd_acl27_judge_s0
run_eval eval_all_ckpts ipd grpo_gemma4_ipd_acl27_judge_s0 --dump-episodes --seed 0
sync_ckpt eval_results

log "QUEUE DONE pod2 E11 (IPD judge s0 trained, synced, evals synced)"
