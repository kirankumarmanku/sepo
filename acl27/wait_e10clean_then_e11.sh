#!/bin/bash
# SEPO ACL27 E11 waiter for pod2 (author decision 2026-12-16,
# option A1 conditional go): launch acl27/queue_e11_pod2.sh only
# when BOTH hold:
#   (1) acl27/e11_smoke_result.json says pass, and
#   (2) E10 finished clean, observed on Hugging Face as:
#       - repo kirankumarmanku/grpo_gemma4_ipd_acl27_gw_s0 present
#         with >=26 files incl. final adapter + log.json, AND
#       - all four gw eval metrics present in
#         kirankumarmanku/sepo-acl27-eval-results:
#         gemma4_ipd_acl27_gw_s0_{step_0025,step_0050,step_0075,final}_t08/metrics.json
# Polls HF every 300s. Deadline 2026-12-21 23:59 UTC: if signals are
# not met by then, log ABORT (gate missed) and exit without
# launching. Launched detached with stdout appended to
# logs/queue_pod2.log; on fire it execs the E11 queue (same stdout).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod2-e11-waiter] $*" | tee -a "acl27/RUN_LOG_E11_POD2.md"; }

DEADLINE_EPOCH=$(date -u -d "2026-12-21 23:59:59" +%s)
log "WAITER ARMED pid=$$ poll=300s deadline=2026-12-21 23:59 UTC signals: smoke pass + HF gw ckpt (>=26 files) + 4 gw eval metrics.json"

LAST_STATE=""
while true; do
  NOW_EPOCH=$(date -u +%s)
  if [ "$NOW_EPOCH" -gt "$DEADLINE_EPOCH" ]; then
    log "ABORT E11: deadline 2026-12-21 23:59 UTC passed without E10-clean signals (last state: ${LAST_STATE:-unknown}) - not launching"
    exit 0
  fi

  STATE=$(python3 - <<'PY'
import json
try:
    with open("acl27/e11_smoke_result.json") as f:
        smoke_ok = json.load(f).get("pass") is True
except Exception:
    smoke_ok = False
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
api = HfApi()
ckpt_files, ckpt_ok = 0, False
try:
    files = api.list_repo_files("kirankumarmanku/grpo_gemma4_ipd_acl27_gw_s0", repo_type="model")
    ckpt_files = len(files)
    need = {"final/adapter_model.safetensors", "log.json",
            "step_0025/adapter_model.safetensors",
            "step_0050/adapter_model.safetensors",
            "step_0075/adapter_model.safetensors"}
    ckpt_ok = ckpt_files >= 26 and need.issubset(set(files))
except RepositoryNotFoundError:
    pass
except Exception as e:
    print(f"HF_ERROR ckpt {type(e).__name__}")
    raise SystemExit(0)
eval_ok, eval_found = False, 0
try:
    efiles = set(api.list_repo_files("kirankumarmanku/sepo-acl27-eval-results", repo_type="model"))
    want = [f"gemma4_ipd_acl27_gw_s0_{c}_t08/metrics.json"
            for c in ("step_0025", "step_0050", "step_0075", "final")]
    eval_found = sum(1 for w in want if w in efiles)
    eval_ok = eval_found == 4
except Exception as e:
    print(f"HF_ERROR eval {type(e).__name__}")
    raise SystemExit(0)
print(f"smoke_ok={smoke_ok} ckpt_files={ckpt_files} ckpt_ok={ckpt_ok} "
      f"eval_metrics={eval_found}/4 eval_ok={eval_ok} "
      f"fire={smoke_ok and ckpt_ok and eval_ok}")
PY
)
  if [ "$STATE" != "$LAST_STATE" ]; then
    log "poll: $STATE"
    LAST_STATE="$STATE"
  fi
  case "$STATE" in
    *fire=True*)
      log "E10-CLEAN SIGNALS MET + smoke PASS -> launching acl27/queue_e11_pod2.sh"
      exec bash acl27/queue_e11_pod2.sh
      ;;
  esac
  sleep 300
done
