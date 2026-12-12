#!/bin/bash
# Waiter: start E10 on pod1 when the E9 queue ends (standing
# auto-start rule: never leave the pod idle), provided it is before
# Dec 20, 2026 UTC (runbook E10 gate: skip if not started by
# Dec 20). Mirrors the earlier wait_e6_then_e8.sh pattern.
# Polls every 60s until no queue_e9_pod1.sh process remains, then
# execs the E10 queue appending to logs/queue_pod1.log. If E9 ends
# without its QUEUE DONE line, E10 still starts (E9's failure is
# logged at the top of the E10 run log); the E10 queue's own
# preflight/date gate still applies. If the date gate has passed,
# logs the skip and exits without starting anything.
# Usage (repo root, nohup): bash acl27/wait_e9_then_e10.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

log() { echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e10-waiter] $*" | tee -a "acl27/RUN_LOG_E10_POD1.md"; }

log "WAITER ARMED: waiting for E9 queue to finish, then E10 (date gate: start before 2026-12-20 UTC)"
while pgrep -f "queue_e9_pod1.sh" > /dev/null 2>&1; do
  sleep 60
done

if grep -q "QUEUE DONE pod1 E9" acl27/RUN_LOG_E9_POD1.md 2>/dev/null; then
  E9_STATE="E9 QUEUE DONE (clean finish)"
else
  E9_STATE="E9 queue ended WITHOUT QUEUE DONE line (see acl27/RUN_LOG_E9_POD1.md)"
fi
log "$E9_STATE"

TODAY_UTC=$(date -u +%F)
if [[ ! "$TODAY_UTC" < "2026-12-20" ]]; then
  log "E10 SKIPPED by waiter: date $TODAY_UTC is not before 2026-12-20 (runbook gate); pod left idle for author decision"
  echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e10-waiter] E10 SKIPPED (date gate $TODAY_UTC); $E9_STATE" >> logs/queue_pod1.log
  exit 0
fi

log "E10 AUTO-START after E9: $E9_STATE"
echo "## $(date -u +%F\ %H:%M\ UTC)  [pod1-e10-waiter] E10 AUTO-START after E9: $E9_STATE" >> logs/queue_pod1.log
exec bash acl27/queue_e10_pod1.sh >> logs/queue_pod1.log 2>&1
