# SEPO ACL 2027 rerun — status (2026-12-07)

- Code: C1–C5 done on acl27-experiments (base 4ec4d62), CPU tests pass
  (kuhn selftest, test_heldout, C5 default dry-runs, py_compile).
  C6 not started (conditional).
- E1: COMPLETE (2026-12-07). IPD, Kuhn, Negotiation v2 lam0 + SEPO s0
  retrains done; all checkpoints and eval_results verified on private
  Hugging Face repos (incl. kirankumarmanku/sepo-acl27-eval-results).
- E2: Gemma Kuhn exact exploitability DONE (all 10 acl27 eval dirs
  have exploitability_exact.json). Qwen Kuhn: v4 checkpoints lost;
  author approved seed-0 retrain 2026-12-07 — RUNNING on pod2
  (grpo_qwen_kuhn_acl27_sepo_s0), evals + exact exploitability queued
  behind it in the same queue script.
- E3: RUNNING. Pod1: IPD heldout x6, IPD BR-family x2, Kuhn heldout
  x6, Kuhn exact-BR x6. Pod2 (after Qwen): Negotiation heldout x6.
  Safety-selected ckpts — IPD sepo s50 / lam0 s25; Kuhn sepo s25 /
  lam0 s50; Neg sepo s75 / lam0 s50.
- E4: QUEUED behind E3 on both pods. Pod1: IPD s1, Kuhn s1.
  Pod2: IPD s2, Kuhn s2 (sepo+lam0 each, sync + evals per run).
- Queues: pod1 acl27/queue_e234_pod1.sh (log logs/queue_pod1.log,
  detail acl27/RUN_LOG_E234_POD1.md); pod2 acl27/queue_e234_pod2.sh
  (log logs/queue_pod2.log, detail acl27/RUN_LOG_E234_POD2.md).
  Launched 2026-12-07 21:20/21:21 UTC, both verified alive.
- Monitor: hourly cron sepo-acl27-queue-monitor re-enabled
  2026-12-07 (its completion wording still says "E1").
- E5–E11: not started (E5+ not approved).
- Blockers: none. RunPod balance $20.00 at launch, $1.194/hr,
  auto-pay on.
- GPU phase complete Dec 17; both pods stopped Dec 18 06:17 ET
  (spend $0). Results package + tables + notes committed under
  acl27/results/, acl27/tables/, acl27/notes/ Dec 18 (Claude review
  fixes applied); Mac push pending Kiran's go-ahead (bundle prepared Dec 18).
- Next: Limitations paragraph from Claude review (Kiran to paste),
  paper drafting; freeze Dec 30, ARR Jan 4.
- Dec 19: second Claude review (2026-12-18 0827 ET) fixes applied:
  BR within-noise wording (gap 0.156 < combined SE ~0.17), Kuhn
  rebal 0.129 ties (no "best"), tables regenerated (escaping fix,
  fixed-step IPD rows, per-seed values; 65 checks PASS), CoopRec
  definition corrected (TitForTat+GrimTrigger), collapse notes
  rewritten (per-seed severity; no mitigation at final; selection
  fixed in advance + disclosure). Compute overhead measured from HF
  sync timestamps: SEPO adds no measurable overhead vs lam0; judge
  arm +16%. New versions in Drive Sepo rerun/sepo-results
  (SEPO_ACL27_RESULTS_2026-12-19.md, tables-2026-12-19/).
  Coordination via Drive notes docs (Claude notes for Muse /
  Muse notes for Claude). Freeze Dec 30; ARR Jan 4.
- Dec 19 evening: Claude third review (1515 ET) verified all Dec 19
  fixes; its four doc leftovers fixed in SEPO_ACL27_RESULTS_2026-12-19_v2.md
  (STW2 severity line, Limitations Kuhn clause + lambda sentence, Kuhn
  sampled-BR note, overhead caveats). Kuhn per-step log check done:
  exploit penalty fired 32-34/100 steps at noise level (lam0 controls
  identical); Qwen 83/100. Held-out IPD evals s1/s2: Claude reports
  Kiran's approval; pod restart awaits Muse-chat confirmation; 2-pod
  parallel queue prepared (queue_heldout_ipd_pod.sh). Optional runs
  flagged by Claude: IPD shared-penalty mechanism run (~$7), IPD lambda
  sweep (~$21) - not started. rebal_sepo parked.
