# SEPO ACL 2027 rerun — status (2026-12-05)

- Code: C1–C5 done on acl27-experiments (base 4ec4d62), CPU tests pass
  (kuhn selftest, test_heldout, C5 default dry-runs, py_compile).
  C6 not started (conditional). Branch NOT pushed (no GitHub auth here).
- E1–E11: not started. No GPU work done; smoke test (runbook 4.7) pending.
- Blockers: v4 checkpoints not located (no grpo_* dirs locally, RunPod
  balance reported low); pod assumptions A1/A2/A3/A5 unverified.
- Verified from code: A4 token-type-ids is Gemma-only in docs/commands.md;
  A6 confirmed — paper says both 16 and 20 episodes per opponent (keep 16).
- GPU hours used: 0.
