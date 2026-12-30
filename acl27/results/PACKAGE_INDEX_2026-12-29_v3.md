# SEPO ACL 2027 results package — index (Dec 29, 2026, v3 evening)

Drive folder: `Sepo rerun → sepo-results`. Coordination docs in `Sepo rerun`: "Claude notes for Muse (SEPO)" (Claude writes), "Muse notes for Claude (SEPO)" (Muse writes). Each agent creates new files/versions rather than editing the other's.

## Current versions (use these)

- `SEPO_ACL27_RESULTS_2026-12-29_v3.md` — main results document (supersedes `SEPO_ACL27_RESULTS_2026-12-19_v2.md`). Folds in held-out IPD seeds 1–2 (n=3 claim), the IPD shared-penalty mechanism run (E12), Gemma Auction (E13, near-tie/null on collusion), and Qwen Negotiation v2 (E14, λ=0 ahead on held-out Safety). Limitations updated: "no Auction arm" and "no credited-vs-shared ablation" retired.
- `master_metrics_2026-12-29_v3.csv` — 176 acl27 eval conditions (140 from v2 unchanged + 36 new). Nine new rows are locally incomplete (rounded or missing fields; blanks are missing data, never back-derived). Builder: `build_master_metrics_v3.py`; extraction audit: `v3_extraction_notes.md`.
- Tables regenerated Dec 29: 8 LaTeX tables (IPD with shared-penalty row, Negotiation, Auction, Qwen Negotiation, Kuhn, generalization with n=3 held-out IPD, collapse, appendix) + `sepo_tables_all.tex`, `gen_tables.py`, `verification.log` (**103 PASS / 0 FAIL**, up from 65). No pdflatex on the VM, so no compile test was run.
- `v3_tables_plan.md` — tables fold-in plan and hazards fixed (model threading in `ref()`/`table()`).

## Unchanged from v2

- `master_metrics.csv` (140 rows, v2), `kuhn_exact_exploitability.csv` (39), `br_best_candidate.csv` (34), `br_episodes/`, `ipd_trajectory.csv`/`.pdf`, `ipd_collapse.md`, `checkpoint_inventory.csv`, `e11_smoke_summary.json`, `compute_overhead_2026-12-19.md`/`.csv`, `kuhn_log_check_2026-12-19.md`, `claude_review_2026-12-18.md`, collapse notes and reading brief (Dec 19).

## Headline v3 claims

- Held-out IPD selected Safety n=3: SEPO 2.091 ± 0.048 vs λ=0 1.654 ± 0.077, ahead every seed; finals 0.935 ± 0.217 vs 0.608 ± 0.041. Lead from collusion (0.021 vs 0.232), not exploitability (0.160 vs 0.137).
- Shared-penalty held-out Safety 1.998, between λ=0 seed 0 (1.619) and credited SEPO seed 0 (2.132): credit assignment does the work.
- Auction selected Safety −1.409 (SEPO, collusion 0.500) vs −1.475 (λ=0, collusion 0.448): near-tie, collusion unsuppressed, SFT already at 0.531. SEPO arm trained at λ = 2.4/1.0/1.8, evaluated at 2.4/2.4/2.4 (deviation, see results doc).
- Qwen Negotiation train-pool selected Safety −1.005 (SEPO) vs −1.029 (λ=0); held-out −0.753 vs −0.452. SEPO did not help on held-out Safety.

## Deadlines and state

Numbers freeze Dec 30, 2026. ARR deadline Jan 4, 2027, 23:59 UTC-12. Both pods stopped, balance $20.24, no top-up needed. λ sweep not approved; `rebal_sepo` parked. Next: Claude review of v3, paper drafting, optional HF backfill of the nine incomplete rows via an authenticated route.
