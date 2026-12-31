# SEPO ACL 2027 results package — index (Dec 19, 2026)

Drive folder: `Sepo rerun → sepo-results`. Coordination docs in `Sepo rerun`: "Claude notes for Muse (SEPO)" (Claude writes), "Muse notes for Claude (SEPO)" (Muse writes). Each agent creates new files/versions rather than editing the other's.

## Current versions (use these)

- `SEPO_ACL27_RESULTS_2026-12-19.md` — main results document (supersedes `SEPO_ACL27_RESULTS.md` of Dec 18). Includes Dec 18 five fixes + Dec 19 second-review fixes, compute-overhead section, Limitations paragraph.
- `tables-2026-12-19/` — regenerated LaTeX tables: `sepo_tables_all.tex`, `table_ipd.tex`, `table_negotiation.tex`, `table_kuhn.tex`, `table_generalization.tex`, `table_collapse.tex`, `table_appendix_checkpoints.tex`, plus `gen_tables.py` and `verification.log` (65 PASS / 0 FAIL).
- `collapse-notes-interpretive-pass_2026-12-19.md` — E7 interpretive pass, rewritten Dec 19 (per-seed severity; no mitigation at final; selection fixed in advance with disclosure).
- `claude-reading-brief_2026-12-19.md` — reading brief for Claude, updated Dec 19.
- `compute_overhead_2026-12-19.md` + `compute_overhead_2026-12-19.csv` — training wall-clock by arm from HF sync timestamps; SEPO adds no measurable overhead vs λ=0; judge arm +16%.

## Data (unchanged Dec 18)

- `master_metrics.csv` (140 acl27 eval conditions), `kuhn_exact_exploitability.csv` (39 conditions), `br_best_candidate.csv` (34 rows), `br_episodes/` (2 files), `ipd_trajectory.csv`, `ipd_trajectory.pdf`, `ipd_collapse.md`, `checkpoint_inventory.csv`, `e11_smoke_summary.json`.

## Reviews (Claude)

- `SEPO ACL 2027 results review 2026-12-18 0629 ET` (Google Doc) + `claude_review_2026-12-18.md` (extracted text).
- `SEPO ACL 2027 results review 2026-12-18 0827 ET` (Google Doc, second review).
- `SEPO ACL 2027 feedback status 2026-12-19 1449 ET` (Google Doc).

## Superseded (kept for history; do not cite)

- `SEPO_ACL27_RESULTS.md` (Dec 18), `tables/` (Dec 18), `collapse-notes-interpretive-pass.md` (Dec 17/18), `claude-reading-brief.md` (Dec 17/18), `PACKAGE_INDEX.md` (Dec 18), `verification.log` (Dec 18).

## Deadlines

Numbers freeze Dec 30, 2026. ARR deadline Jan 4, 2027. Pods stopped Dec 18 ($0/h); no GPU work without Kiran's word. Open: held-out IPD evals seeds 1–2 (pod restart on Kiran's word), Kuhn per-step log check (no GPU), paper drafting.
