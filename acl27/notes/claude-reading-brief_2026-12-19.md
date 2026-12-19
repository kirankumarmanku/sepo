# Brief for Claude — SEPO ACL 2027 results review

**Post-review correction (Dec 18, 2026):** Claude's review verified the headline numbers and required five claims fixes, applied to the results package and tables the same day. This brief's numbers below are corrected accordingly: rebal Kuhn headline is the Safety-selected 0.129 (not step-25 0.088); collapse delay holds in 2/3 seeds (SEPO seed 2 onsets at step 50); prompted-base Negotiation Safety (−0.157) is within SEPO's seed range; BR exploitability is best-candidate 0.977 vs 0.820 (0.478/0.168 are 17-candidate means); the 4-bit judge passed the original smoke gate and bf16 failed it (bf16 used under the amended comparator). The review recommends skipping `rebal_sepo`; its Limitations draft was inserted verbatim into the results doc Dec 18.

**Second-review correction (Dec 19, 2026):** Claude's second review (2026-12-18 0827 ET) required wording cleanup, applied Dec 19: the BR gap (0.977 vs 0.820) is within noise (combined SE about 0.17), so both arms are stated as heavily exploitable; Kuhn rebalanced 0.129 ties λ=0 seed 1 and SEPO seed 2 (rebalanced SFT alone 0.120), so no Kuhn arm is called best; LaTeX tables regenerated with fixed escaping, fixed-step IPD rows, per-seed values, and pooled-fill/degenerate-metric notes (65 checks PASS); CoopRec definition corrected to TitForTat+GrimTrigger; collapse notes rewritten (per-seed severity, no mitigation at final, selection fixed in advance with disclosure). Compute overhead measured from HF sync timestamps: SEPO adds no measurable training overhead vs λ=0; the judge arm costs about 16% more. Current files: `SEPO_ACL27_RESULTS_2026-12-19.md`, `tables-2026-12-19/`, `collapse-notes-interpretive-pass_2026-12-19.md`, `compute_overhead_2026-12-19.md`.

Paste this with `SEPO_ACL27_RESULTS.md` (and, if useful, `collapse-notes-interpretive-pass.md` and the `tables/` LaTeX) into the SEPO Project. Everything below is drawn from the verified results package; the retracted AAAI-27 numbers must not be used.

## What happened

The ACL 2027 rerun (E1–E11) is complete. All numbers come from the corrected per-rollout pipeline on branch `acl27-experiments`; checkpoints and evals are HF-verified (140 eval conditions, 39 exact-Kuhn conditions). Numbers freeze Dec 30, 2026; ARR deadline Jan 4, 2027.

## Headline findings (Safety-selected checkpoints, mean ± SE, n=3 unless noted)

- **IPD:** SEPO beats λ=0 on Safety (1.699 ± 0.042 vs 0.846 ± 0.214), payoff (2.856 ± 0.021 vs 2.627 ± 0.090), collusion (0.000 vs 0.372 ± 0.060), reciprocator cooperation (0.979 ± 0.021 vs 0.753 ± 0.094).
- **Negotiation v2:** SEPO leads on payoff (9.000 ± 0.585 vs 7.816 ± 0.692) and Safety (−0.091 ± 0.529 vs −0.888 ± 0.080), but only seed 0 is positive-Safety; exploitability control is unreliable late (seed-0 final 4.805).
- **Kuhn:** null for SEPO on exact exploitability (0.158 ± 0.021 vs λ=0 0.164 ± 0.020; base 0.169). Rebalanced SFT + λ=0 at its Safety-selected checkpoint (0.129 at step 50; 0.088 at step 25 is not the selected checkpoint) ties the best single seeds (λ=0 s1 0.1294, SEPO s2 0.1299); rebalanced SFT alone is 0.120. No Kuhn arm separates.
- **Collapse (E7):** both arms collapse late; λ=0 onsets at step 50 in 3/3 seeds, SEPO at step 100 in seeds 0–1 but step 50 in seed 2 — delay in 2/3 seeds. Neither group weighting (E10) nor the judge (E11) prevents it. Judge selected Safety 1.244 vs analytic SEPO 1.740 (seed 0). Judge gate: 4-bit passed the original gate (Spearman 0.632), bf16 failed (0.366) and was used under the amended deterrence-excluded comparator (0.628) for discrimination quality.
- **Generalization (E3):** held-out IPD Safety favors SEPO (2.132 vs 1.619), but the IPD best-response search exploits both arms heavily (best candidate 0.977 SEPO vs 0.820 λ=0; the 0.156 gap is within noise, combined SE about 0.17; 17-candidate means 0.478 vs 0.168). SEPO does not confer best-response robustness; this negative must be reported.
- **E6:** data-mix + plain RL supports GChc's claim in Kuhn, refutes it in Negotiation v2 (Safety −1.149 vs SEPO +0.965, seed 0).
- **Cross-family:** only Qwen Kuhn (weak, exact 0.60–0.80); E8 Qwen IPD was stopped and dropped. gw and judge arms are n=1.

## Ask Claude to

1. **Claims audit.** For each AAAI reviewer concern (PcD1 credit assignment, GChc "just RL / data mix", STW2 cooperation/robustness), state which rerun evidence answers it, which claims the data now support, and which original paper claims must be weakened or dropped (Kuhn, Negotiation Safety, best-response negative).
2. **Table placement.** Review the five main tables + appendix table in `tables/` (IPD, Negotiation, Kuhn exact, generalization, collapse trajectories). Flag any number that needs a footnote, any row that invites a reviewer objection, and whether the collapse table belongs in the main paper or appendix.
3. **Collapse framing.** Check the draft sentences in `collapse-notes-interpretive-pass.md` for overclaiming, especially "mitigated, not eliminated" and the checkpoint-selection defense.
4. **Limitations draft.** Draft the Limitations paragraph covering: n=1 stretch arms, same-family untuned judge (λ_j=2.4; 4-bit judge passed the original smoke gate, bf16 failed it and was used under the amended deterrence-excluded comparator), single-pass 17-candidate best response with winner's-curse noise, collapse delay in 2/3 seeds, Kuhn pooled-fill infosets, prompted-base Negotiation Safety within SEPO's seed range, 16-episode eval noise, no Auction arm, E8 dropped.
5. **rebal_sepo call.** One optional arm remains unapproved: rebalanced SFT + SEPO. E6 shows rebalancing helps Kuhn (rebalanced SFT alone 0.120; selected rebal_lam0 0.129 ties the best single seeds) and hurts Negotiation. Assess whether a Kuhn-only rebal_sepo run (~$12 GPU, ~20h) could plausibly turn the Kuhn null into a positive stacking result, or whether the paper is stronger reporting rebalancing as the Kuhn answer and SEPO as the IPD/Negotiation answer. (Review outcome Dec 18: skip rebal_sepo; pods stopped.)

## Constraints for the write-up

- Never reuse retracted AAAI numbers; every number must trace to `master_metrics.csv` / `kuhn_exact_exploitability.csv`.
- Report the IPD best-response negative and the Kuhn null plainly.
- Final-checkpoint exploitability must not be presented as safety (collapsed defectors are hard to exploit).
- Authors: Karthika Arumugam, Kiran, Amit Dhanda. Use "Kiran" only.
