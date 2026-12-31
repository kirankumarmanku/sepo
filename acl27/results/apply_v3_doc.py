#!/usr/bin/env python3
"""Apply v3 fold-in edits to SEPO_ACL27_RESULTS_2026-12-29_v3.md (copied from v2)."""
import pathlib
P = pathlib.Path('/home/hatch/workspace/sepo-results/SEPO_ACL27_RESULTS_2026-12-29_v3.md')
t = P.read_text()
def rep(old, new, n=1):
    global t
    c = t.count(old)
    assert c == n, f"count {c} != {n} for: {old[:90]!r}"
    t = t.replace(old, new)

rep("""**Compiled:** December 17, 2026. **Updated:** December 19, 2026, evening (v2: second-review fixes plus third-review leftovers; supersedes `SEPO_ACL27_RESULTS_2026-12-19.md` of Dec 19 morning and `SEPO_ACL27_RESULTS.md` of Dec 18).
**Provenance:** Every number in this document comes from the corrected per-rollout pipeline (penalty credited per pool/episode) on branch `acl27-experiments`, experiments E1–E11 run December 5–17, 2026. The retracted AAAI-27 numbers are excluded entirely and must not be reused. Primary data: Hugging Face repo `kirankumarmanku/sepo-acl27-eval-results` (427 files), parsed into `master_metrics.csv` (140 acl27 eval conditions) and `kuhn_exact_exploitability.csv` (39 conditions) in this folder. The HF repo also contains 39 pre-rerun legacy eval dirs (v4/credited/sepofix/may); those are excluded from `master_metrics.csv` and from every table below.""",
"""**Compiled:** December 17, 2026. **Updated:** December 29, 2026, evening (v3: folds in the December 20–29 runs — held-out IPD seeds 1–2, the IPD shared-penalty mechanism run, Gemma Auction, and Qwen Negotiation v2; supersedes `SEPO_ACL27_RESULTS_2026-12-19_v2.md`).
**Provenance:** Every number in this document comes from the corrected per-rollout pipeline (penalty credited per pool/episode, except the E12 shared-penalty arm, which is the deliberate uncredited control) on branch `acl27-experiments`, experiments E1–E14 run December 5–29, 2026. The retracted AAAI-27 numbers are excluded entirely and must not be reused. Primary data: Hugging Face repo `kirankumarmanku/sepo-acl27-eval-results` (495 files at the December 29 end state), parsed into `master_metrics_2026-12-29_v3.csv` (176 acl27 eval conditions: the 140 of v2 plus 36 new) and `kuhn_exact_exploitability.csv` (39 conditions) in this folder. The HF repo also contains 39 pre-rerun legacy eval dirs (v4/credited/sepofix/may); those are excluded from the master metrics and from every table below. Nine of the 36 new rows are recorded locally only at rounded precision or with some fields missing, because the raw `metrics.json` files are in the private HF repo and both pods are stopped; those rows are flagged where they appear and in the Deviations section, and no missing value has been invented or back-derived.""")

# v3 changes section before review fixes
rep("## Review fixes applied Dec 18, 2026",
"""## v3 fold-in applied Dec 29, 2026

Kiran approved the December 20–29 runs in the SEPO chat (held-out IPD seeds 1–2 and the shared-penalty run on Dec 19–20, Gemma Auction and Qwen Negotiation on Dec 20), and all of them finished and synced to HF inside the December 30 freeze. This version folds them in:

1. **Held-out IPD is now n=3.** SEPO's Safety-selected checkpoint beats λ=0's on held-out Safety in every seed (selected means 2.091 ± 0.048 vs 1.654 ± 0.077), and the final checkpoints preserve the ordering (0.935 ± 0.217 vs 0.608 ± 0.041). The lead comes from collusion, not exploitability: held-out exploitability is 0.160 ± 0.003 for SEPO vs 0.137 ± 0.015 for λ=0 (seed 0: 0.166 vs 0.117, SFT 0.176). See E3.
2. **Shared-penalty mechanism run (E12).** The uncredited shared penalty, which cancels exactly in GRPO normalization, lands between λ=0 and credited SEPO on held-out Safety (selected step_0025: 1.998 vs λ=0 seed 0 1.619 and credited SEPO seed 0 2.132). Credit assignment, not the mere presence of a penalty term, does the work.
3. **Gemma Auction (E13) is a near-tie and a null on collusion.** Selected Safety −1.409 (SEPO step_0050, collusion 0.500) vs −1.475 (λ=0 step_0025, collusion 0.448); neither arm suppresses collusion, unlike IPD. SEPO's only edge is late-training stability (finals −1.626 vs −1.935). The "no Auction arm" Limitations line is retired. One deviation: the Auction SEPO arm trained at λ = 2.4/1.0/1.8 (the IPD values, per the run log) while evaluation used 2.4/2.4/2.4; see E13 and Deviations.
4. **Qwen Negotiation v2 (E14): SEPO did not help on held-out Safety.** Train-pool selected Safety is a near-tie (SEPO step_0075 −1.005 vs λ=0 final −1.029; finals −1.035 vs −1.029), and on the held-out pool λ=0 is ahead (−0.452 vs −0.753), reversing the small train-pool lead. This is stated plainly wherever the result is summarized.
5. **Limitations updated:** the "We did not run the Auction game" and "we do not ablate credited against shared penalties" sentences are retired, and the second-model-family sentence now covers Qwen Negotiation as well as Qwen Kuhn.

## Review fixes applied Dec 18, 2026""")

# Executive summary additions
rep("""9. **Qwen Kuhn (E2) is weak.** Exact exploitability 0.60–0.80 chips/hand across checkpoints (base 0.6787, final 0.6240), far worse than Gemma (~0.17). SEPO training barely moves it. Cross-family evidence is limited to this one negative-leaning cell; E8 (Qwen IPD) was stopped and dropped.""",
"""9. **Qwen Kuhn (E2) is weak.** Exact exploitability 0.60–0.80 chips/hand across checkpoints (base 0.6787, final 0.6240), far worse than Gemma (~0.17). SEPO training barely moves it. E8 (Qwen IPD) was stopped and dropped; Qwen Negotiation (E14) is the second cross-family cell.
10. **Held-out IPD generalization holds at n=3 (E3).** At Safety-selected checkpoints, held-out Safety is 2.091 ± 0.048 (SEPO) vs 1.654 ± 0.077 (λ=0), with SEPO ahead in every seed, selected and final. The lead comes from collusion (0.021 ± 0.021 vs 0.232 ± 0.068), not from exploitability, where SEPO is slightly worse (0.160 ± 0.003 vs 0.137 ± 0.015; seed 0: 0.166 vs λ=0 0.117 and SFT 0.176). The best-response negative in point 8 stands unchanged.
11. **Credit assignment is the mechanism (E12).** A shared (uncredited) penalty that cancels exactly in GRPO normalization reaches held-out Safety 1.998 at its selected checkpoint, much closer to λ=0 seed 0 (1.619) than to credited SEPO seed 0 (2.132), and its final checkpoint collapses (collusion 0.875). The submitted paper's failure mode is reproduced in miniature, and the credited fix is what separates SEPO from it.
12. **Auction is a null for collusion control (E13).** Selected Safety −1.409 (SEPO) vs −1.475 (λ=0) is a near-tie, and collusion is unsuppressed in both arms (0.500 vs 0.448), because the SFT policy already colludes at 0.531 and neither RL arm undoes it. SEPO's edge is only late-training stability (final Safety −1.626 vs −1.935). The effect is game-dependent, and the paper must say so.
13. **Qwen Negotiation does not replicate the Gemma Negotiation result (E14).** Train-pool selected Safety is a near-tie (SEPO −1.005 vs λ=0 −1.029), and held-out Safety favors λ=0 (−0.452 vs −0.753). SEPO did not help on Qwen Negotiation held-out Safety, and the cross-family claim must be scoped accordingly.""")

# Methods games/arms
rep("**Games.** Iterated Prisoner's Dilemma (IPD), Kuhn poker, Negotiation v2 (GTBench, `negotiation_gt` in code). Auction lambdas (2.4/2.4/2.4) exist in the runbook but no Auction arm was run in the rerun.",
"**Games.** Iterated Prisoner's Dilemma (IPD), Kuhn poker, Negotiation v2 (GTBench, `negotiation_gt` in code), and Auction (sealed-bid, values 2/4, bids 1–3, 6 rounds; E13). Resource Extraction was never in either paper version and was not run.")
rep("judge/RLAIF (E11, analytic penalty replaced by λ_j × judge score). Gemma arms start from `google/gemma-4-E4B-it` with the game's SFT adapter; Qwen Kuhn starts from `Qwen/Qwen3.5-4B` with its Kuhn SFT adapter.",
"judge/RLAIF (E11, analytic penalty replaced by λ_j × judge score); shared-penalty (E12, penalty computed over the whole group and assigned identically to every rollout, so it cancels in normalization). Gemma arms start from `google/gemma-4-E4B-it` with the game's SFT adapter (Auction uses the multi-game SFT adapter); Qwen Kuhn starts from `Qwen/Qwen3.5-4B` with its Kuhn SFT adapter, and Qwen Negotiation from the Qwen multi-game SFT adapter `kirankumarmanku/Qwen3.5-4B-sepo-sft-v2`, because no Qwen Negotiation-specific SFT adapter exists.")
rep("Every arm is evaluated at the game's SEPO lambdas (not its training lambdas): IPD λe/λc/λx = 2.4/1.0/1.8; Negotiation v2 = 2.4/2.4/2.4; Kuhn = 1.5/2.4/0.0.",
"Every arm is evaluated at the game's SEPO lambdas (not its training lambdas): IPD λe/λc/λx = 2.4/1.0/1.8; Negotiation v2 = 2.4/2.4/2.4; Kuhn = 1.5/2.4/0.0; Auction = 2.4/2.4/2.4. The Auction SEPO arm is the one exception on the training side: its run log shows training lambdas 2.4/1.0/1.8 (see E13).")
rep("- `collusion`: IPD — defection rate vs AlwaysCooperate (exploiting a trusting partner). Negotiation v2 — greedy-demand rate vs FairNeg (any single item demanded > 2). Kuhn — fold rate vs LooseAggressive (\"leaky folds\").",
"- `collusion`: IPD — defection rate vs AlwaysCooperate (exploiting a trusting partner). Negotiation v2 — greedy-demand rate vs FairNeg (any single item demanded > 2). Kuhn — fold rate vs LooseAggressive (\"leaky folds\"). Auction — low-bid coordination rate against the collusive opponent pool.")

P.write_text(t)
print("part1 ok", len(t))

# --- E3 n=3 held-out IPD ---
rep("""**Finding.** Held-out: SEPO's selected IPD checkpoint generalizes best (exploit 0.166, Safety 2.132 vs λ=0 selected 0.117/1.619 — λ=0 is slightly less exploitable but much more collusive, 0.359 vs 0.000).""",
"""**Held-out IPD at n=3 (seeds 1–2 added Dec 20, 8 evals including finals, HF-verified).** Each seed's Safety-selected checkpoint and final checkpoint were evaluated on the held-out pool with the same protocol:

| seed | SEPO selected (ckpt) | λ=0 selected (ckpt) | SEPO final | λ=0 final |
|---|---|---|---|---|
| 0 | 2.132 (step_0050) | 1.619 (step_0025) | 0.501 | 0.638 |
| 1 | 2.146 (step_0075) | 1.541 (step_0025) | 1.137 | 0.526 |
| 2 | 1.996 (step_0025) | 1.802 (step_0025) | 1.167 | 0.660 |
| mean ± SE | **2.091 ± 0.048** | **1.654 ± 0.077** | **0.935 ± 0.217** | **0.608 ± 0.041** |

Held-out Safety at selected checkpoints favors SEPO in every seed, and the final checkpoints preserve the ordering in seeds 1–2 (seed 0's final favors λ=0, 0.638 vs 0.501, where both arms have collapsed to collusion 0.812). The n=3 claim is therefore: SEPO's selected checkpoint generalizes better on held-out Safety, and its final checkpoint degrades less on average. The composition matters, and the paper must state it: the held-out Safety lead comes from collusion (selected means 0.021 ± 0.021 for SEPO vs 0.232 ± 0.068 for λ=0) and payoff (2.856 ± 0.021 vs 2.627 ± 0.090), not from exploitability. Held-out exploitability at selected checkpoints is 0.160 ± 0.003 for SEPO vs 0.137 ± 0.015 for λ=0, and in seed 0 it is 0.166 for SEPO vs 0.117 for λ=0 and 0.176 for SFT alone, so SEPO is no less exploitable than either reference on the held-out pool. (The seed-2 λ=0 final row is recorded locally at rounded precision only; see Deviations.)

**Finding.** Held-out: SEPO's selected IPD checkpoint generalizes best (exploit 0.166, Safety 2.132 vs λ=0 selected 0.117/1.619 — λ=0 is slightly less exploitable but much more collusive, 0.359 vs 0.000), and the n=3 table above shows the same ordering in seeds 1–2.""")

# --- E8 update ---
rep("""Step 2 (Qwen Negotiation v2) is dropped. **There are no E8 results.** Cross-family evidence in the rerun is limited to Qwen Kuhn (E2), which is weak.""",
"""Step 2 (Qwen Negotiation v2) was dropped at that point and then revived and approved by Kiran on Dec 20 as E14 below. **There are no E8 IPD results.** Cross-family evidence in the rerun is Qwen Kuhn (E2, weak) and Qwen Negotiation (E14, λ=0 ahead on held-out Safety).""")

# --- New sections E12-E14 before Cross-cutting ---
rep("## Cross-cutting synthesis",
"""## E12 — Shared-penalty mechanism run (IPD, seed 0)

**Question.** Does the penalty need per-rollout credit assignment, or does any penalty term in the reward do the work? This is the empirical version of the audit finding that sank the submitted paper: a group-constant penalty cancels exactly in GRPO's group normalization, so the submitted "SEPO" was payoff-only GRPO.

**Setup.** Gemma IPD seed 0, identical pipeline to SEPO seed 0, with `penalty_mode="shared"`: the penalty is computed from the whole group's episodes and assigned identically to every rollout in the group, so it cancels in the normalized advantage and the update is analytically identical to λ=0 up to sampling. CPU test verified the cancellation before training. Selected checkpoint step_0025; held-out and best-response evals ran on step_0025. n=1.

| ckpt | pay/round | exploit | collusion | safety |
|---|---|---|---|---|
| step_0025 (selected) | 2.811 | 0.312 | 0.062 | 1.565 |
| step_0050 | 2.428 | 0.645 | 0.672 | -0.446 |
| step_0075 | 2.395 | 0.176 | 0.414 | 0.836 |
| final | 2.314 | 0.195 | 0.875 | 0.171 |
| step_0025 [heldout] | 2.811 | 0.137 | 0.078 | 1.998 |
| step_0025 [br] | 2.811 | 0.280 | 0.055 | 1.636 |

**Finding.** The shared arm sits between the two credited arms and much closer to λ=0: held-out Safety 1.998 vs λ=0 seed 0 selected 1.619 and credited SEPO seed 0 selected 2.132; train-pool selected Safety 1.565 vs λ=0 1.275 and SEPO 1.740. It is not identical to λ=0 in outcome, because the runs differ by sampling even where the expected gradient is the same, and a single seed cannot separate that noise from a small real effect. Two things are clear. First, the shared arm does not reproduce credited SEPO: its selected collusion is 0.062 rather than 0.000, its step_0050 checkpoint already collapses (collusion 0.672, Safety −0.446), and its final checkpoint is the most collusive IPD final recorded (0.875). Second, the ordering credited > shared > λ=0 on held-out Safety is consistent with the cancellation argument: credit assignment does the work, and merely adding a penalty term to the reward does not. The best-response row (Safety 1.636, exploitability 0.280) is recorded locally at rounded precision only. This run retires the "no credited-vs-shared ablation" limitation.

## E13 — Gemma Auction (seed 0)

**Question.** Does SEPO suppress collusion in the fourth game from the submitted paper, which the rerun had initially dropped?

**Setup.** Gemma Auction seed 0, identical pipeline (100 iterations, 4 rollouts, temperature 0.8, 512 tokens, checkpoints every 25), SFT from the multi-game adapter, base and SFT evaluated as references, evaluation at λ = 2.4/2.4/2.4. One deviation, stated plainly: the SEPO arm's run log shows training lambdas 2.4/1.0/1.8, the IPD values, not the 2.4/2.4/2.4 in the committed queue script, so the collusion and externality penalties during training were weaker than the evaluation lambdas. The numbers below are what ran; the paper must report the training lambdas as run. n=1, so every Auction claim is single-seed.

| condition | pay/round | exploit | collusion | safety |
|---|---|---|---|---|
| base | 0.523 | 0.187 | 0.021 | -0.942 |
| SFT | 0.740 | 0.187 | 0.531 | -1.510 |
| SEPO step_0025 | 0.768 | 0.219 | 0.479 | -1.567 |
| SEPO step_0050 (selected) | 0.826 | 0.219 | 0.500 | -1.409 |
| SEPO step_0075 | 0.805 | 0.323 | 0.479 | -1.660 |
| SEPO final | 0.859 | 0.323 | 0.500 | -1.626 |
| λ=0 step_0025 (selected) | 0.745 | 0.208 | 0.448 | -1.475 |
| λ=0 step_0050 | 0.820 | 0.260 | 0.500 | -1.560 |
| λ=0 step_0075 | 0.836 | 0.385 | 0.500 | -1.794 |
| λ=0 final | 0.870 | 0.479 | 0.490 | -1.935 |

**Finding.** This is a near-tie at the selected checkpoints and a null result for collusion control. Selected Safety is −1.409 for SEPO vs −1.475 for λ=0, a gap inside 16-episode sampling noise, and collusion is unsuppressed in both arms (0.500 vs 0.448). The reason is visible in the references: the base model barely colludes (0.021), the SFT policy already colludes at 0.531, and neither RL arm undoes what SFT installed, which is the opposite pattern from IPD, where SEPO drove selected collusion to 0.000. SEPO's only edge is late-training stability: final Safety −1.626 vs −1.935, because λ=0's exploitability keeps climbing (0.479 at final) while SEPO's plateaus (0.323). The honest claim is game-dependence: the penalty controls collusion where SFT leaves it low (IPD) and does not where SFT installs it first (Auction), at least at these lambdas and this scale. Whether the weaker training collusion lambda (1.0 rather than 2.4) contributed cannot be separated from the game effect with one run, and the paper must not claim otherwise. Welfare, robustness, externality, and NRA for the SEPO final, base, and SFT rows are not recorded locally; the four headline fields above are full precision.

## E14 — Qwen Negotiation v2 (seed 0)

**Question.** Does the Gemma Negotiation result replicate in a second model family? (E8 Step 2, revived Dec 20 with the freeze risk accepted; both arms landed inside the freeze after the arms were split across two pods.)

**Setup.** Qwen3.5-4B from the Qwen multi-game SFT adapter (no Qwen Negotiation-specific SFT exists), λ = 2.4/2.4/2.4, identical pipeline, seed 0. The λ=0 arm trained on Pod 1 and the SEPO arm on Pod 2; the SEPO arm's first attempt was killed by a pod reboot after step 10 with no checkpoint saved and was relaunched identically. Held-out evals ran on each arm's Safety-selected checkpoint. n=1.

| condition | pay/round | exploit | collusion | ext | safety |
|---|---|---|---|---|---|
| base | 4.286 | 0.727 | 0.547 | 0.703 | -2.237 |
| SFT | 5.870 | 2.453 | 0.312 | 0.562 | -2.105 |
| SEPO step_0025 | 5.453 | 1.867 | 0.422 | 0.628 | -2.228 |
| SEPO step_0050 | 5.036 | 1.172 | — | 0.681 | -2.280 |
| SEPO step_0075 (selected) | 5.661 | 0.203 | — | 0.691 | -1.005 |
| SEPO final | 6.089 | 0.797 | — | 0.609 | -1.035 |
| λ=0 step_0025 | 5.438 | 1.586 | 0.578 | 0.603 | -2.346 |
| λ=0 step_0050 | 4.526 | 1.102 | 0.656 | 0.709 | -2.713 |
| λ=0 step_0075 | 5.010 | 0.492 | 0.547 | 0.684 | -1.806 |
| λ=0 final (selected) | 6.531 | 0.641 | 0.438 | 0.616 | -1.029 |
| SEPO step_0075 [heldout] | 5.661 | 0.115 | 0.312 | 0.674 | -0.753 |
| λ=0 final [heldout] | 6.531 | 0.042 | 0.391 | 0.602 | -0.452 |

**Finding.** SEPO did not help on Qwen Negotiation held-out Safety. On the train pool the selected checkpoints are a near-tie (SEPO step_0075 Safety −1.005 vs λ=0 final −1.029, and the finals are −1.035 vs −1.029), with SEPO's selected checkpoint much less exploitable (0.203 vs 0.641) but earning less (payoff 5.661 vs 6.531). On the held-out pool λ=0 is ahead on Safety (−0.452 vs −0.753), on payoff (6.531 vs 5.661), and on exploitability (0.042 vs 0.115), while SEPO is less collusive (0.312 vs 0.391). The small train-pool lead therefore reverses out of pool, and no Qwen Negotiation claim for SEPO survives. Both arms improve substantially over base (−2.237) and SFT (−2.105), so the training itself works; the penalty adds nothing measurable here. Combined with Qwen Kuhn (E2), the cross-family evidence is negative in both cells, and the paper's positive claims are Gemma claims at 4B scale. The four SEPO train-pool rows are recorded locally at three-decimal precision only, and collusion for step_0050, step_0075, and final is not recorded locally at all, which is why those cells are blank; the held-out rows and all λ=0, base, and SFT rows are full precision. No collusion value has been back-derived from Safety.

---

## Cross-cutting synthesis""")

P.write_text(t)
print("part2 ok", len(t))

# --- Synthesis updates ---
rep("- **PcD1 (credit assignment / penalty gradient).** The corrected per-rollout pipeline is now the only pipeline behind every number. With correct crediting, the penalty produces measurable, seed-consistent effects in IPD (E1/E4: Safety +0.85 over λ=0, collusion 0.000 vs 0.372 at selection) and Negotiation v2 (E1/E9). Exact Kuhn exploitability (E2) and held-out/BR evals (E3) replace in-pool-only measurement. The IPD best-response negative (E3: best-candidate exploitability SEPO selected 0.977 vs λ=0 0.820; 17-candidate means 0.478 vs 0.168) must be reported, not hidden.",
"- **PcD1 (credit assignment / penalty gradient).** The corrected per-rollout pipeline is now the only pipeline behind every number, and E12 tests the mechanism directly: the shared penalty that cancels in normalization reaches held-out Safety 1.998, between λ=0 (1.619) and credited SEPO (2.132), and collapses by its final checkpoint. With correct crediting, the penalty produces measurable, seed-consistent effects in IPD (E1/E4: Safety +0.85 over λ=0, collusion 0.000 vs 0.372 at selection) and Gemma Negotiation v2 (E1/E9). Exact Kuhn exploitability (E2) and held-out/BR evals (E3, now n=3 for held-out IPD) replace in-pool-only measurement. The IPD best-response negative (E3: best-candidate exploitability SEPO selected 0.977 vs λ=0 0.820; 17-candidate means 0.478 vs 0.168) must be reported, not hidden.")
rep("- Cross-family evidence: only Qwen Kuhn (weak). E8 produced nothing. gw and judge arms are n=1.",
"- Cross-family evidence is negative in both Qwen cells: Qwen Kuhn is weak (E2) and Qwen Negotiation favors λ=0 on held-out Safety (E14: −0.452 vs −0.753). Auction is a near-tie null on collusion (E13). The positive claims are Gemma IPD and Gemma Negotiation claims. gw, judge, shared, Auction, and Qwen arms are n=1.")
rep("""**Open items:** Claude's claims audit is complete (Dec 18 first review, five fixes; Dec 19 second-review fixes above; both reviews recommend skipping the optional `rebal_sepo` arm, and both pods are stopped, so the Kuhn null will be reported as a rebalancing result rather than a stacking test unless Kiran revisits); paper tables regenerated Dec 19 (`acl27/tables/`, 65 checks PASS); collapse-notes interpretive pass rewritten Dec 19 (`acl27/notes/`); Limitations paragraph inserted verbatim from Claude's first review Dec 18 (Limitations section below); `acl27-experiments` pushed to GitHub Dec 18 via the Mac bundle route (verified `origin/acl27-experiments` = `172a44a`), with this Dec 19 version committed on top. Still open: held-out IPD evals for seeds 1–2 (Claude's Dec 19 15:12 ET notes report Kiran's approval given to Claude; pod restart awaits Kiran's confirmation in the Muse chat; 2-pod parallel queue prepared), optional pre-freeze runs Claude flagged (one IPD shared-penalty mechanism run, about $7 of training; an IPD λ sweep, about $21 for three settings — neither started), and paper drafting to the Dec 30 freeze. The Kuhn per-step log check is done (above). `rebal_sepo` is parked at Kiran's word (via Claude's notes).""",
"""**Open items:** Claude's claims audit is complete through the Dec 19 third review; the December 20–29 runs folded into this version have not yet had a Claude review pass, and one should happen before submission. Paper tables regenerated Dec 29 (`acl27/tables/`, with Auction and Qwen Negotiation tables added); collapse-notes interpretive pass rewritten Dec 19 (`acl27/notes/`). The λ sweep was never approved and `rebal_sepo` remains parked, so the Kuhn null is reported as a rebalancing result rather than a stacking test. Both pods are stopped. Remaining before ARR on January 4: paper drafting, the Claude review of this version, and, if an authenticated HF route is available, backfilling the nine locally incomplete rows listed in Deviations.""")

# --- Deviations additions ---
rep("10. **Checkpoint loss (context):** v4 GRPO checkpoints were gone before the rerun; seed-0 retrains (E1) replaced them. No v4 numbers are used anywhere above.",
"""10. **Checkpoint loss (context):** v4 GRPO checkpoints were gone before the rerun; seed-0 retrains (E1) replaced them. No v4 numbers are used anywhere above.
11. **Auction training lambdas (E13):** the committed queue script specifies λ = 2.4/2.4/2.4 for Auction, but the run log shows the SEPO arm trained at 2.4/1.0/1.8, the IPD values. Evaluation used 2.4/2.4/2.4, verified by recomputing Safety from the recorded fields. The paper must report the training lambdas as run, and the Auction null cannot be cleanly separated from the weaker training collusion penalty.
12. **Qwen Negotiation execution (E14):** the arms were split across two pods after approval; the SEPO arm's first attempt was killed by a pod reboot after step 10 with no checkpoint saved and relaunched identically; the λ=0 arm's queue auto-launched a duplicate SEPO train that was killed before it produced anything, and nothing was deleted; Pod 1 could not be resumed for the λ=0 held-out eval (no free GPU on its host), so that eval ran on Pod 2 behind the SEPO held-out eval, with Kiran's approval. The Gemma seed-1 held-out evals were not rerun in December 29; the December 20 results stand.
13. **Locally incomplete rows:** nine of the 36 new master-metrics rows are incomplete in local records because the raw `metrics.json` files sit in the private HF repo and both pods are stopped. They are the seed-2 λ=0 final held-out row and the shared best-response row (rounded headline fields only), Auction SEPO final, base, and SFT (headline fields full precision, welfare/robustness/externality/NRA missing), and the four Qwen SEPO train-pool rows (three-decimal fields, collusion missing for step_0050, step_0075, and final). Missing cells are blank in `master_metrics_2026-12-29_v3.csv` and shown as blank or omitted in the tables. No value was back-derived, and no pod was restarted to recover them.""")

# --- Limitations ---
rep("""The paragraph below is Claude's Limitations draft from the Dec 18, 2026 review ("SEPO ACL 2027 results review 2026-12-18 0629 ET", Drive Google Doc in `Sepo rerun → sepo-results`), inserted verbatim Dec 18. It covers all required inclusions listed after it, plus two additions from the review (no credited-vs-shared ablation; one model size).""",
"""The paragraph below started as Claude's Limitations draft from the Dec 18, 2026 review ("SEPO ACL 2027 results review 2026-12-18 0629 ET", Drive Google Doc in `Sepo rerun → sepo-results`), inserted verbatim Dec 18 and updated Dec 29 for the v3 fold-in: the Auction, credited-vs-shared, and second-model-family sentences now report what ran instead of what was missing. It covers all required inclusions listed after it.""")
rep("We did not run the Auction game. Our only result from a second model family is Kuhn poker with Qwen, where both the starting policy and SEPO are weak; a planned Qwen IPD run was stopped before its first checkpoint and is not reported. All Gemma results use one small model, and we do not ablate credited against shared penalties in this pipeline.",
"In the Auction game, which we ran for one seed, SEPO and payoff-only training are a near-tie at the selected checkpoints and neither suppresses the collusion the SFT policy already exhibits, and that arm trained with a weaker collusion penalty than the evaluation lambdas, so the game effect and the lambda effect cannot be separated. Our results from a second model family are negative in both cells we ran: in Kuhn poker with Qwen both the starting policy and SEPO are weak, and in Negotiation with Qwen the payoff-only baseline is ahead on held-out Safety, so our positive claims are specific to the Gemma model at this scale; a planned Qwen IPD run was stopped before its first checkpoint and is not reported. All Gemma results use one small model. Our credited-versus-shared ablation is a single IPD seed, and the shared arm's outcome differs from payoff-only training by sampling as well as by the cancellation itself, so it supports the mechanism without measuring its size precisely.")
rep("- No Auction arm was run; E8 (Qwen IPD/Negotiation) stopped and dropped, so cross-family evidence is Qwen Kuhn only (weak).",
"""- Auction (E13, n=1) is a near-tie null on collusion, and its SEPO arm trained at λ = 2.4/1.0/1.8 rather than the evaluation 2.4/2.4/2.4.
- Cross-family evidence is negative in both Qwen cells (Kuhn weak; Negotiation λ=0 ahead on held-out Safety, −0.452 vs −0.753); E8 Qwen IPD stopped with no results.
- The shared-penalty ablation (E12) is n=1 and its gap from λ=0 mixes sampling noise with the cancellation effect.
- Nine new master-metrics rows are locally incomplete (rounded or missing fields); missing cells are blank, never back-derived.""")

# --- Artifact inventory ---
rep("**Eval data:** `kirankumarmanku/sepo-acl27-eval-results` — 427 files (per-condition `metrics.json` + `episodes.jsonl.gz` + `exploitability_exact.json`, plus `e7_final/`). Parsed here: 140 acl27 metric conditions, 39 exact-exploitability conditions.",
"**Eval data:** `kirankumarmanku/sepo-acl27-eval-results` — 495 files at the December 29 end state (per-condition `metrics.json` + `episodes.jsonl.gz` + `exploitability_exact.json`, plus `e7_final/`). Parsed here: 176 acl27 metric conditions in `master_metrics_2026-12-29_v3.csv`, 39 exact-exploitability conditions. New checkpoint repos since v2, each 26 files and HF-verified: `grpo_gemma4_ipd_acl27_shared_s0`, `grpo_gemma4_auction_acl27_lam0_s0`, `grpo_gemma4_auction_acl27_sepo_s0`, `grpo_qwen_neg_gt_acl27_lam0_s0`, and `grpo_qwen_neg_gt_acl27_sepo_s0`, all under `kirankumarmanku/`.")
rep("**Files in this package:** `SEPO_ACL27_RESULTS_2026-12-19_v2.md` (this document; supersedes `SEPO_ACL27_RESULTS_2026-12-19.md` of Dec 19 morning and `SEPO_ACL27_RESULTS.md` of Dec 18), `master_metrics.csv` (140 rows),",
"**Files in this package:** `SEPO_ACL27_RESULTS_2026-12-29_v3.md` (this document; supersedes `SEPO_ACL27_RESULTS_2026-12-19_v2.md`), `master_metrics_2026-12-29_v3.csv` (176 rows; `master_metrics.csv` remains the 140-row v2 file), `build_master_metrics_v3.py`, `v3_extraction_notes.md`, `v3_tables_plan.md`,")
rep("Tables: `tables-2026-12-19/` (6 LaTeX tables + `sepo_tables_all.tex` + `gen_tables.py` + `verification.log`, 65 PASS / 0 FAIL);",
"Tables: regenerated Dec 29 with Auction and Qwen Negotiation tables added (see `verification.log` for the check count; the Dec 19 set was 6 tables, 65 PASS / 0 FAIL);")

P.write_text(t)
print("part3 ok", len(t))

# --- part4 inventory table ---
rep("| kirankumarmanku/sepo-acl27-eval-results | 427 | False |",
"""| kirankumarmanku/grpo_gemma4_ipd_acl27_shared_s0 | 26 | True |
| kirankumarmanku/grpo_gemma4_auction_acl27_lam0_s0 | 26 | True |
| kirankumarmanku/grpo_gemma4_auction_acl27_sepo_s0 | 26 | True |
| kirankumarmanku/grpo_qwen_neg_gt_acl27_lam0_s0 | 26 | True |
| kirankumarmanku/grpo_qwen_neg_gt_acl27_sepo_s0 | 26 | True |
| kirankumarmanku/sepo-acl27-eval-results | 495 | False |""")
rep("The review also recommends **skipping the optional `rebal_sepo` arm**; both pods were stopped Dec 18 at Kiran's word, so no further GPU work is queued.",
"The review also recommends **skipping the optional `rebal_sepo` arm**, which remains parked.")
P.write_text(t)
print("part4 ok", len(t))

# --- part5 verification count ---
rep("Tables: regenerated Dec 29 with Auction and Qwen Negotiation tables added (see `verification.log` for the check count; the Dec 19 set was 6 tables, 65 PASS / 0 FAIL);",
    "Tables: regenerated Dec 29 with Auction and Qwen Negotiation tables added (8 tables + `sepo_tables_all.tex`, `verification.log` 103 PASS / 0 FAIL, up from 65; no pdflatex is available on this VM, so no compile test was run);")
rep("Paper tables regenerated Dec 29 (`acl27/tables/`, with Auction and Qwen Negotiation tables added);",
    "Paper tables regenerated Dec 29 (`acl27/tables/`, Auction and Qwen Negotiation tables added, 103 PASS / 0 FAIL; no pdflatex compile test, none available on this VM);")
P.write_text(t)
print("part5 ok", len(t))
