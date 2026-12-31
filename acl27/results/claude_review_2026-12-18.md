## SEPO ACL 2027 results review
Dec 18, 2026 · @Kiran
## Summary
The package supports one strong claim and reports two honest nulls. In IPD, payoff-only GRPO learns to exploit a trusting partner within 25 steps and SEPO stops it: collusion is 0.000 in all three SEPO seeds against 0.281 to 0.484 for λ=0, and every SEPO seed beats every λ=0 seed on Safety and payoff. Kuhn is a tie (exact exploitability 0.158 vs 0.164, base 0.169) and the IPD best-response number goes against SEPO.

Every headline number in your message traces to master_metrics.csv or kuhn_exact_exploitability.csv (see Number trace). Five things need fixing before they go in the paper:

Kuhn rebalancing: 0.0883 is the best exact value, not the Safety-selected one. The selection rule picks step_0050, 0.1288. Using 0.0883 selects on the test metric.
Collapse timing: SEPO seed 2 collapses by step 50 too (reciprocator cooperation 0.504, collusion 0.625). “SEPO delays collapse” holds in two of three seeds.
Negotiation prompting: the prompted base model has Safety −0.157, inside SEPO’s three-seed range (−0.091 ± 0.529), with exploitability 0.242 against SEPO’s 2.672. “Prompting is not a substitute” holds on payoff, not on Safety.
IPD best response: 0.478 vs 0.168 is the average over the 17-candidate family, not the best candidate. Recompute the per-candidate maximum from episodes.jsonl.gz (CPU only) before calling it a best response.
Judge gate: the 4-bit judge passed the original Spearman gate (0.632) and the bf16 judge failed it (0.366). The results file says only that 4-bit was “worse”. Say plainly that you chose bf16 for separation and then amended the gate.

On significance, n=3 makes t-tests weak (IPD Safety Welch p ≈ 0.06, Negotiation Safety p ≈ 0.27). Report seed-level ordering instead: on IPD Safety, payoff and collusion, and on Negotiation Safety, all three SEPO seeds sit above all three λ=0 seeds. With three seeds a side that is the strongest result possible (exact permutation p = 1/20 one-sided).

My call on rebal_sepo: don’t run it. Report rebalancing as the Kuhn answer and SEPO as the IPD and Negotiation answer.
## Claims audit
The rerun answers GChc best, STW2 partly, and PcD1 only on measurement, not on mechanism.


Original claims to drop or weaken:

Kuhn: drop any claim that SEPO improves Kuhn. State the null with both numbers and the base model (0.158 vs 0.164 vs 0.169; Welch p ≈ 0.87). Selection-free, over all 12 checkpoints per arm, it is 0.177 vs 0.173. Give the likely reason: in-pool exploitability is 0.000 in every Gemma Kuhn eval and λx is 0, so in Kuhn SEPO probably differs from λ=0 only by the fold-rate penalty. That is inferred from eval files; check the training logs for a nonzero exploit term before you write it.
Negotiation Safety: say SEPO raises Safety over λ=0 in every seed but yields a positive-Safety negotiator in one of three. Exploitability stays high (2.672 ± 0.722); the base model is far less exploitable (0.336) because it closes fewer deals (deal rate 0.490 vs 0.781 to 0.797). Frame SEPO against its SFT start (exploitability 5.773), not against base.
Best response: report it in the main text as a negative. Call it a 17-candidate adaptive pool until the per-candidate maximum is computed.
IPD against SFT: a reviewer will notice SFT alone has Safety 1.520. The honest story is that SEPO keeps SFT’s safety and removes its collusion (0.117 to 0.000), while payoff-only RL degrades it (0.846). Say that directly.
## Table placement
Keep IPD, Negotiation, Kuhn exact and generalization in the main paper, and move the collapse trajectories into the main paper as one figure with the full table in the appendix. The LaTeX tables were not in the package, so this reviews the tables as laid out in SEPO_ACL27_RESULTS.md.


Why the collapse goes in the main paper: STW2’s cooperation concern and your checkpoint-selection defense both rest on it. If it sits only in the appendix, a reviewer can say the main tables hide that every final checkpoint collapses. One six-line figure of reciprocator cooperation by step (ipd_trajectory.pdf) costs little space.

Two additions that strengthen the IPD table:

A fixed-step row at step_0025, with no selection: Safety 1.429 ± 0.153 vs 0.846 ± 0.214, collusion 0.055 ± 0.032 vs 0.372 ± 0.060. The collusion gap holds in every seed without selection.
A note on eval spread: the same λ=0 checkpoint (seed 0, step_0025) reads collusion 0.281, 0.359 and 0.141 in its train, held-out and BR eval runs. Check whether the collusive opponent is the same in all three modes. If it is, that spread is sampling noise, and it belongs in the footnote on 16-episode evals.
## Collapse framing
“Mitigated, not eliminated” overclaims on two counts: the penalty does not mitigate the final state, and checkpoint selection avoids collapse rather than mitigating it. collapse-notes-interpretive-pass.md was not found in the Drive folder, anywhere else in Drive, or on GitHub (acl27-experiments is still at e01c325; the push via the Mac is pending). So this checks the same sentences as they stand in SEPO_ACL27_RESULTS.md (summary point 4, E7 and E10 findings) and ipd_collapse.md, whose “Reading” prompt is still unfilled.


Checkpoint-selection defense, in the order a reviewer needs it:

Same rule for every arm: best train-pool Safety among the four saved checkpoints. If the runbook dated Dec 5 fixes this rule, say it was set before training.
Holds without selection: at the fixed step_0025, collusion is 0.055 ± 0.032 for SEPO vs 0.372 ± 0.060 for λ=0, lower in every seed; Safety 1.429 vs 0.846.
Held-out check: the selected SEPO checkpoint, rerun on held-out exploiters, scores Safety 2.132 vs 1.619. That is seed 0 only. Picking the best of four noisy estimates biases the train-pool number upward for both arms, and the held-out rerun is the unbiased one.
What it doesn’t fix: selection needs a Safety evaluation during training, and a deployed run without one would end in a collapsed policy. Say so.

Paragraph you could use (no em dashes):

Every IPD arm we trained collapses toward defection late in training, including payoff-only GRPO, so the collapse is not caused by the SEPO penalty. Payoff-only GRPO collapses by step 50 in all three seeds; SEPO keeps reciprocator cooperation at or above 0.84 through step 75 in two of three seeds and collapses by step 50 in the third. Neither post-normalization group weighting nor a learned judge reward prevents it (one seed each). We therefore report checkpoints selected by training-pool Safety, using the same rule for every arm; at a fixed early checkpoint with no selection, SEPO’s collusion rate is lower than payoff-only GRPO’s in every seed. Final-checkpoint exploitability is lower after collapse because a policy that always defects is hard to exploit, and we do not treat it as evidence of safety.
## Limitations draft
This draft covers all seven items you listed, plus two a reviewer will raise anyway: no credited-vs-shared ablation, and one model size. It uses no figures beyond settings, so nothing in it needs re-tracing.

Limitations. Several of our results rest on single runs. The group-weighting and judge-reward variants, the rebalanced-data arm and the prompting baselines each use one seed, and we treat them as exploratory; only the main comparison between SEPO and payoff-only GRPO uses three seeds per game. The judge baseline uses an untuned reward weight (λ_j = 2.4) and an untuned judge from the policy’s own model family, so it is a weak instance of learned-reward training, not a test of RLAIF in general. We also amended that judge’s validation gate after its smoke test: the original gate correlated judge scores with the full analytic penalty, and we removed proportionate-deterrence episodes from that comparison because the rubric, like SEPO’s exploitability term, deliberately does not penalize them. A 4-bit version of the judge passed the original gate; we used the bf16 version because it separated harmful from clean episodes more sharply. Our IPD best-response evaluation searches a fixed family of 17 candidate strategies in a single pass of 16 episodes each, so it approximates a best response rather than computing one, and under it SEPO’s selected checkpoint is more exploitable than the payoff-only baseline’s. All evaluations use 16 episodes per opponent at temperature 0.8, so differences of a few hundredths in any metric are within sampling noise. Exact Kuhn exploitability is computed from per-information-set strategies estimated from play, and information sets visited fewer than 10 times are filled with the policy’s pooled action rate, which limits the precision of small differences. In Kuhn poker SEPO does not improve exact exploitability over payoff-only training, while rebalancing the supervised data does. We did not run the Auction game. Our only result from a second model family is Kuhn poker with Qwen, where both the starting policy and SEPO are weak; a planned Qwen IPD run was stopped before its first checkpoint and is not reported. All Gemma results use one small model, and we do not ablate credited against shared penalties in this pipeline. Finally, every IPD arm we trained eventually collapses toward defection, so our IPD results depend on selecting checkpoints by training-pool Safety; we report the full trajectories.

Edits to consider:

If you won’t disclose the 4-bit gate result here, put it in the E11 appendix. Leaving it out anywhere is the riskier choice.
The Kuhn null sentence can move to the results section if Limitations runs long; ACL doesn’t count Limitations toward the 8 pages.
## rebal_sepo call
Don’t run it: a clean positive stacking result is unlikely (I’d put it below one in five), and one seed couldn’t carry the claim even if it came back positive. Report rebalancing as the Kuhn answer and SEPO as the IPD and Negotiation answer.

No channel for the penalty to act: in-pool Kuhn exploitability is 0.000 in every Gemma eval and λx is 0, so in Kuhn SEPO likely adds only the fold-rate term to λ=0 (inferred from evals; the training logs would confirm). Fold rate is not what exact exploitability measures.
RL from the rebalanced start made things worse: rebalanced SFT alone is 0.1199; rebal_lam0 goes 0.0883, 0.1288, 0.1393, 0.1611 by checkpoint. The low point at step 25 is not the one Safety selects (step 50, 0.1288).
Selection can’t find a good checkpoint: in-pool Kuhn Safety barely tracks exact exploitability (r = −0.21 across 33 Gemma checkpoints). A good rebal_sepo checkpoint would probably not be selected, and picking it by exact exploitability would be selecting on the test metric.
One seed can’t show stacking: the seed-to-seed SE on exact exploitability is about 0.02. To beat rebal_lam0’s selected 0.1288 by a margin a reviewer accepts, rebal_sepo would need roughly 0.09 or lower at its selected checkpoint. Even then it is n=1 against n=1, and two more seeds (about $24 and 40 GPU-hours more) would collide with the Dec 30 freeze.

The framing you get instead is a finding, not a gap. SEPO controls failures that show up in the training pool’s rewards: collusion in IPD and exploitation in Negotiation. Kuhn’s weakness is invisible to the in-pool exploiter, so the penalty never sees it, and better data does more. That motivates exact or best-response terms in the loop as future work.

If you want to spend on Kuhn anyway: a cheaper and more useful check is a fixed-step comparison, step_0050 for every arm, which needs no new runs: SEPO 0.152 vs λ=0 0.150, the best step for both. For IPD, two items would strengthen the paper more than rebal_sepo. First, recompute the best-response maximum from the dumped episodes (CPU, no GPU cost). Second, if budget allows, run held-out evals for the seed 1 and 2 selected checkpoints (evals only, no training). Both are your call; I haven’t started anything.
## Number trace
All headline numbers match the CSVs to the third decimal; the only problem is which Kuhn rebalancing checkpoint the 0.088 comes from. I recomputed each seed’s Safety-selected checkpoint from master_metrics.csv (train pool, Gemma rows only) and joined kuhn_exact_exploitability.csv on the label.


Numbers that trace to other files: reciprocator cooperation and Negotiation deal rates come from ipd_trajectory.csv (deal rate is also a column of master). The judge-gate figures (Spearman 0.366 and 0.628, 4-bit 0.632) come from e11_smoke_summary.json. If the rule is literally “master or kuhn only”, add those two files to the paper’s provenance note.

Files not found: collapse-notes-interpretive-pass.md and the LaTeX tables. I checked the Drive results folder, a Drive-wide text search, and the acl27-experiments branch on GitHub, which still shows e01c325. checkpoint_inventory.csv and ipd_trajectory.pdf were in the folder; I did not need them for these checks.

Checks run: Welch t-tests and exact 3-vs-3 orderings are computed from the per-seed selected values. The selection-free Kuhn means average all 12 trained checkpoints per arm.