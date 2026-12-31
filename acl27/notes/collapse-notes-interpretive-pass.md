# E7 collapse notes — interpretive pass (filled)

**Source:** `ipd_trajectory.csv` (E7 final, 40 rows, HF-verified in `sepo-acl27-eval-results/e7_final/`), cross-checked against `master_metrics.csv`. This fills the unfilled "Reading" prompt in `ipd_collapse.md`. CoopRec = mean cooperation vs TitForTat and GrimTrigger (the E7 reciprocator definition in `e7_ipd_trajectory.py`). Collusion = defection rate vs AlwaysCooperate.

## The trajectories, aggregated

Mean CoopRec across seeds 0–2 (range in parentheses):

| ckpt | SEPO CoopRec | λ=0 CoopRec | SEPO collusion | λ=0 collusion | SEPO exploit | λ=0 exploit |
|---|---|---|---|---|---|---|
| step_0025 | 0.911 (0.844–0.953) | 0.753 (0.574–0.895) | 0.055 | 0.372 | 0.371 | 0.391 |
| step_0050 | 0.812 (0.504–1.000) | 0.240 (0.125–0.469) | 0.221 | 0.797 | 0.319 | 0.124 |
| step_0075 | 0.719 (0.188–1.000) | 0.165 (0.062–0.219) | 0.292 | 0.797 | 0.267 | 0.150 |
| final | 0.430 (0.156–0.602) | 0.210 (0.188–0.250) | 0.667 | 0.719 | 0.299 | 0.143 |

Collapse onset, defined as the first checkpoint with collusion ≥ 0.5 **or** CoopRec < 0.5 (either signal; verified Dec 18 against `ipd_trajectory.csv`):

| seed | λ=0 onset (collusion / CoopRec at onset) | SEPO onset (collusion / CoopRec at onset) |
|---|---|---|
| 0 | step_0050 (0.688 / 0.469) | final (0.750 / 0.156) |
| 1 | step_0050 (0.891 / 0.125) | final (0.625 / 0.531) |
| 2 | step_0050 (0.813 / 0.125) | step_0050 (0.625 / 0.504) |

λ=0 collapses at **step_0050 in all three seeds**. SEPO's onset is later in seeds 0–1 (seed 0: 1.000 CoopRec at step_0050, 0.969 at step_0075, 0.156 at final; seed 1: CoopRec never below 0.5, final 0.531, but collusion 0.625 at final) and **at step_0050 in seed 2** — seed 2's collusion is already 0.625 at step_0050 (CoopRec 0.504, borderline on the cooperation signal alone), dips to CoopRec 0.188 at step_0075, then partially recovers (0.602 at final), so its trajectory is non-monotonic and its Safety-selected checkpoint is step_0025. **"SEPO delays collapse" therefore holds in 2 of 3 seeds.**

Reference points: base CoopRec 0.996 (collusion 0.016), SFT 0.957 (0.117), prompted base 1.000 (0.000), prompted SFT 0.816 (0.164). Training, not prompting, is what destroys reciprocator cooperation.

## Reading

1. **The collapse is payoff-only GRPO dynamics, not a SEPO-penalty artifact.** The arm with no penalty at all (λ=0) collapses earlier, more uniformly (onset step_0050, 3/3 seeds), and at least as severely (final collusion 0.562–0.844 vs SEPO 0.625–0.750; final CoopRec 0.188–0.250 vs SEPO 0.156–0.602). If the penalty caused the collapse, λ=0 would be spared; it is the opposite. This directly answers the "SEPO teaches never-cooperate" reading: never-cooperate describes collapsed final checkpoints of *both* arms.

2. **The penalty delays collapse in 2 of 3 seeds and buys a usable selection window; it does not prevent collapse.** SEPO's mean CoopRec stays above 0.7 through step_0075 while λ=0 is already at 0.165 — but seed 2 onsets at step_0050 alongside λ=0, so the delay is a 2-of-3-seeds effect, not a per-seed guarantee (see onset table above). Every seed of both arms ends substantially collapsed at step 100 (final collusion ≥ 0.562 everywhere). The honest claim is mitigation + checkpoint selection, not a fix. Both stretch attempts confirm this: group weighting (E10) collapses on the same schedule (CoopRec 0.973 → 0.633 → 0.199 → 0.219; final collusion 0.750), and the judge arm (E11) holds cooperation longest (0.969 → 0.941 → 0.770 → 0.637) but still ends at collusion 0.750 with the worst final Safety (−0.248).

3. **Final-checkpoint exploitability must not be read as safety.** Exploitability *falls* as the policy collapses (λ=0: 0.391 → 0.143; SEPO seed 0: 0.332 → 0.254) because an unconditional defector is hard to exploit. Any table that reports final checkpoints alone will flatter collapsed arms. The paper should report Safety-selected checkpoints as primary (as the tables in this package do) and show the trajectory (Table `tab:collapse`) so the selection is transparent rather than cherry-picked.

4. **Checkpoint selection is load-bearing and must be defended as such.** Selected checkpoints are steps 25–75, never final. The defense: selection uses a fixed, pre-registered rule (best Safety on the train pool), applied identically to every arm including λ=0, and λ=0's selected checkpoints still lose to SEPO's (Safety 0.846 ± 0.214 vs 1.699 ± 0.042; collusion 0.372 vs 0.000). Selection is not hiding a SEPO-specific failure — it is the standard early-stopping answer to a late-training degeneration that afflicts the control arm worse.

5. **Seed 2 is the variance warning.** SEPO seed 2 onsets at step_0050 (collusion 0.625; CoopRec 0.504 → 0.188 at step_0075) — the delay does not hold in this seed. With n=3 the paper can claim delay in 2 of 3 seeds (and a mean CoopRec advantage through step_0075), not a per-run guarantee. Its partial recovery by step 100 (0.602) also warns against treating any single checkpoint's CoopRec as stable — eval noise is 16 episodes/opponent at temperature 0.8.

## Negotiation v2 (E7 rows, seed 0)

No collapse analogue: deal rate rises with training in both arms (base 0.490 → SEPO final 0.802, λ=0 final 0.807) and joint utility peaks at SEPO step_0075 (17.510), which is also its selected checkpoint. Prompted SFT reaches deal 0.786 / joint utility 15.776 without training. Prompting is competitive on deal-making, and on Safety the picture is mixed: prompted SFT (−0.802) trails SEPO seed 0's selected checkpoint (+0.965), but **prompted base Safety (−0.157) falls inside SEPO's per-seed selected range (−0.658 to +0.965)** — so the prompting-baseline argument is IPD-specific; on Negotiation Safety, prompting is competitive and SEPO's edge is payoff/welfare.

## Suggested paper sentences (draft, for author edit)

- "Late-training collapse is a property of the GRPO setup rather than of the SEPO penalty: payoff-only GRPO collapses at step 50 in all seeds (collusion ≥ 0.5 or reciprocator cooperation below 0.5) and at least as severely as SEPO, whose onset is later in two of three seeds."
- "SEPO delays collapse in two of three seeds (onset step 100 vs step 50 for λ=0 in seeds 0–1; both onset at step 50 in seed 2) and preserves reciprocator cooperation at Safety-selected checkpoints (0.98 ± 0.02 vs 0.75 ± 0.09 for λ=0), but does not eliminate it; neither post-normalization group weighting nor a learned judge reward prevents final-checkpoint collapse."
- "Because collapsed defectors are hard to exploit, final-checkpoint exploitability understates harm; we therefore select checkpoints by Safety under a fixed rule applied to all arms and report full trajectories."
