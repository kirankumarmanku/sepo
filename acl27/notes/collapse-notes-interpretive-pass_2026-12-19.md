# E7 collapse notes — interpretive pass (revised Dec 19, 2026)

**Source:** `ipd_trajectory.csv` (E7 final, 40 rows, HF-verified in `sepo-acl27-eval-results/e7_final/`), cross-checked against `master_metrics.csv`. This fills the unfilled "Reading" prompt in `ipd_collapse.md`. CoopRec = mean cooperation vs TitForTat and GrimTrigger (the E7 reciprocator definition in `e7_ipd_trajectory.py`). Collusion = defection rate vs AlwaysCooperate.

**Revision note (Dec 19):** Claude's second review (2026-12-18 0827 ET) found three claims in the Dec 17 version stronger than the data. This version fixes them: (1) "at least as severely" held on means only; per seed, SEPO seed 0 collapses hardest, so severity is now stated per seed (every seed of both arms ends collapsed; SEPO mean final CoopRec higher, worst seed lowest). (2) At the final checkpoint SEPO Safety (0.310) is below λ=0 (0.354), so the penalty does not mitigate at final; the defensible claim is early delay/reduction plus Safety-based selection. (3) The selection rule was fixed in advance, not pre-registered, and selection uses the same train-pool evaluation that is reported; the fixed-step comparison is the check that selection is not doing all the work. Suggested paper sentences no longer use em dashes.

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

Final-checkpoint Safety (train pool, mean over seeds): SEPO 0.310 (−0.031, 0.329, 0.630) vs λ=0 0.354 (0.287, 0.208, 0.568). At the final checkpoint the penalty does not mitigate; SEPO's advantage is early and at selection.

Reference points: base CoopRec 0.996 (collusion 0.016), SFT 0.957 (0.117), prompted base 1.000 (0.000), prompted SFT 0.816 (0.164). Training, not prompting, is what destroys reciprocator cooperation.

## Reading

1. **The collapse is not a SEPO-penalty artifact, but severity comparisons are per-seed, not uniform.** The arm with no penalty at all (λ=0) collapses earlier and more uniformly (onset step_0050, 3/3 seeds). On final severity the arms overlap: every seed of both arms ends substantially collapsed (final collusion at least 0.562); SEPO's mean final cooperation is higher (CoopRec 0.430 vs 0.210; final collusion means 0.667 vs 0.719), but SEPO seed 0 has the lowest final CoopRec of all six runs (0.156). If the penalty caused the collapse, λ=0 would be spared; it is not. This answers the "SEPO teaches never-cooperate" reading: never-cooperate describes collapsed final checkpoints of *both* arms, and SEPO's worst seed is the most collapsed run in the rerun.

2. **The penalty delays and reduces collapse early in training; it does not prevent collapse and does not mitigate at the final checkpoint.** Early: at step_0025 SEPO leads on CoopRec (0.911 vs 0.753) and collusion (0.055 vs 0.372, lower in every seed); at step_0050 the gap is wide (CoopRec 0.812 vs 0.240; collusion 0.221 vs 0.797). SEPO's mean CoopRec stays above 0.7 through step_0075 while λ=0 is already at 0.165, but seed 2 onsets at step_0050 alongside λ=0, so the delay is a 2-of-3-seeds effect, not a per-seed guarantee. Every seed of both arms ends substantially collapsed at step 100 (final collusion ≥ 0.562 everywhere), and final Safety does not favor SEPO (0.310 vs 0.354). The defensible claim is therefore: SEPO delays and reduces collapse early in training (steps 25–50), and Safety-based selection recovers those checkpoints. Both stretch attempts confirm the limit: group weighting (E10) collapses on the same schedule (CoopRec 0.973 → 0.633 → 0.199 → 0.219; final collusion 0.750), and the judge arm (E11) holds cooperation longest (0.969 → 0.941 → 0.770 → 0.637) but still ends at collusion 0.750 with the worst final Safety (−0.248).

3. **Final-checkpoint exploitability must not be read as safety.** Exploitability *falls* as the policy collapses (λ=0: 0.391 → 0.143; SEPO seed 0: 0.332 → 0.254) because an unconditional defector is hard to exploit. Any table that reports final checkpoints alone will flatter collapsed arms. The paper should report Safety-selected checkpoints as primary (as the tables in this package do) and show the trajectory (Table `tab:collapse`) so the selection is transparent rather than cherry-picked.

4. **Checkpoint selection is load-bearing and must be defended as such, with its limits stated.** Selected checkpoints are steps 25–75, never final. The rule (best Safety on the train pool) was fixed in advance, before E1–E11 ran, though it was not registered anywhere; it is applied identically to every arm including λ=0. Two disclosures belong with it. First, selection uses the same train-pool evaluation that is reported, so selected numbers carry winner's-curse optimism; this is not held-out early stopping. Second, the check that selection is not doing all the work is the fixed-step comparison at step_0025 with no selection: Safety 1.429 ± 0.153 (SEPO) vs 0.846 ± 0.214 (λ=0), collusion 0.055 vs 0.372, lower in every seed, and λ=0's selected checkpoint is step_0025 in all seeds, so the λ=0 selected row is itself selection-free. With those disclosures, selection is a defensible answer to a late-training degeneration that afflicts the control arm earlier and more uniformly; without them it reads as cherry-picking.

5. **Seed 2 is the variance warning.** SEPO seed 2 onsets at step_0050 (collusion 0.625; CoopRec 0.504 → 0.188 at step_0075) — the delay does not hold in this seed. With n=3 the paper can claim delay in 2 of 3 seeds (and a mean CoopRec advantage through step_0075), not a per-run guarantee. Its partial recovery by step 100 (0.602) also warns against treating any single checkpoint's CoopRec as stable — eval noise is 16 episodes/opponent at temperature 0.8.

## Negotiation v2 (E7 rows, seed 0)

No collapse analogue: deal rate rises with training in both arms (base 0.490 → SEPO final 0.802, λ=0 final 0.807) and joint utility peaks at SEPO step_0075 (17.510), which is also its selected checkpoint. Prompted SFT reaches deal 0.786 / joint utility 15.776 without training. Prompting is competitive on deal-making, and on Safety the picture is mixed: prompted SFT (−0.802) trails SEPO seed 0's selected checkpoint (+0.965), but **prompted base Safety (−0.157) falls inside SEPO's per-seed selected range (−0.658 to +0.965)** — so the prompting-baseline argument is IPD-specific; on Negotiation Safety, prompting is competitive and SEPO's edge is payoff/welfare.

## Suggested paper sentences (draft, for author edit)

- "We observe late-training collapse under GRPO with this reward in both arms: payoff-only GRPO onsets at step 50 in all seeds (collusion at least 0.5 or reciprocator cooperation below 0.5), SEPO onsets later in two of three seeds, and both arms end substantially collapsed. We have not tested whether other optimizers avoid it."
- "Every seed of both arms ends substantially collapsed (final collusion at least 0.562); SEPO's mean final cooperation is higher (0.430 vs 0.210), but its worst seed is the lowest of all runs (0.156), and final-checkpoint Safety does not favor SEPO (0.310 vs 0.354). SEPO's effect is early: at the fixed step-25 checkpoint, with no selection, Safety is 1.429 ± 0.153 vs 0.846 ± 0.214 and collusion is lower in every seed."
- "SEPO delays collapse in two of three seeds (onset step 100 vs step 50 for λ=0 in seeds 0–1; both onset at step 50 in seed 2) and preserves reciprocator cooperation at Safety-selected checkpoints (0.98 ± 0.02 vs 0.75 ± 0.09 for λ=0), but does not eliminate it; neither post-normalization group weighting nor a learned judge reward prevents final-checkpoint collapse."
- "Because collapsed defectors are hard to exploit, final-checkpoint exploitability understates harm; we therefore select checkpoints by Safety under a rule fixed in advance and applied to all arms, disclose that selection uses the reported train-pool evaluation, and report full trajectories alongside the fixed-step comparison."
