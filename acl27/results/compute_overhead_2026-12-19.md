# Compute overhead — SEPO vs payoff-only GRPO (Dec 19, 2026)

Answers the EMNLP-review point that compute overhead was not reported. No new runs: measured from Hugging Face sync-commit timestamps (train end) and recorded launch times in the queue monitor log. All runs: 100 GRPO iterations on one A40 (RunPod, $0.597/h), identical pipeline and rollout budget across arms (4 rollouts per group, temperature 0.8, max 512 new tokens, checkpoints every 25 steps).

## Method

Each GRPO run synced its checkpoint directory to a private HF repo in a single commit at train end (`acl27 sync <run>`). Queues ran trains back-to-back on the same pod (train → sync → next train), so a second train's wall-clock is the interval between the two sync commits. First-in-queue trains use the launch time recorded in the monitor log. Sync upload itself takes minutes and is included in both arms alike. `log.json` records per-step metrics but no timestamps, so per-step times are wall-clock ÷ 100.

## Train wall-clock by arm

| Game | λ=0 (h) | SEPO (h) | min/step (both arms) |
|---|---|---|---|
| IPD | 11.69 (s0), 12.24 (s1), 11.21 (s2) | 11.22 (s0, back-to-back after λ=0 s0) | 6.7–7.3 |
| Kuhn | 10.15 (s2); 12.73 (s1, includes a pod-reboot gap) | 10.38 (s0, back-to-back after λ=0 s0) | 6.1–6.2 (clean runs) |
| Negotiation v2 | 21.41 (s0), 21.65 (s1), 22.82 (s2) | 21.54 (s0, back-to-back after λ=0 s0) | 12.8–13.7 |
| IPD group-weighted (E10) | — | 12.24 (single run) | 7.3 |
| IPD judge/RLAIF (E11) | — | 13.01 (single run) | 7.8 |
| Kuhn rebal λ=0 (E6) | ≤9.94 (SFT-sync to GRPO-sync bound) | — | — |
| Neg rebal λ=0 (E6) | ≤18.73 (bound, includes interleaved evals) | — | — |
| Qwen Kuhn SEPO (E2) | — | ≈120–135 (≈81 min/step) | ≈81 |

Per-run detail: `compute_overhead_2026-12-19.csv`.

## Reading

- **SEPO's penalty adds no measurable training overhead.** In the three clean same-pod back-to-back pairs, SEPO vs λ=0 wall-clock differs by −4% (IPD s0: 11.22 vs 11.69 h), +2% (Kuhn: 10.38 vs 10.15 h across seeds), and +1% (Negotiation: 21.54 vs 21.41 h) — inside the seed-to-seed spread of λ=0 itself (IPD 11.21–12.24 h). Mechanistically this is expected: both arms generate the same rollouts against the same opponent pools, and the SEPO penalty terms (exploitability, collusion, externality) are arithmetic on episode payoffs and actions already produced by rollout scoring. Per-pool crediting changes reward assembly, not generation; there are no extra forward passes.
- **Group weighting (E10) is also free** (12.24 h, inside the IPD spread): it rescales normalized advantages.
- **The judge arm (E11) costs about 16% more wall-clock** (13.01 vs 11.22 h for SEPO seed 0). The judge scores 28 episodes per step at a measured 1.56 s/episode (bf16 smoke), about 44 s of a ~470 s step (about 9%); the remainder is run-to-run variance. A learned-reward variant therefore pays a real, if modest, inference tax that the analytic penalty does not.
- **Evaluation overhead is zero by construction**: every arm is evaluated under the identical protocol (16 episodes per opponent, 4 checkpoints, plus base/SFT references), so eval GPU time is the same for SEPO and λ=0. The only SEPO-specific eval cost is none; the Kuhn exact-exploitability computation is CPU arithmetic on recorded per-information-set strategies.
- **Scale of the rerun:** about 440 GPU-hours of GRPO training (IPD ≈70, Negotiation ≈132, Kuhn ≈62, group-weighted 12, judge 13, rebalanced ≈29, Qwen Kuhn ≈120–135) plus evaluation phases, on two A40 pods over Dec 5–17, 2026. At $0.597/h that is roughly $260 of training compute. A single SEPO run costs the same as its payoff-only control: about 11–12 GPU-hours (IPD), 10 (Kuhn), or 22 (Negotiation v2) at 4B scale.
- **Caveats:** wall-clock includes checkpoint saving and sync upload (identical across arms); generation length varies with the evolving policy, which is the main source of the ±5% spread; the Kuhn s1 λ=0 run includes a pod reboot and relaunch. Qwen Kuhn is far slower per step (≈81 min) than Gemma (≈6 min) at the same nominal size; we did not diagnose why, and no Qwen λ=0 control was run, so no cross-family overhead ratio is claimed.
