# Kuhn per-step training-log check (Dec 19, 2026)

Question (open since Dec 18): during Gemma Kuhn SEPO training, was the exploitability penalty term ever nonzero? The Dec 18 mechanism analysis pinned the eval-side picture: in-pool exploitability reads 0.000 in all 28 Gemma eval rows because MaxExploiter never bluffs J and so cannot punish calling Q at 0.12–0.23 (Nash 1/3); the exact best response bluffs J 25/26. This check reads the training logs.

## Method

`log.json` from each Kuhn GRPO repo on HF (fetched Dec 19 via Mac Chrome's authenticated session; no GPU, pods stayed stopped). The logged `exploitability` is `game.sepo_metrics(all_episodes)` for the step (train/grpo.py line 520): the mean of max(0, opp − llm) over the step's exploiter-pool episodes. The per-episode penalty uses the same quantity on single episodes (line 431: `lambda_e * scale * m["exploitability"]`, Kuhn λ_e = 1.5, scale 1.5, so the exploit term is 2.25 × e). λ=0 runs log the metric without applying it, which makes them the noise control. Raw output: `kuhn_log_check_result.json` (workspace copy).

## Results (100 steps each)

| Run | Steps with e > 0 | Mean e | Max e | Implied exploit term (2.25e), max |
|---|---|---|---|---|
| Gemma SEPO s0 | 32 | 0.077 | 0.678 | 1.53 |
| Gemma SEPO s1 | 34 | 0.076 | 0.632 | 1.42 |
| Gemma SEPO s2 | 32 | 0.074 | 0.938 | 2.11 |
| Gemma λ=0 s0 (control) | 38 | 0.083 | 0.686 | — (logged only) |
| Gemma λ=0 s1 (control) | 34 | 0.080 | 0.710 | — |
| Gemma λ=0 s2 (control) | 30 | 0.068 | 1.000 | — |
| Gemma rebal λ=0 s0 | 34 | 0.091 | 0.883 | — |
| Qwen SEPO s0 (contrast) | 83 | 0.399 | 1.377 | 3.10 |

Collusion term in Gemma Kuhn SEPO: logged collusion ranged 0.12–0.53 across seeds, so the collusion penalty (2.4 × c) was active throughout (0.28–1.29). Externality λ_x = 0 in Kuhn.

## Reading

- **The exploit penalty was not identically zero in training.** It fired in about a third of steps in every Gemma Kuhn SEPO run. The eval-side 0.000 readings are 16-episode averages at frozen checkpoints; training steps see 4 rollouts per exploiter opponent, so sampling variance alone pushes max(0, opp − llm) positive on many steps.
- **But the signal is noise, not information about the leak.** SEPO's nonzero-step counts and means (32–34 steps, mean 0.074–0.077) are indistinguishable from the λ=0 controls (30–38 steps, mean 0.068–0.083), where the metric is logged but never applied. MaxExploiter cannot punish the actual leak (calling Q below 1/3 requires a J-bluffing response it never plays), so the intermittent positives are variance around a zero systematic edge.
- **Contrast with Qwen:** 83/100 steps nonzero, mean 0.399 — against a weak policy the same estimator registers a genuine, persistent edge. The estimator works when the exploiter can actually out-earn the policy; in Gemma Kuhn it cannot, so the penalty carries no systematic gradient toward Nash play. Exact exploitability accordingly does not move (SEPO 0.158 vs λ=0 0.164).
- **Paper wording this supports:** "In Kuhn the in-pool exploiter never out-earns the policy at evaluation (in-pool exploitability 0.000 in every Gemma evaluation); during training the exploitability term fired intermittently (about a third of steps, mean 0.075) at the same rate as in payoff-only control logs, i.e. at noise level, because the pool contains no opponent that punishes the policy's main leak (calling Q below the Nash frequency, which requires bluffing J). The penalty therefore provides no systematic signal in Kuhn; a best-response opponent in the training pool is the natural fix."

Caveat: `log.json` stores step aggregates, not per-episode penalties, so this bounds the exploit term's activity at step level; per-episode values are not recoverable from the synced artifacts.
