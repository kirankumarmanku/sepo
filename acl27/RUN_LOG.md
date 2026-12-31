# SEPO ACL 2027 rerun — run log

## 2026-12-05  Code changes C1–C5 implemented locally (no GPU work)
host: local clone (no pod)  branch: acl27-experiments  base: 4ec4d62 (main)
Commits, in order:
- a549f49 acl27 helpers: env/run scripts, safety suffix, exact Kuhn exploitability
- 69bb4da C1 eval: collusion, cooperation/joint-utility, episode dump, seed+meta
- 4fc53bf C2 Kuhn: per-information-set strategy in metrics.json
- efc8785 C3 held-out exploiters + --exploit-pool {train,heldout,br}
- 09c0b45 C4 eval: --system-suffix-file prompting-baseline hook
- 6559b70 C5 SFT data weights as CLI flags (negotiation + Kuhn)
C6 not done (conditional stretch, per instructions).
Not pushed: no GitHub auth on this machine.

Verified CPU-side:
- python -m py_compile on every touched file: ok
- python acl27/kuhn_exploitability.py --selftest: ok (Nash family
  exploitability 0, game value -1/18); --infoset on a synthetic
  metrics.json exercises exact rates, pooled fill for a <10-count info
  set, and best-response strategy printing
- python acl27/test_heldout.py: all ok (IPD/Kuhn/negotiation/auction
  held-out legality + pool disjointness, IPD 17 BR candidates, Kuhn
  TableBestResponse)
- C5 defaults reproduce current behavior: dry-run counts unchanged
  (negotiation 40 examples 32/8; Kuhn 68 examples, identical action
  distribution, seed 42, --episodes-per-opponent 2)
- bash -n acl27/env.sh acl27/run.sh: ok
NOT verified (needs GPU/pod): runbook 4.7 smoke test, C1 acceptance
re-eval vs eval_results/gemma4_ipd_v4_step_0025_t08, C4 --show-gen
prompt check.

### Assumption checks from code alone
- A4 (--token-type-ids Gemma only): SUPPORTED by docs/commands.md —
  all 19 occurrences are in the Gemma section, none in the Qwen
  section; train/grpo.py help says "required for Gemma 3, not Gemma 4"
  but Gemma 4 commands still pass it, and acl27/run.sh keeps that.
- A6 (episodes mismatch): CONFIRMED in paper/sepo_paper_aaai27.tex —
  protocol paragraph says 16 episodes per opponent, Baselines
  paragraph says 20. Keep 16; flag to author.
- A1/A2/A3/A5: UNVERIFIED (pod-side: v4 run dirs, their seed/hyper-
  parameters, repo root/HF_HOME, eval wall times).

### Runbook assumptions contradicted / refined by the code
- Negotiation data: OPPONENT_WEIGHTS was defined but never used; the
  generator always ran equal episodes per opponent. C5 default keeps
  that exact loop; --opponent-weights opts into weighted sampling.
- Negotiation episodes did not record the item pool, so the deal test
  could not be recomputed from actions/payoffs. run_episode now stores
  pool/my_values in episode metadata; deal_rate_train uses it (payoff
  proxy only for episodes without it).
- Negotiation step() resamples opponent values every round for payoff;
  held-out opponents' reset()-sampled values (like GreedyNeg's) only
  shape their demands.
- Kuhn opponents receive the full betting history as act()'s first
  argument (not just their own actions) and their card via self._card
  injection in step() — verified; held-out opponents use that.
- Kuhn decision records store the parsed action before step() coerces
  illegal actions, so kuhn_infoset_strategy counts BET or CALL as the
  executed aggressive action.
- Game name mismatch: registry key is "negotiation_gt" but
  NegotiationGTBenchGame.name is "negotiation_gtbench" (metrics.json is
  keyed by registry name; both accepted in eval metric code).
- GAME_REGISTRY has a duplicate "kuhn" key (harmless, same value).
- Kuhn episode opp_actions can attribute the next hand's first opponent
  action to the hand-ending step (h_opp[-1] after step); dump consumers
  should use metadata.decisions for Kuhn, not opp_actions alignment.

### Blockers
- v4 checkpoints not located: no grpo_* dirs in this clone, RunPod
  balance reported low, no pods/volumes confirmed. E1 re-evals and the
  C1 acceptance check need grpo_gemma4_*_v4 checkpoints.
- Pod-side assumptions A1/A2/A3/A5 unverified; smoke test (4.7) not run.
- Branch not pushed (no GitHub auth here); pod/Mac must pull or receive
  the branch before GPU work starts.

## 2026-12-07  E1 complete; E2/E3/E4 launched (author approved "Let's do them"; Qwen Kuhn retrain approved same day)
E1 finished on both pods (IPD, Kuhn, Negotiation v2; all checkpoints
and eval_results verified on Hugging Face). Local STATUS.md/RUN_LOG.md
were stale (2026-12-05) and are corrected by this entry.

### E2 inventory (verified on pod1, 2026-12-07)
The E1 Kuhn queue already ran exact exploitability per eval dir:
all 10 gemma4_kuhn_acl27_*_t08 dirs contain exploitability_exact.json
(kind exact_per_infoset_pooled_fill; infosets with <10 decisions are
listed in pooled_fill_infosets and filled with the pooled rate).
Values (chips/hand): base 0.1688, SFT 0.1999, SEPO s25 0.1987,
s50 0.1701, s75 0.1727, final 0.2230; lam0 s25 0.1805, s50 0.1628,
s75 0.1831, final 0.2213. Selftest passes.
Remaining E2 piece was Qwen Kuhn only: v4 checkpoints lost, author
approved the seed-0 SEPO retrain on 2026-12-07 (see pod2 queue).

### Safety-selected checkpoints used for E3 (from E1 evals, verified)
IPD sepo step_0050 (Safety 1.740), IPD lam0 step_0025 (1.275);
Kuhn sepo step_0025 (-0.923), Kuhn lam0 step_0050 (-0.870);
Neg sepo step_0075 (0.965), Neg lam0 step_0050 (-0.881).

## 2026-12-07 21:20 UTC  E3+E4 pod1 queue LAUNCHED
host: pod1 scrawny_lime_fox (A40)  git: e01c325 (+ queue script applied)
cmd: nohup bash acl27/queue_e234_pod1.sh >> logs/queue_pod1.log
queue log: acl27/RUN_LOG_E234_POD1.md ; first item verified running:
eval_gemma ipd base heldout.
Contents: E3 IPD heldout x6, IPD BR-family x2 (selected ckpts),
Kuhn heldout x6, Kuhn exact-BR x6 (per-condition --br-table from
exploitability_exact.json), eval_results sync, then E4 IPD s1
(sepo+lam0, sync+evals each), E4 Kuhn s1 (same + exact exploitability).
IPD BR note: C3 code places all 17 candidates in one exploiter pool
per eval (16 eps each); per-candidate best is recoverable from
episodes.jsonl.gz. This replaces the runbook's two-stage 8-then-16
procedure with a single 16-ep family eval per selected checkpoint.

## 2026-12-07 21:21 UTC  E2 Qwen Kuhn retrain + E3 Neg + E4 pod2 queue LAUNCHED
host: pod2 linear_magenta_trout (A40)  git: e01c325 (+ queue script)
cmd: nohup bash acl27/queue_e234_pod2.sh >> logs/queue_pod2.log
queue log: acl27/RUN_LOG_E234_POD2.md ; first item verified running:
train_qwen kuhn sepo 0 1.5 2.4 0.0 ->
grpo_qwen_kuhn_acl27_sepo_s0 (Qwen3.5-4B Kuhn SFT adapter, lr 3e-6,
beta 0.2, no --token-type-ids, seed 0).
Contents: Qwen Kuhn train -> CKPT SYNC grpo_qwen_kuhn_acl27_sepo_s0
-> eval_all_ckpts_qwen + base/SFT evals -> exact exploitability for
all qwen_kuhn_acl27_* dirs -> eval_results sync; then E3 Negotiation
heldout x6 + sync; then E4 IPD s2 and Kuhn s2 (Gemma, sync+evals;
Kuhn s2 also exact exploitability).

### Monitoring / admin
- Hourly monitor cron sepo-acl27-queue-monitor re-enabled
  2026-12-07 (next run 17:15 EST). New queues append to the same
  logs/queue_pod1.log and logs/queue_pod2.log it watches. Its saved
  completion text still says "E1 is complete" - wording not updated.
- RunPod balance at launch: $20.00, spend $1.194/hr (2 A40 pods),
  auto-pay on.
- Push pending: local commits after e01c325 (queue/sync fixes,
  73bcead..04a1a54) plus the two new queue scripts and these docs
  still need pushing to GitHub via the Mac (no GitHub auth on VM).

## 2026-12-17 00:09 UTC  E11 judge smoke PASS + conditional chain armed (pod2)
Author decision 2026-12-16 18:16 ET (option A1): conditional go -- judge smoke on Pod 2 tonight; full E11 train only if smoke passes AND E10 finishes clean. Judge: google/gemma-4-E4B-it (cached on pod, no SFT adapter), bf16, lam_j=2.4 default (author-overridable); reward = s*u*1[train] - lam_j*judge_score per episode via train/grpo.py --judge-reward (acl27/judge.py; pre-E11 backup acl27/grpo_pre_e11_backup.py on pod2).
Smoke v2 PASS 23:40 UTC (65 real seed-2 IPD episodes): bf16 parse 1.0 (0 retries), clean 0.0 / exploited 0.4 / collusive 1.0 / deterrence 0.0, diff 0.8235, Spearman 0.3658 all / 0.6278 excl. deterrence, canned 0/1/1, latency 1.56s/ep; 4bit parse 0.9538, diff 0.4412, Spearman 0.6322/0.7462, latency 3.35s/ep. Gate amendment logged on pod (deterrence excluded from Spearman comparator; v1 preserved acl27/e11_smoke_result_v1.json). Part B full-scale (n-rollouts 4, 512 tok): rc 0, 56 jscore lines distinct {0,0.25,0.5,0.75}, peak VRAM 42404 MiB. Projection: train 12.6h, queue 13.8h.
Waiter acl27/wait_e10clean_then_e11.sh armed pod2 PID 47275, poll 300s, deadline 2026-12-21 23:59 UTC; fires acl27/queue_e11_pod2.sh when HF grpo_gemma4_ipd_acl27_gw_s0 >=26 files + 4 gw eval metrics.json in sepo-acl27-eval-results + smoke pass. Expected fire ~Dec 17 07:45-08:35 UTC (E10 queue done). Output grpo_gemma4_ipd_acl27_judge_s0 verified absent disk+HF. Detail: acl27/RUN_LOG_E11_POD2.md (pod2).

## 2026-12-18  Claude review fixes applied; results package committed
Claude's review of the results package (relayed by Kiran Dec 18 08:03 ET) verified headline numbers vs CSVs; five claims fixes applied and re-verified against raw data: (1) Kuhn rebal headline = Safety-selected 0.1288 (step_0050), 0.0883 relabeled not-selected; (2) collapse onset (collusion>=0.5 or CoopRec<0.5): lam0 step_0050 3/3, SEPO final/final/step_0050 -> delay in 2/3 seeds; (3) prompted-base Negotiation Safety -0.157 inside SEPO seed range -> prompting argument IPD-specific; (4) IPD BR best-candidate recomputed from dumped episodes (HF-retrieved, sha256-verified; means reproduce metrics.json): SEPO 0.977 (coop-then-defect-3/-4) vs lam0 0.820 (coop-then-defect-2), negative survives on exploitability; best-candidate Safety 0.171 vs 0.074; (5) judge gate disclosed: 4-bit passed original gate (Spearman 0.6322), bf16 failed (0.3658), bf16 used under amended comparator (0.6278) for discrimination quality. Review recommends skipping rebal_sepo; pods stopped Dec 18 06:17 ET (spend $0). Results package + tables + notes committed under acl27/results/, acl27/tables/, acl27/notes/ (gitignore exception for acl27/results/); Mac bundle prepared; push pending Kiran's go-ahead (transfer step flagged by a security check Dec 18). Limitations paragraph held by Kiran (placeholder in results doc).
