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
