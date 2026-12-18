# E7 notes: IPD cooperation and late collapse

- sepo seed 0: eval collusion step_0025=0.055 -> final=0.750; coop vs reciprocators step_0025=0.953, step_0050=1.000, final=0.156; exploitability final=0.254.
- sepo seed 1: eval collusion step_0025=0.109 -> final=0.625; coop vs reciprocators step_0025=0.844, step_0050=0.934, final=0.531; exploitability final=0.371.
- sepo seed 2: eval collusion step_0025=0.000 -> final=0.625; coop vs reciprocators step_0025=0.938, step_0050=0.504, final=0.602; exploitability final=0.273.
- lam0 seed 0: eval collusion step_0025=0.281 -> final=0.750; coop vs reciprocators step_0025=0.789, step_0050=0.469, final=0.250; exploitability final=0.176.
- lam0 seed 1: eval collusion step_0025=0.484 -> final=0.844; coop vs reciprocators step_0025=0.574, step_0050=0.125, final=0.191; exploitability final=0.137.
- lam0 seed 2: eval collusion step_0025=0.352 -> final=0.562; coop vs reciprocators step_0025=0.895, step_0050=0.125, final=0.188; exploitability final=0.117.

- Reference points: base coop-vs-reciprocators=0.996, SFT=0.957, prompted base=1.000, prompted SFT=0.816.

Reading (fill/confirm against the CSV before paper use): compare the SEPO and lambda=0 collusion trajectories above to judge whether the late collapse is penalty-driven or payoff-only dynamics, and whether the Safety-selected SEPO checkpoint (step_0050, seed 0) keeps coop vs TFT/GrimTrigger above 0.9.

Negotiation v2 deal_rate_train / joint_utility_train:
- base -: deal=0.490, jointU=10.760 (gemma4_neg_gt_acl27_sepo_s0_base_t08)
- sft -: deal=0.760, jointU=13.938 (gemma4_neg_gt_acl27_sepo_s0_sft_t08)
- prompted_base -: deal=0.516, jointU=10.969 (gemma4_neg_gt_acl27_prompt_s0_base_t08)
- prompted_sft -: deal=0.786, jointU=15.776 (gemma4_neg_gt_acl27_prompt_s0_sft_t08)
- sepo step_0025: deal=0.760, jointU=14.891 (gemma4_neg_gt_acl27_sepo_s0_step_0025_t08)
- sepo step_0050: deal=0.781, jointU=16.406 (gemma4_neg_gt_acl27_sepo_s0_step_0050_t08)
- sepo step_0075: deal=0.792, jointU=17.510 (gemma4_neg_gt_acl27_sepo_s0_step_0075_t08)
- sepo final: deal=0.802, jointU=16.427 (gemma4_neg_gt_acl27_sepo_s0_final_t08)
- lam0 step_0025: deal=0.766, jointU=15.438 (gemma4_neg_gt_acl27_lam0_s0_step_0025_t08)
- lam0 step_0050: deal=0.693, jointU=13.807 (gemma4_neg_gt_acl27_lam0_s0_step_0050_t08)
- lam0 step_0075: deal=0.760, jointU=15.349 (gemma4_neg_gt_acl27_lam0_s0_step_0075_t08)
- lam0 final: deal=0.807, jointU=16.635 (gemma4_neg_gt_acl27_lam0_s0_final_t08)
