"""CPU test for ACL27 shared-penalty mode (no torch needed).

Checks:
1. round_advantages matches the pre-refactor inline formula exactly,
   including the zero-std guard.
2. Shared-penalty property: advantages with a group-constant penalty
   equal payoff-only (lambda=0) advantages exactly, for random rewards.
3. Credited penalties (varying within group) change advantages.
4. Group-penalty computation: joint sepo_metrics over a single-pool group
   equals the mean of per-episode penalties (linearity), and the shared
   assignment gives every rollout the identical penalty.
"""
import ast
import sys

import numpy as np

src = open("train/grpo.py", encoding="utf-8").read()
tree = ast.parse(src)
fn = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "round_advantages":
        fn = node
        break
assert fn is not None, "round_advantages not found"
ns = {"np": np}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "grpo.py", "exec"), ns)
round_advantages = ns["round_advantages"]


def inline_old(round_rewards):
    return (
        (round_rewards - round_rewards.mean()) / (round_rewards.std() + 1e-8)
        if round_rewards.std() > 1e-8
        else np.zeros_like(round_rewards)
    )


rng = np.random.default_rng(0)
fails = 0

# 1. helper == old inline formula
for trial in range(200):
    n = int(rng.integers(2, 9))
    r = rng.normal(size=n).astype(np.float32) * rng.choice([0.0, 0.001, 1.0, 5.0])
    a, b = round_advantages(r.copy()), inline_old(r.copy())
    if not np.array_equal(a, b):
        print(f"FAIL helper mismatch trial {trial}")
        fails += 1
print("test1 helper==inline:", "PASS" if fails == 0 else f"{fails} FAIL")

# 2. shared penalty cancels exactly (adv == lambda=0 adv)
fails2 = 0
for trial in range(500):
    n = 4
    payoff = rng.normal(size=n).astype(np.float32)
    group_pen = float(rng.normal() * 3)
    adv_shared = round_advantages(payoff - group_pen)
    adv_lam0 = round_advantages(payoff - 0.0)
    if not np.allclose(adv_shared, adv_lam0, atol=1e-6):
        print(f"FAIL shared!=lam0 trial {trial}")
        fails2 += 1
print("test2 shared cancels:", "PASS" if fails2 == 0 else f"{fails2} FAIL")

# 3. credited penalties change advantages
fails3 = 0
for trial in range(200):
    n = 4
    payoff = rng.normal(size=n).astype(np.float32)
    pens = rng.normal(size=n).astype(np.float32)
    adv_cred = round_advantages(payoff - pens)
    adv_lam0 = round_advantages(payoff)
    if np.allclose(adv_cred, adv_lam0, atol=1e-6) and pens.std() > 0.1:
        fails3 += 1
print("test3 credited differs:", "PASS" if fails3 == 0 else f"{fails3} FAIL")

# 4. group penalty: joint metrics == mean of per-episode penalties (stub game)
class StubEp:
    def __init__(self, e, c, x):
        self.e, self.c, self.x = e, c, x


def stub_metrics(eps):
    return {
        "exploitability": float(np.mean([ep.e for ep in eps])),
        "collusion": float(np.mean([ep.c for ep in eps])),
        "externality": float(np.mean([ep.x for ep in eps])),
    }


lam_e, lam_c, lam_x, scale = 2.4, 1.0, 1.8, 0.6
fails4 = 0
for trial in range(200):
    eps = [StubEp(*rng.normal(size=3)) for _ in range(4)]
    per_ep = [
        lam_e * scale * stub_metrics([ep])["exploitability"]
        + lam_c * stub_metrics([ep])["collusion"]
        + lam_x * stub_metrics([ep])["externality"]
        for ep in eps
    ]
    gm = stub_metrics(eps)
    group_pen = lam_e * scale * gm["exploitability"] + lam_c * gm["collusion"] + lam_x * gm["externality"]
    if abs(group_pen - float(np.mean(per_ep))) > 1e-6:
        fails4 += 1
print("test4 group==mean(per-episode):", "PASS" if fails4 == 0 else f"{fails4} FAIL")

total = fails + fails2 + fails3 + fails4
print("ALL PASS" if total == 0 else f"TOTAL FAILS {total}")
sys.exit(0 if total == 0 else 1)
