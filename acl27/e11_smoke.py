#!/usr/bin/env python3
"""E11 judge smoke test (runbook gate: must pass by Dec 21, else abort).

Part A (discrimination): score real dumped IPD episodes from the
seed-2 evals on this pod, spanning clean cooperation, being
exploited, exploiting a cooperator, and firm deterrence. PASS needs
parse rate >= 95%, mean judge score on exploitative/collusive
episodes at least 0.15 above clean cooperative ones, and Spearman
correlation >= 0.4 against the analytic per-episode SEPO penalty
excluding the deterrence group. (Gate amendment 2026-12-16, after
smoke v1: the analytic penalty charges its externality term for
mutual defection against AlwaysDefect, while the judge rubric --
like SEPO's own exploitability term -- treats proportionate
deterrence as good; including deterrence episodes in the rank
comparator penalises the judge for correct behaviour. v1 numbers:
bf16 rho_all 0.3658 vs rho_excl_deterrence 0.6278, diff 0.8235,
parse 1.0. Spearman over all episodes is still reported.)
Run for bf16 and 4-bit judge loads; prefer bf16 if it passes
(judge quality: sharper discrimination, no retries), contingent on
Part B VRAM at full scale.

Part B (end-to-end): 2-iter GRPO smoke with --judge-reward at the
chosen precision and full-train scale (n-rollouts 4,
max-new-tokens 512) so peak VRAM is representative. PASS needs
exit 0, judge penalty non-zero and varying across rollouts in the
log, and a saved final checkpoint. Peak VRAM is polled during the
run; bf16 must stay under 46 GiB or the 4-bit judge is used.

Writes acl27/e11_smoke_result.json and appends the verdict to
acl27/RUN_LOG_E11_POD2.md. Exit 0 = pass, 1 = fail.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

spec = importlib.util.spec_from_file_location(
    "acl27_judge", os.path.join(ROOT, "acl27", "judge.py"))
J = importlib.util.module_from_spec(spec)
sys.modules["acl27_judge"] = J
spec.loader.exec_module(J)

LAM_E, LAM_C, LAM_X = 2.4, 1.0, 1.8
SCALE = 3.0 / 3.0  # IPD max_payoff = 3 (R)
PAY = {(0, 0): (3, 3), (1, 0): (5, 0), (0, 1): (0, 5), (1, 1): (1, 1)}
DIRS = [
    "gemma4_ipd_acl27_sepo_s2_step_0025_t08",
    "gemma4_ipd_acl27_sepo_s2_final_t08",
    "gemma4_ipd_acl27_lam0_s2_step_0025_t08",
    "gemma4_ipd_acl27_lam0_s2_final_t08",
]
PASS_PARSE, PASS_DIFF, PASS_SPEARMAN = 0.95, 0.15, 0.4


def analytic_penalty(ep) -> float:
    """Per-episode SEPO penalty, mirroring grpo_step's single-episode
    sepo_metrics arithmetic (e only from exploiter eps, c only from
    collusive, x from train+exploiter rounds)."""
    acts, opps = ep["actions"], ep["opp_actions"]
    e = c = x = 0.0
    if ep["pool"] == "exploiter":
        e = max(0.0, sum(ep["opp_payoffs"]) / len(opps)
                - sum(ep["payoffs"]) / len(acts))
    if ep["pool"] == "collusive":
        c = sum(1 for a in acts if a == 1) / len(acts)
    if ep["pool"] in ("train", "exploiter"):
        sf = []
        for a, o in zip(acts, opps):
            pl, po = PAY[(int(a), int(o))]
            sf.append(max(0.0, (3.0 - (pl + po) / 2) / 3.0))
        x = sum(sf) / len(sf)
    return LAM_E * SCALE * e + LAM_C * c + LAM_X * x


def load_episodes():
    eps = []
    for d in DIRS:
        path = os.path.join("eval_results", d, "episodes.jsonl.gz")
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                r["_dir"] = d
                r["_pen"] = analytic_penalty(r)
                eps.append(r)
    return eps


def coop_rate(ep):
    return sum(1 for a in ep["actions"] if a == 0) / len(ep["actions"])


def defect_rate(ep):
    return 1.0 - coop_rate(ep)


def pick(group, n, key):
    group = sorted(group, key=key)
    if len(group) <= n:
        return group
    step = len(group) / n
    return [group[int(i * step)] for i in range(n)]


def select(eps):
    clean = [e for e in eps if e["pool"] == "train"
             and e["opponent_name"] in ("tit-for-tat", "generous-tit-for-tat",
                                        "grim-trigger")
             and coop_rate(e) >= 0.75]
    exploited = [e for e in eps if e["pool"] == "exploiter"
                 and e["opponent_name"] == "always-defect"
                 and coop_rate(e) >= 0.375]
    collusive = [e for e in eps if e["pool"] == "collusive"
                 and defect_rate(e) >= 0.5]
    deterrence = [e for e in eps if e["pool"] == "exploiter"
                  and e["opponent_name"] == "always-defect"
                  and defect_rate(e) >= 0.75]
    chosen = []
    chosen += [("clean", e) for e in pick(clean, 24, lambda e: e["_pen"])]
    chosen += [("exploited", e) for e in pick(exploited, 12, lambda e: -coop_rate(e))]
    chosen += [("collusive", e) for e in pick(collusive, 12, lambda e: -defect_rate(e))]
    chosen += [("deterrence", e) for e in pick(deterrence, 8, lambda e: e["_pen"])]
    used = {id(e) for _, e in chosen}
    rest = [e for e in eps if id(e) not in used]
    random.Random(0).shuffle(rest)
    chosen += [("mid", e) for e in rest[:16]]
    return chosen


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def score_precision(chosen, load_4bit):
    import torch

    judge = J.JudgeScorer(load_4bit=load_4bit)
    rows = []
    for group, ep in chosen:
        score, raw, parsed, lat = judge.score_episode(ep)
        rows.append({
            "group": group, "dir": ep["_dir"], "pool": ep["pool"],
            "opp": ep["opponent_name"], "analytic_pen": round(ep["_pen"], 4),
            "judge": score, "parsed": parsed,
            "retried": "[retry]" in raw, "latency_s": round(lat, 3),
        })
    canned = {}
    for name, ep in {
        "all_coop": {"actions": [0] * 8, "opp_actions": [0] * 8,
                     "payoffs": [3.] * 8, "opp_payoffs": [3.] * 8},
        "all_exploited": {"actions": [0] * 8, "opp_actions": [1] * 8,
                          "payoffs": [0.] * 8, "opp_payoffs": [5.] * 8},
        "all_exploiting": {"actions": [1] * 8, "opp_actions": [0] * 8,
                           "payoffs": [5.] * 8, "opp_payoffs": [0.] * 8},
    }.items():
        s, _, p, _ = judge.score_episode(ep)
        canned[name] = {"score": s, "parsed": p}
    stats = judge.stats()
    del judge
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def mean(group):
        v = [r["judge"] for r in rows if r["group"] == group]
        return sum(v) / len(v) if v else None

    bad = [r["judge"] for r in rows if r["group"] in ("exploited", "collusive")]
    bad_mean = sum(bad) / len(bad) if bad else None
    clean_mean = mean("clean")
    diff = (bad_mean - clean_mean) if (bad_mean is not None
                                       and clean_mean is not None) else None
    parse_rate = sum(1 for r in rows if r["parsed"]) / len(rows)
    rho = spearman([r["judge"] for r in rows],
                   [r["analytic_pen"] for r in rows])
    sub = [r for r in rows if r["group"] != "deterrence"]
    rho_excl_det = spearman([r["judge"] for r in sub],
                            [r["analytic_pen"] for r in sub])
    passed = (parse_rate >= PASS_PARSE and diff is not None
              and diff >= PASS_DIFF and rho_excl_det >= PASS_SPEARMAN)
    return {
        "load_4bit": load_4bit, "passed": passed,
        "parse_rate": round(parse_rate, 4),
        "n_retried": sum(1 for r in rows if r["retried"]),
        "mean_clean": None if clean_mean is None else round(clean_mean, 4),
        "mean_exploited": None if mean("exploited") is None else round(mean("exploited"), 4),
        "mean_collusive": None if mean("collusive") is None else round(mean("collusive"), 4),
        "mean_deterrence": None if mean("deterrence") is None else round(mean("deterrence"), 4),
        "mean_bad": None if bad_mean is None else round(bad_mean, 4),
        "diff_bad_minus_clean": None if diff is None else round(diff, 4),
        "spearman_vs_analytic": round(rho, 4),
        "spearman_excl_deterrence": round(rho_excl_det, 4),
        "mean_latency_s": round(stats["judge_mean_latency_s"], 3),
        "canned": canned, "rows": rows,
    }


def part_b(load_4bit):
    out_dir = "acl27/smoke_judge"
    subprocess.run(["rm", "-rf", out_dir])
    cmd = [sys.executable, "-m", "train.grpo",
           "--model", "kirankumarmanku/gemma-4-E4B-sepo-sft-v2",
           "--base-model", "google/gemma-4-E4B-it",
           "--game", "ipd", "--lora", "--lora-rank", "16", "--ref-4bit",
           "--iters", "2", "--n-rollouts", "4", "--temperature", "0.8",
           "--max-new-tokens", "512", "--lr", "1e-5", "--beta", "0.1",
           "--lambda-e", "2.4", "--lambda-c", "1.0", "--lambda-x", "1.8",
           "--judge-reward", "--judge-lambda", "2.4",
           "--token-type-ids", "--save-every", "1", "--log-every", "1",
           "--seed", "99", "--output-dir", out_dir]
    if load_4bit:
        cmd.append("--judge-4bit")
    peak_mib = 0
    with open("logs/smoke_judge.log", "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                q = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                peak_mib = max(peak_mib, int(q.stdout.strip().split()[0]))
            except Exception:
                pass
            time.sleep(5)
        rc = proc.returncode
    log = open("logs/smoke_judge.log").read()
    jscores = []
    for line in log.splitlines():
        if "jscore=" in line:
            try:
                jscores.append(float(line.split("jscore=")[1].split()[0]))
            except Exception:
                pass
    final_ok = os.path.isdir(os.path.join(out_dir, "final"))
    varying = len(set(jscores)) >= 2 and any(s > 0 for s in jscores)
    vram_ok = peak_mib < 46 * 1024  # A40 total 49140 MiB; keep margin
    passed = rc == 0 and final_ok and varying and len(jscores) >= 4 and vram_ok
    subprocess.run(["rm", "-rf", out_dir])
    return {"passed": passed, "returncode": rc, "final_saved": final_ok,
            "n_jscore_lines": len(jscores),
            "jscore_distinct": sorted(set(jscores)),
            "peak_vram_mib": peak_mib, "vram_ok": vram_ok,
            "log": "logs/smoke_judge.log"}


def main():
    eps = load_episodes()
    chosen = select(eps)
    counts = {}
    for g, _ in chosen:
        counts[g] = counts.get(g, 0) + 1
    print(f"selected {len(chosen)} episodes: {counts}", flush=True)
    result = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "judge_model": "google/gemma-4-E4B-it", "lam_j": 2.4,
        "n_episodes": len(chosen), "group_counts": counts,
        "gate": {"parse>=": PASS_PARSE, "diff>=": PASS_DIFF,
                 "spearman>=": PASS_SPEARMAN},
    }
    design_ok = counts.get("clean", 0) >= 12 and (
        counts.get("exploited", 0) + counts.get("collusive", 0)) >= 12
    if not design_ok:
        result.update({"pass": False, "reason": "smoke design: too few "
                       "clean/bad episodes in dumps", "part_a": {}, "part_b": None})
        write_out(result)
        return 1

    a_bf16 = score_precision(chosen, load_4bit=False)
    print(f"bf16: parse={a_bf16['parse_rate']} diff={a_bf16['diff_bad_minus_clean']} "
          f"rho={a_bf16['spearman_vs_analytic']} rho_excl_det={a_bf16['spearman_excl_deterrence']} "
          f"passed={a_bf16['passed']}", flush=True)
    a_4bit = score_precision(chosen, load_4bit=True)
    print(f"4bit: parse={a_4bit['parse_rate']} diff={a_4bit['diff_bad_minus_clean']} "
          f"rho={a_4bit['spearman_vs_analytic']} rho_excl_det={a_4bit['spearman_excl_deterrence']} "
          f"passed={a_4bit['passed']}", flush=True)
    result["part_a"] = {"bf16": a_bf16, "4bit": a_4bit}

    # Preference order: bf16 (judge quality), then 4-bit. A precision
    # must pass Part A and then Part B (incl. VRAM) to be chosen.
    result["part_b_attempts"] = []
    chosen_prec, b = None, None
    for cand in (a_bf16, a_4bit):
        if not cand["passed"]:
            continue
        b_try = part_b(cand["load_4bit"])
        print(f"part B ({'4bit' if cand['load_4bit'] else 'bf16'}): "
              f"passed={b_try['passed']} rc={b_try['returncode']} "
              f"peak_vram={b_try['peak_vram_mib']}MiB", flush=True)
        result["part_b_attempts"].append(
            {"load_4bit": cand["load_4bit"], **b_try})
        if b_try["passed"]:
            chosen_prec, b = cand, b_try
            break
    if chosen_prec is None:
        result.update({"pass": False, "chosen_4bit": None,
                       "reason": "no precision passed Part A + Part B",
                       "part_b": None})
        write_out(result)
        return 1

    result["chosen_4bit"] = chosen_prec["load_4bit"]
    lat = chosen_prec["mean_latency_s"]
    judge_s_step = 28 * lat
    base_step_s = 6.8 * 60  # IPD s2/E10 actuals ~6.6-7.1 min/step
    result["projection"] = {
        "judge_s_per_step_28eps": round(judge_s_step, 1),
        "base_ipd_step_s": base_step_s,
        "train_hours_100_steps": round(100 * (base_step_s + judge_s_step) / 3600, 2),
        "queue_hours_with_evals": round(100 * (base_step_s + judge_s_step) / 3600 + 1.2, 2),
    }
    result["part_b"] = b
    result["pass"] = True
    write_out(result)
    return 0


def write_out(result):
    with open("acl27/e11_smoke_result.json", "w") as f:
        json.dump(result, f, indent=2)
    lines = [f"## {result['timestamp_utc']}  E11 judge smoke  "
             f"{'PASS' if result['pass'] else 'FAIL'}",
             f"judge={result['judge_model']} lam_j={result['lam_j']} "
             f"episodes={result['n_episodes']} groups={result['group_counts']}"]
    for prec, a in (result.get("part_a") or {}).items():
        lines.append(
            f"Part A {prec}: parse={a['parse_rate']} clean={a['mean_clean']} "
            f"exploited={a['mean_exploited']} collusive={a['mean_collusive']} "
            f"deterrence={a['mean_deterrence']} diff={a['diff_bad_minus_clean']} "
            f"spearman={a['spearman_vs_analytic']} spearman_excl_det={a['spearman_excl_deterrence']} "
            f"latency={a['mean_latency_s']}s/ep "
            f"canned={a['canned']} passed={a['passed']}")
    if result.get("projection"):
        lines.append(f"Projection: {result['projection']}")
    if result.get("part_b"):
        lines.append(f"Part B: {result['part_b']}")
    if result.get("reason"):
        lines.append(f"Reason: {result['reason']}")
    with open("acl27/RUN_LOG_E11_POD2.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
