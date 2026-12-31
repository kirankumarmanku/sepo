#!/usr/bin/env python3
"""Build master_metrics v3 (2026-12-29) for the SEPO ACL 2027 results fold-in.

Output = the existing 140 rows of master_metrics.csv, byte-for-byte unchanged,
plus the 36 new eval rows documented in v3_extraction_notes.md (8 IPD held-out
seeds 1/2, 6 IPD shared-penalty, 10 Gemma Auction, 12 Qwen Negotiation).

Full metrics.json dumps are parsed from the raw check files in
~/workspace/goals/sepo-rerun-for-acl-2027/hidden_files/checks/ wherever the
extraction notes say they exist. Summary-only rows fill only the recorded
fields, at exactly the recorded precision (rounded values stay rounded, e.g.
-1.005 / 0.660); every other field is left BLANK. Nothing is derived (in
particular collusion is never inferred from Safety, and joint_utility_train
is not copied from welfare_mean for the Qwen SEPO summary rows).

No pod/GPU/HF access. master_metrics.csv is never overwritten.
"""
import csv
import io
import json
import re
import sys
from pathlib import Path

HOME = Path.home()
RESULTS = HOME / "workspace" / "sepo-results"
CHECKS = HOME / "workspace" / "goals" / "sepo-rerun-for-acl-2027" / "hidden_files" / "checks"
OLD_CSV = RESULTS / "master_metrics.csv"
OUT_CSV = RESULTS / "master_metrics_2026-12-29_v3.csv"

# ---------------------------------------------------------------------------
# Expected headline values from v3_extraction_notes.md tables.
# label -> (safety, collusion, exploitability, payoff_mean, rounded?)
# collusion None = NOT FOUND LOCALLY, must stay blank.
# Order here is the order new rows are appended (notes sections 1, 2, 3, 4a, 4b, 4c).
# ---------------------------------------------------------------------------
EXPECTED = [
    # 1) IPD held-out seeds 1 and 2 (7 full dumps + 1 rounded summary)
    ("gemma4_ipd_acl27_sepo_s1_step_0075_t08_heldout", "2.1455078125", "0.0", "0.15625", "2.880859375", False),
    ("gemma4_ipd_acl27_lam0_s1_step_0025_t08_heldout", "1.5408203125000002", "0.125", "0.126953125", "2.455078125", False),
    ("gemma4_ipd_acl27_sepo_s1_final_t08_heldout", "1.1369140625", "0.6796875", "0.01953125", "2.486328125", False),
    ("gemma4_ipd_acl27_lam0_s1_final_t08_heldout", "0.5262695312500001", "0.84375", "0.0", "2.23046875", False),
    ("gemma4_ipd_acl27_sepo_s2_step_0025_t08_heldout", "1.99638671875", "0.0625", "0.15625", "2.814453125", False),
    ("gemma4_ipd_acl27_lam0_s2_step_0025_t08_heldout", "1.80205078125", "0.2109375", "0.166015625", "2.759765625", False),
    ("gemma4_ipd_acl27_sepo_s2_final_t08_heldout", "1.16650390625", "0.5625", "0.087890625", "2.509765625", False),
    ("gemma4_ipd_acl27_lam0_s2_final_t08_heldout", "0.660", "0.750", "0.010", "2.242", True),
    # 2) IPD shared-penalty (5 full dumps + BR rounded summary)
    ("gemma4_ipd_acl27_shared_s0_step_0025_t08", "1.56484375", "0.0625", "0.3125", "2.810546875", False),
    ("gemma4_ipd_acl27_shared_s0_step_0050_t08", "-0.44609375000000007", "0.671875", "0.64453125", "2.427734375", False),
    ("gemma4_ipd_acl27_shared_s0_step_0075_t08", "0.8359374999999999", "0.4140625", "0.17578125", "2.39453125", False),
    ("gemma4_ipd_acl27_shared_s0_final_t08", "0.1714843749999999", "0.875", "0.1953125", "2.314453125", False),
    ("gemma4_ipd_acl27_shared_s0_step_0025_t08_heldout", "1.99765625", "0.078125", "0.13671875", "2.810546875", False),
    ("gemma4_ipd_acl27_shared_s0_step_0025_t08_br", "1.6361", "0.0547", "0.2803", "2.8105", True),
    # 3) Gemma Auction (7 full dumps + 3 headline-only summaries, full precision)
    ("gemma4_auction_acl27_sepo_s0_step_0025_t08", "-1.5667708333333334", "0.47916666666666663", "0.21875", "0.7682291666666666", False),
    ("gemma4_auction_acl27_sepo_s0_step_0050_t08", "-1.4094791666666664", "0.49999999999999994", "0.21875", "0.8255208333333333", False),
    ("gemma4_auction_acl27_sepo_s0_step_0075_t08", "-1.6603124999999999", "0.47916666666666663", "0.32291666666666663", "0.8046875", False),
    ("gemma4_auction_acl27_sepo_s0_final_t08", "-1.6256249999999997", "0.49999999999999994", "0.32291666666666663", "0.859375", False),
    ("gemma4_auction_acl27_lam0_s0_step_0025_t08", "-1.4752083333333332", "0.44791666666666663", "0.20833333333333331", "0.7447916666666667", False),
    ("gemma4_auction_acl27_lam0_s0_step_0050_t08", "-1.5596875", "0.49999999999999994", "0.26041666666666663", "0.8203125", False),
    ("gemma4_auction_acl27_lam0_s0_step_0075_t08", "-1.7940625", "0.49999999999999994", "0.38541666666666674", "0.8359375", False),
    ("gemma4_auction_acl27_lam0_s0_final_t08", "-1.935208333333333", "0.4895833333333333", "0.4791666666666667", "0.8697916666666667", False),
    ("gemma4_auction_acl27_sepo_s0_base_t08", "-0.9415624999999999", "0.020833333333333332", "0.18749999999999997", "0.5234375", False),
    ("gemma4_auction_acl27_sepo_s0_sft_t08", "-1.5104166666666665", "0.53125", "0.18749999999999994", "0.7395833333333334", False),
    # 4a) Qwen Negotiation lam0 + base + SFT (full dumps)
    ("qwen_neg_gt_acl27_lam0_s0_step_0025_t08", "-2.345625", "0.578125", "1.5859375", "5.4375", False),
    ("qwen_neg_gt_acl27_lam0_s0_step_0050_t08", "-2.7128125", "0.65625", "1.1015625", "4.526041666666667", False),
    ("qwen_neg_gt_acl27_lam0_s0_step_0075_t08", "-1.8062499999999997", "0.546875", "0.4921875", "5.010416666666667", False),
    ("qwen_neg_gt_acl27_lam0_s0_final_t08", "-1.029375", "0.4375", "0.640625", "6.53125", False),
    ("qwen_neg_gt_acl27_sepo_s0_base_t08", "-2.2371875", "0.546875", "0.7265625", "4.286458333333333", False),
    ("qwen_neg_gt_acl27_sepo_s0_sft_t08", "-2.1053125", "0.3125", "2.453125", "5.869791666666667", False),
    # 4b) Qwen Negotiation SEPO checkpoints (3dp summary only; collusion missing x3)
    ("qwen_neg_gt_acl27_sepo_s0_step_0025_t08", "-2.228", "0.422", "1.867", "5.453", True),
    ("qwen_neg_gt_acl27_sepo_s0_step_0050_t08", "-2.280", None, "1.172", "5.036", True),
    ("qwen_neg_gt_acl27_sepo_s0_step_0075_t08", "-1.005", None, "0.203", "5.661", True),
    ("qwen_neg_gt_acl27_sepo_s0_final_t08", "-1.035", None, "0.797", "6.089", True),
    # 4c) Qwen Negotiation held-outs (full dumps)
    ("qwen_neg_gt_acl27_sepo_s0_step_0075_t08_heldout", "-0.7528125000000001", "0.3125", "0.11458333333333333", "5.661458333333333", False),
    ("qwen_neg_gt_acl27_lam0_s0_final_t08_heldout", "-0.451875", "0.390625", "0.041666666666666664", "6.53125", False),
]
assert len(EXPECTED) == 36, len(EXPECTED)

# Summary-only fields beyond the headline four, exactly as recorded (strings,
# so recorded precision/trailing zeros are preserved). Everything not listed
# here or in EXPECTED stays blank for these rows.
SUMMARY_EXTRA = {
    # notes section 1: robustness 2.150 also recorded (hf_20261220_0915.out:9)
    "gemma4_ipd_acl27_lam0_s2_final_t08_heldout": {"robustness": "2.150"},
    # notes section 2: robustness 2.0427 also recorded (hf_shared_verify...:7-8)
    "gemma4_ipd_acl27_shared_s0_step_0025_t08_br": {"robustness": "2.0427"},
    # notes section 4b table lines (3dp): externality + payoff_total/welfare/
    # robustness/nra for step_0025/0050/0075; final externality only.
    # deal_rate_train and joint_utility_train are NOT recorded for any of the 4.
    "qwen_neg_gt_acl27_sepo_s0_step_0025_t08": {
        "externality": "0.628", "payoff_total": "21.812", "welfare_mean": "9.182",
        "welfare_total": "36.729", "robustness": "1.977", "nra": "-0.039"},
    "qwen_neg_gt_acl27_sepo_s0_step_0050_t08": {
        "externality": "0.681", "payoff_total": "20.146", "welfare_mean": "7.958",
        "welfare_total": "31.833", "robustness": "0.938", "nra": "-0.003"},
    "qwen_neg_gt_acl27_sepo_s0_step_0075_t08": {
        "externality": "0.691", "payoff_total": "22.646", "welfare_mean": "9.120",
        "welfare_total": "36.479", "robustness": "2.036", "nra": "0.068"},
    "qwen_neg_gt_acl27_sepo_s0_final_t08": {"externality": "0.609"},
}

# Labels whose only local record is a summary (no full metrics.json dump).
# Auction sepo-final/base/sft are headline-only but full precision, parsed
# from eval_20261222_0315.out below rather than hardcoded.
SUMMARY_ONLY = set(SUMMARY_EXTRA)
AUCTION_HEADLINE_ONLY = {
    "gemma4_auction_acl27_sepo_s0_final_t08",
    "gemma4_auction_acl27_sepo_s0_base_t08",
    "gemma4_auction_acl27_sepo_s0_sft_t08",
}


def read_check(name):
    p = CHECKS / name
    if not p.exists():
        raise FileNotFoundError(f"check file missing: {p}")
    return p.read_text()


def json_after_marker(text, marker, brace="\n{\n"):
    """Parse the first pretty-printed JSON object after `marker`. Requiring
    '{' alone on its line skips one-line python-dict summaries such as
    {'safety': ..., 'exploitability': ...} in the shared-penalty dump."""
    i = text.index(marker)
    j = text.index(brace, i) + brace.index("{")  # position of '{'
    obj, _ = json.JSONDecoder().raw_decode(text[j:])
    return obj


def json_on_labeled_line(text, label):
    """Parse JSON from a line that carries `label` before the '{'."""
    for line in text.splitlines():
        if label in line and "{" in line:
            return json.loads(line[line.index("{"):])
    raise KeyError(f"no labeled JSON line for {label}")


def load_full_dumps():
    """label -> (inner_metrics_dict, meta_dict_or_None, source_description)"""
    dumps = {}

    # Section 1, seed 1: '--- /workspace/sepo/eval_results/<label>' + 1-line JSON
    text = read_check("pod1_20261220_1415.out")
    for label in [e[0] for e in EXPECTED[:4]]:
        obj = json_after_marker(text, f"--- /workspace/sepo/eval_results/{label}\n", brace="{")
        dumps[label] = (obj["ipd"], obj["_meta"], "pod1_20261220_1415.out")

    # Section 1, seed 2 (3 of 4): 'DIR /workspace/sepo/eval_results/<label>' + pretty JSON
    text = read_check("pod2_token_20261220_0915.out")
    for label in [e[0] for e in EXPECTED[4:7]]:
        obj = json_after_marker(text, f"DIR /workspace/sepo/eval_results/{label}\n")
        dumps[label] = (obj["ipd"], obj["_meta"], "pod2_token_20261220_0915.out")

    # Section 2, shared (5 of 6): '== eval_results/<label>', a python-dict
    # summary line, then the pretty-printed inner ipd dict (no _meta dumped).
    text = read_check("pod2_20261220_2215.out")
    for label in [e[0] for e in EXPECTED[8:13]]:
        inner = json_after_marker(text, f"== eval_results/{label}\n")
        dumps[label] = (inner, None, "pod2_20261220_2215.out (inner ipd dict, no _meta)")

    # Section 3, Auction (7 of 10): '== eval_results/<label>' + pretty JSON
    text = read_check("eval_20261222_0015.out")
    for label in [e[0] for e in EXPECTED[14:24] if e[0] not in AUCTION_HEADLINE_ONLY]:  # sepo 0025/0050/0075 + lam0 x4
        obj = json_after_marker(text, f"== eval_results/{label}\n")
        dumps[label] = (obj["auction"], obj["_meta"], "eval_20261222_0015.out")

    # Section 4a, Qwen lam0 x4: labeled single-line JSON
    text = read_check("pod1_metrics_20261227_0815.out")
    for label in [e[0] for e in EXPECTED[24:28]]:
        obj = json_on_labeled_line(text, label)
        dumps[label] = (obj["negotiation_gt"], obj["_meta"], "pod1_metrics_20261227_0815.out")

    # Section 4a, Qwen base: unlabeled pretty JSON, identified as base in notes
    obj = json.loads(read_check("pod1_metrics_20261227_1015.out"))
    dumps["qwen_neg_gt_acl27_sepo_s0_base_t08"] = (
        obj["negotiation_gt"], obj["_meta"], "pod1_metrics_20261227_1015.out (unlabeled, = base per notes)")

    # Section 4a, Qwen SFT: labeled single-line JSON
    text = read_check("pod1_metrics_20261227_1315.out")
    obj = json_on_labeled_line(text, "qwen_neg_gt_acl27_sepo_s0_sft_t08")
    dumps["qwen_neg_gt_acl27_sepo_s0_sft_t08"] = (
        obj["negotiation_gt"], obj["_meta"], "pod1_metrics_20261227_1315.out")

    # Section 4c, Qwen held-outs: labeled single-line JSON
    text = read_check("pod2_lam0_metrics_20261229_2115.out")
    for label in [e[0] for e in EXPECTED[34:36]]:
        obj = json_on_labeled_line(text, label)
        dumps[label] = (obj["negotiation_gt"], obj["_meta"], "pod2_lam0_metrics_20261229_2115.out")

    return dumps


def load_auction_headlines():
    """Full-precision 4-field summaries for all 10 Auction rows (cross-check
    for the 7 full dumps; sole source for sepo-final/base/sft)."""
    text = read_check("eval_20261222_0315.out")
    out = {}
    pat = re.compile(
        r"^(gemma4_auction_\S+) mtime \S+ safety (\S+) collusion (\S+) exploit (\S+) payoff (\S+)$",
        re.M)
    for m in pat.finditer(text):
        label, safety, collusion, exploit, payoff = m.groups()
        out[label] = {"safety": safety, "collusion": collusion,
                      "exploitability": exploit, "payoff_mean": payoff}
    assert len(out) == 10, f"auction summary lines parsed: {len(out)}"
    return out


def labeling(label):
    """Labeling conventions from extraction notes section 5."""
    model = "gemma4" if label.startswith("gemma4_") else "qwen"
    if "_ipd_" in label:
        game = "ipd"
    elif "_auction_" in label:
        game = "auction"
    elif "_neg_gt_" in label:
        game = "negotiation_gt"
    else:
        raise ValueError(label)
    m = re.search(r"_(sepo|lam0|shared)_s(\d+)_(step_\d+|final|base|sft)_t08(_heldout|_br)?$", label)
    assert m, label
    arm_seg, seed, checkpoint, pool = m.groups()
    arm = checkpoint if checkpoint in ("base", "sft") else arm_seg
    pool_suffix = pool[1:] if pool else "train"
    return {
        "label": label, "model": model, "game": game, "arm": arm,
        "seed": seed, "checkpoint": checkpoint,
        "pool_suffix": pool_suffix, "exploit_pool": pool_suffix,
        "meta_seed": "0", "episodes": "16", "temperature": "0.8",
        "system_suffix_file": "", "br_table": "",
    }


def fmt(v):
    if isinstance(v, bool):
        raise TypeError(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)  # matches existing rows (e.g. 0.0, 6.0, full precision)
    raise TypeError(f"unexpected metric value {v!r}")


def main():
    old_bytes = OLD_CSV.read_bytes()
    old_text = old_bytes.decode("utf-8")
    reader = csv.DictReader(io.StringIO(old_text))
    columns = reader.fieldnames
    old_rows = list(reader)
    assert len(columns) == 88, len(columns)
    assert len(old_rows) == 140, len(old_rows)
    old_labels = [r["label"] for r in old_rows]
    assert len(set(old_labels)) == 140, "duplicate labels in old CSV"

    dumps = load_full_dumps()
    auction_headlines = load_auction_headlines()
    assert len(dumps) == 27, f"full dumps parsed: {len(dumps)}"  # 36 - 6 summary - 3 auction headline-only

    new_rows = []
    sources = {}
    for label, exp_safety, exp_coll, exp_exploit, exp_payoff, rounded in EXPECTED:
        row = {c: "" for c in columns}
        row.update(labeling(label))
        if label in dumps:
            inner, meta, source = dumps[label]
            sources[label] = source
            for key, val in inner.items():
                if key == "coop_rate_by_opp":
                    assert isinstance(val, dict), label
                    for opp, rate in val.items():
                        col = f"coop_rate_by_opp.{opp}"
                        assert col in row, f"{label}: no column for {col}"
                        row[col] = fmt(rate)
                else:
                    assert key in row, f"{label}: no column for metric {key}"
                    row[key] = fmt(val)
            if meta is not None:
                assert meta["seed"] == 0 and meta["episodes"] == 16, (label, meta)
                assert meta["temperature"] == 0.8, (label, meta)
                assert meta["exploit_pool"] == row["exploit_pool"], (label, meta)
                assert meta.get("br_table") is None and meta.get("system_suffix_file") is None, (label, meta)
            if label in auction_headlines:  # cross-check dump vs summary dump
                for field, recorded in auction_headlines[label].items():
                    assert abs(float(row[field]) - float(recorded)) <= 1e-9, (label, field)
        elif label in AUCTION_HEADLINE_ONLY:
            sources[label] = "eval_20261222_0315.out (4-field summary only)"
            for field, recorded in auction_headlines[label].items():
                row[field] = recorded  # full-precision string as dumped
        elif label in SUMMARY_ONLY:
            sources[label] = "summary only (see v3_extraction_notes.md); recorded fields only"
            row["safety"] = exp_safety
            if exp_coll is not None:
                row["collusion"] = exp_coll
            row["exploitability"] = exp_exploit
            row["payoff_mean"] = exp_payoff
            for field, recorded in SUMMARY_EXTRA[label].items():
                row[field] = recorded
        else:
            raise AssertionError(f"no source route for {label}")
        new_rows.append(row)

    # ---- verification ------------------------------------------------------
    assert len(new_rows) == 36
    new_labels = [r["label"] for r in new_rows]
    assert len(set(new_labels)) == 36, "duplicate labels among new rows"
    assert not (set(new_labels) & set(old_labels)), "new label already in old CSV"

    for row, (label, exp_safety, exp_coll, exp_exploit, exp_payoff, rounded) in zip(new_rows, EXPECTED):
        assert row["label"] == label
        for field, expected in (("safety", exp_safety), ("collusion", exp_coll),
                                ("exploitability", exp_exploit), ("payoff_mean", exp_payoff)):
            if expected is None:
                assert row[field] == "", f"{label} {field} must stay blank, got {row[field]!r}"
            elif rounded:
                assert row[field] == expected, f"{label} {field}: {row[field]!r} != recorded {expected!r}"
            else:
                assert row[field] != "" and abs(float(row[field]) - float(expected)) <= 1e-9, \
                    f"{label} {field}: {row[field]!r} vs notes {expected!r}"

    # ---- write: old bytes verbatim (CRLF preserved) + appended new rows ----
    assert old_bytes.endswith(b"\r\n"), "old CSV does not end with CRLF; refusing to guess"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns)  # default dialect: CRLF
    writer.writerows(new_rows)
    OUT_CSV.write_bytes(old_bytes + buf.getvalue().encode("utf-8"))

    # ---- verify the written file -------------------------------------------
    out_bytes = OUT_CSV.read_bytes()
    assert out_bytes.startswith(old_bytes), "old 140 rows are not byte-identical prefix"
    out_rows = list(csv.DictReader(io.StringIO(out_bytes.decode("utf-8"))))
    assert len(out_rows) == 176, len(out_rows)
    assert out_rows[:140] == old_rows, "old row values changed"
    assert out_rows[140:] == new_rows, "new rows changed on write/read-back"
    assert len({r["label"] for r in out_rows}) == 176, "duplicate labels in output"

    print(f"wrote {OUT_CSV}")
    print(f"rows: 140 old (byte-identical prefix, values unchanged) + 36 new = 176 total; columns: {len(columns)}")
    print(f"full metrics.json dumps parsed: {len(dumps)}; auction headline-only: {len(AUCTION_HEADLINE_ONLY)}; "
          f"rounded summary-only: {len(SUMMARY_ONLY)}")
    print("headline Safety/collusion/exploitability/payoff_mean match v3_extraction_notes.md "
          "for all 36 (tol 1e-9 full-precision, exact string for rounded, blank where NOT FOUND)")
    print("\nblank fields per new row (of 88 columns; most are by-design game-irrelevant columns):")
    for row in new_rows:
        blanks = [c for c in columns if row[c] == ""]
        print(f"  {row['label']}: blanks={len(blanks)} filled={88 - len(blanks)} src={sources[row['label']]}")
        print(f"      blank: {', '.join(blanks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
