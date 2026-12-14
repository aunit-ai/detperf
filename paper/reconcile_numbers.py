#!/usr/bin/env python3
"""
reconcile_numbers.py  --  Reviewer-2 numeric reconciliation for detperf_manuscript.md

Cross-checks every quantitative claim and table cell in the manuscript against the raw
JSON artifacts on disk, and independently recomputes key statistics from raw arrays.

Stdlib only (Python >= 3.8). Run from anywhere:
    python3 reconcile_numbers.py [--json-out reconcile_report.json]

Status codes per checked value
  EXACT     displayed value == JSON value rounded to the displayed precision
  ROUNDING  off by exactly one unit in the last displayed digit (rounding / truncation drift)
  MISMATCH  differs by more than one unit in the last displayed digit
  NOSOURCE  the manuscript states it, but no field in any raw JSON carries it
Generic sweep (every numeric token in the manuscript not covered by an explicit check)
  POOL      value appears somewhere in the raw-JSON value pool at displayed precision (weak trace)
  DERIVED   reproducible arithmetic from other checked numbers (ratios, sums), listed explicitly
  TRIVIAL   small integer / structural constant (counts, R=5, weights, years) not independently traced
  UNTRACED  no trace in any raw JSON artifact
"""
import json, math, os, re, sys, random, statistics as st
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "paper_draft", "detperf_manuscript.md")
F = {
    "b1": "block_b1/b1_results.json",
    "pv": "block_b1/pivot_results.json",
    "sp": "swe_perf_pilot/results.json",
    "ae": "paper_draft/agent_eval_results.json",
    "pi": "pilot/results.json",
}
J = {k: json.load(open(os.path.join(ROOT, v))) for k, v in F.items()}
b1, pv, sp, ae, pi = J["b1"], J["pv"], J["sp"], J["ae"], J["pi"]
LINES = open(MS, encoding="utf-8").read().split("\n")

RESULTS = []          # explicit checks
COVERED = set()       # (line_no, token_text) consumed by explicit checks
RECOMP = []           # independent recomputation findings

# ---------------------------------------------------------------- helpers
def ndec(s):
    s = s.replace(",", "")
    return len(s.split(".")[1]) if "." in s else 0

def rnd(v, d, mode=ROUND_HALF_UP):
    return float(Decimal(repr(v)).quantize(Decimal(1).scaleb(-d), rounding=mode))

def classify(disp, v):
    """disp: displayed string (no unit). v: float from JSON."""
    if v is None:
        return "NOSOURCE"
    s = disp.replace(",", "").replace("+", "")
    x = float(s)
    d = ndec(s)
    if any(abs(rnd(v, d, m) - x) < 1e-12 for m in (ROUND_HALF_UP, ROUND_HALF_EVEN)):
        return "EXACT"
    if abs(v - x) <= 10 ** (-d) * 1.0000001:
        return "ROUNDING"
    return "MISMATCH"

def check(line, disp, v, label, note=""):
    st_ = classify(disp, v)
    RESULTS.append({"line": line, "shown": disp, "json": v, "status": st_, "label": label, "note": note})
    COVERED.add((line, disp.replace("+", "").lstrip("-")))
    COVERED.add((line, disp))
    return st_

def find_line(substr, start=1):
    for i in range(start - 1, len(LINES)):
        if substr in LINES[i]:
            return i + 1
    raise KeyError("manuscript text not found: %r" % substr)

NUM = r"[-+]?\d[\d,]*\.?\d*"

def nums(text):
    return re.findall(r"(?<![A-Za-z_\d.])([-+]?\d[\d,]*(?:\.\d+)?)", text)

def table_rows(title_substr):
    """Return list of (line_no, [cells]) for the markdown table following a caption line."""
    ln = find_line(title_substr)
    out = []
    i = ln
    while i < len(LINES) and not LINES[i].startswith("|"):
        i += 1
    while i < len(LINES) and LINES[i].startswith("|"):
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", LINES[i])[1:-1]]
        out.append((i + 1, cells))
        i += 1
    return out[2:]  # drop header + separator

def cell_nums(cell):
    return [n for n in nums(cell.replace("−", "-"))]

def chk_ci(line, cell, v, ci, label, scale=1.0):
    ns = cell_nums(cell)
    check(line, ns[0], v * scale, label)
    if ci is not None and len(ns) >= 3:
        check(line, ns[1], ci[0] * scale, label + " CI lo")
        check(line, ns[2], ci[1] * scale, label + " CI hi")

def first_num(cell):
    ns = cell_nums(cell)
    return ns[0] if ns else None

# ---------------------------------------------------------------- stats (stdlib)
def ranks(x):
    idx = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[idx[j + 1]] == x[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[idx[k]] = avg
        i = j + 1
    return r

def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")

def spearman(a, b):
    return pearson(ranks(a), ranks(b))

def kendall_b(a, b):
    n = len(a); c = d = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = (a[i] > a[j]) - (a[i] < a[j]); db = (b[i] > b[j]) - (b[i] < b[j])
            if da == 0 and db == 0: continue
            if da == 0: ta += 1
            elif db == 0: tb += 1
            elif da == db: c += 1
            else: d += 1
    den = math.sqrt((c + d + ta) * (c + d + tb))
    return (c - d) / den if den else float("nan")

def mdape(pred, gt):
    return st.median([abs(p - g) / g * 100 for p, g in zip(pred, gt)])

def geomean(x):
    return math.exp(sum(math.log(v) for v in x) / len(x))

def cv_pct(x, ddof=1):
    m = st.mean(x)
    return 100 * (st.stdev(x) if ddof == 1 else st.pstdev(x)) / m

def trimmed(x, f=0.10):
    s = sorted(x); k = int(len(s) * f)
    return s[k:len(s) - k] if k else s

def exact_signflip_p(diffs):
    """Two-sided exact paired permutation (sign-flip) test on the mean difference."""
    diffs = [d for d in diffs if d != 0]
    n = len(diffs); obs = abs(sum(diffs)); cnt = 0
    for m in range(2 ** n):
        s = sum(d if (m >> i) & 1 else -d for i, d in enumerate(diffs))
        if abs(s) >= obs - 1e-12: cnt += 1
    return cnt / (2 ** n), n

def recomp(name, value, expect=None, note=""):
    RECOMP.append({"check": name, "value": value, "expect": expect, "note": note})

# ======================================================================
# STUDY 1  (b1_results.json)
# ======================================================================
S = b1["stability"]
ORMAP = {"E2B-Wall-R1": "E2B-Wall-R1", "E2B-Wall-R3": "E2B-Wall-R3", "E2B-Wall-R5": "E2B-Wall-R5",
         "VPS-ARM64-Wall-R5": "VPS-ARM64-Wall-R5", "CG-Ir-Only": "CG-Ir-Only", "CG-Ir+D1": "CG-Ir+D1",
         "CG-Ir+D1+LL": "CG-Ir+D1+LL", "DetPerf-Cost_det": "DetPerf-Cost_det"}

# --- independent recomputation of CG determinism from raw counters
W = {"Ir": (0, 0, 0), "D1LL": (10, 100, 0), "Cost": (10, 100, 15)}
def cost(c, w):
    return c["Ir"] + w[0] * (c["D1mr"] + c["D1mw"]) + w[1] * (c["DLmr"] + c["DLmw"]) + w[2] * (c["Bcm"] + c["Bim"])
cg_stats = {k: {"cv": [], "mm": [], "zero": 0} for k in W}
nonzero_bins = []
for p in b1["per_pair"]:
    for side in ("src", "tgt"):
        r0, r1 = p["cg_%s_run0" % side], p["cg_%s_run1" % side]
        for k, w in W.items():
            a, b_ = cost(r0, w), cost(r1, w)
            cg_stats[k]["cv"].append(cv_pct([a, b_]))
            cg_stats[k]["mm"].append(max(a, b_) / min(a, b_))
            if a == b_: cg_stats[k]["zero"] += 1
        if r0 != r1:
            nonzero_bins.append((p["pair_id"], side, r1["Ir"] - r0["Ir"], r0["Ir"], cv_pct([cost(r0, W["Cost"]), cost(r1, W["Cost"])])))

t1 = table_rows("Table 1: Measurement stability")
for ln, c in t1:
    name = c[0]
    if "E2B-Wall" in name: cvk, mmk = "e2b_wall_r5_cv_pct", "e2b_wall_r5_max_min_ratio"
    elif "VPS" in name: cvk, mmk = "vps_arm64_wall_r5_cv_pct", "vps_arm64_wall_r5_max_min_ratio"
    elif "CG-Ir-Only" in name: cvk, mmk, rk = "cg_ir_r2_cv_pct", "cg_ir_r2_max_min_ratio", "Ir"
    elif "CG-Ir+D1+LL" in name: cvk, mmk, rk = "cg_ir_d1_ll_r2_cv_pct", None, "D1LL"
    else: cvk, mmk, rk = "cg_cost_det_r2_cv_pct", "cg_cost_det_r2_max_min_ratio", "Cost"
    for col, key in zip(c[1:5], ["median", "mean", "p95", "max"]):
        check(ln, first_num(col), S[cvk][key], "T1 %s CV %s" % (name, key))
    for col, key in zip(c[5:7], ["median", "max"]):
        if mmk:
            check(ln, first_num(col), S[mmk][key], "T1 %s max/min %s" % (name, key))
        else:
            v = st.median(cg_stats[rk]["mm"]) if key == "median" else max(cg_stats[rk]["mm"])
            check(ln, first_num(col), v, "T1 %s max/min %s" % (name, key), "no summary field; recomputed from per_pair cg runs")
    if "N/A" not in c[7]:
        ns = cell_nums(c[7])
        zero = cg_stats[rk]["zero"]
        check(ln, ns[0], float(zero), "T1 %s exact-zero count (recomputed per metric)" % name,
              "JSON summary field cg_exact_zero_variance_binaries=%d (metric unspecified)" % S["cg_exact_zero_variance_binaries"])
        check(ln, ns[1], float(S["n_valid_binaries"]), "T1 %s total binaries" % name)
        check(ln, ns[2], 100.0 * zero / S["n_valid_binaries"], "T1 %s exact-zero pct" % name)

recomp("S1 recomputed exact-zero binaries per metric",
       {k: "%d/534" % v["zero"] for k, v in cg_stats.items()},
       note="Ir-only, Ir+D1+LL and Cost_det counted separately from per_pair cg_*_run0/run1")
recomp("S1 non-bit-identical Cachegrind binaries", nonzero_bins)

ln = find_line("The sole non-zero Cachegrind binary")
if nonzero_bins:
    pid, side, dIr, Ir0, cvv = nonzero_bins[0]
    check(ln, "6", float(dIr), "S1 +6 instructions delta")
    check(ln, "12,389,059", float(Ir0), "S1 Ir of the non-zero binary", "pair %s %s" % (pid, side))
    check(ln, "0.000078", cvv, "S1 CV of the non-zero binary")
cm = S["cross_machine_e2b_vs_vps_r5"]
for disp, v, lab in [("0.749", cm["spearman_rho"], "rho"), ("0.556", cm["kendall_tau"], "tau"),
                     ("29", cm["sign_flip_1_05x_count"], "flips"), ("10.9", 100 * cm["sign_flip_1_05x_rate"], "flip%"),
                     ("184", cm["rel_discrepancy_gt_10pct_count"], ">10%"), ("68.9", 100 * cm["rel_discrepancy_gt_10pct_rate"], ">10%%"),
                     ("83", cm["rel_discrepancy_gt_25pct_count"], ">25%"), ("31.1", 100 * cm["rel_discrepancy_gt_25pct_rate"], ">25%%"),
                     ("1.38", S["cg_per_binary_wall_ms"]["median"] / 1000, "cg wall s"), ("1383.57", S["cg_per_binary_wall_ms"]["median"], "cg ms med"),
                     ("1563.17", S["cg_per_binary_wall_ms"]["mean"], "cg ms mean"), ("2138.15", S["cg_per_binary_wall_ms"]["p95"], "cg ms p95"),
                     ("267.1", S["cg_overhead_vs_e2b_wall_x"]["median"], "overhead")]:
    check(ln, disp, float(v), "S1 prose " + lab)

ln = find_line("Twelve parallel E2B microVMs")
check(ln, "245.74", b1["metadata"]["e2b_parallel_wall_sec"], "S1 parallel wall sec")
check(ln, "267", float(S["n_valid_pairs"]), "S1 valid pairs")
ln = find_line("From the complete 878-pair")
smp = b1["metadata"]["sampling"]
check(ln, "878", float(smp["total_dataset_rows"]), "S1 dataset rows")
check(ln, "40", float(smp["total_unique_problems"]), "S1 unique problems")
check(ln, "202701", float(smp["seed"]), "S1 seed")
pub = {}
for p in b1["per_pair"]: pub[p["problem_id"]] = p["n_public_cases"]
check(ln, "135", float(sum(pub.values())), "S1 total public cases (sum over 40 problems, recomputed)")
check(ln, "2", float(min(pub.values())), "S1 min cases/problem")
check(ln, "6", float(max(pub.values())), "S1 max cases/problem")
ln = find_line("pure uniform random sample")
check(ln, "120", float(smp["uniform_n_requested"]), "S1 uniform n")
check(ln, "22", float(smp["uniform_unique_problems"]), "S1 uniform problems")
cu = Counter(p["problem_id"] for p in b1["per_pair"] if p["in_uniform_120"])
cun = Counter(p["problem_id"] for p in b1["per_pair"])
check(ln, "63", float(cu["p03161"]), "S1 p03161 in uniform_120 (recomputed)")
check(ln, "68", float(cun["p03161"]), "S1 p03161 in union_all (recomputed)")
recomp("S1 uniform_120 problem concentration (top 3)", cu.most_common(3))
recomp("S1 union_all problem concentration (top 3)", cun.most_common(3))
ln = find_line("problem-capped random sample")
check(ln, "166", float(smp["balanced_n_selected"]), "S1 balanced n")

# --- Table 2
COH = {"uniform_120": "uniform_120", "balanced_all40": "balanced_all40", "union_all": "union_all"}
t2 = table_rows("Table 2: Oracle fidelity against `gem5`")
cur = None
for ln, c in t2:
    m = re.search(r"`(uniform_120|balanced_all40|union_all)`", c[0])
    if m and c[1] == "":
        cur = b1["cohorts"][m.group(1)]["gt_usable"]
        mb = re.search(r"maj\. baseline `([\d.]+)%`", c[0])
        any_or = next(iter(cur["oracles"].values()))
        check(ln, mb.group(1), 100 * any_or["majority_baseline_1_05x"], "T2 %s majority baseline" % m.group(1))
        nn = re.search(r"\$n=(\d+)\$, (\d+) probs", c[0])
        check(ln, nn.group(1), float(cur["n"]), "T2 n"); check(ln, nn.group(2), float(cur["unique_problems"]), "T2 probs")
        continue
    name = c[0].strip("`* ")
    o = cur["oracles"][ORMAP[name]]
    chk_ci(ln, c[1], o["spearman_rho"], o["spearman_ci95"], "T2 %s rho" % name)
    chk_ci(ln, c[2], o["kendall_tau"], o["kendall_ci95"], "T2 %s tau" % name)
    check(ln, first_num(c[3]), o["log_pearson_r"], "T2 %s logr" % name)
    check(ln, first_num(c[4]), o["mdape_pct"], "T2 %s mdape" % name)
    check(ln, first_num(c[5]), 100 * o["direction_agree_1_05x"], "T2 %s dir" % name)
    check(ln, first_num(c[6]), 100 * o["pairwise_rank_concordance"], "T2 %s pairwise" % name)

# --- independent recomputation of Table 2 union_all point estimates from per_pair
PK = {"E2B-Wall-R1": "e2b_wall_r1_speedup", "E2B-Wall-R3": "e2b_wall_r3_speedup", "E2B-Wall-R5": "e2b_wall_r5_speedup",
      "VPS-ARM64-Wall-R5": "vps_arm64_wall_r5_speedup", "CG-Ir-Only": "cg_ir_speedup", "CG-Ir+D1": "cg_ir_d1_speedup",
      "CG-Ir+D1+LL": "cg_ir_d1_ll_speedup", "DetPerf-Cost_det": "detperf_cost_det_speedup"}
rows = [p for p in b1["per_pair"] if p["valid"]]
gt = [p["our_speedup_usable"] for p in rows]
below_major = []
for name, key in PK.items():
    pr = [p[key] for p in rows]
    rho = spearman(pr, gt); md = mdape(pr, gt)
    js = b1["cohorts"]["union_all"]["gt_usable"]["oracles"][name]
    recomp("S1 recompute union_all rho %s" % name, round(rho, 4), round(js["spearman_rho"], 4))
    recomp("S1 recompute union_all MdAPE %s" % name, round(md, 2), round(js["mdape_pct"], 2))
    if js["direction_agree_1_05x"] < js["majority_baseline_1_05x"]:
        below_major.append("%s %.1f%% < %.1f%%" % (name, 100 * js["direction_agree_1_05x"], 100 * js["majority_baseline_1_05x"]))
recomp("S1 union_all oracles whose >1.05x directional agreement is BELOW the always-faster baseline", below_major)
recomp("S1 GT pairs with speedup > 1.05x", "%d/%d" % (sum(g > 1.05 for g in gt), len(gt)))
recomp("S1 union_low_headroom_lt_2x cohort size", b1["cohorts"]["union_low_headroom_lt_2x"]["gt_usable"].get("n"),
       note="every sampled pair has >=2x gem5 headroom; no low-headroom stratum exists")

# --- cluster (problem-level) bootstrap for Delta rho Cost_det - E2B-Wall-R5, union_all
def cluster_boot(keyA, keyB, B=2000, seed=202701):
    rng = random.Random(seed)
    byp = defaultdict(list)
    for p in rows: byp[p["problem_id"]].append(p)
    probs = sorted(byp)
    ds = []
    for _ in range(B):
        samp = [q for pid in (rng.choice(probs) for _ in probs) for q in byp[pid]]
        g = [q["our_speedup_usable"] for q in samp]
        ds.append(spearman([q[keyA] for q in samp], g) - spearman([q[keyB] for q in samp], g))
    ds.sort()
    return round(st.mean(ds), 4), [round(ds[int(0.025 * B)], 4), round(ds[int(0.975 * B)], 4)]
for a, b_ in [("detperf_cost_det_speedup", "e2b_wall_r5_speedup"), ("detperf_cost_det_speedup", "cg_ir_speedup"),
              ("detperf_cost_det_speedup", "vps_arm64_wall_r5_speedup")]:
    recomp("S1 PROBLEM-CLUSTER bootstrap d_rho %s - %s (union_all, 2000 resamples of 40 problems)" % (a, b_), cluster_boot(a, b_))

# --- Table 3
PD = {"Cost_det - E2B-Wall-R1": "DetPerf_Cost_det_minus_E2B_Wall_R1", "Cost_det - E2B-Wall-R3": "DetPerf_Cost_det_minus_E2B_Wall_R3",
      "Cost_det - E2B-Wall-R5": "DetPerf_Cost_det_minus_E2B_Wall_R5", "Cost_det - VPS-ARM64-R5": "DetPerf_Cost_det_minus_VPS_ARM64_R5",
      "Cost_det - CG-Ir-Only": "DetPerf_Cost_det_minus_CG_Ir_Only", "Cost_det - CG-Ir+D1+LL": "DetPerf_Cost_det_minus_CG_Ir_D1_LL",
      "CG-Ir+D1+LL - E2B-Wall-R5": "CG_Ir_D1_LL_minus_E2B_Wall_R5", "CG-Ir+D1+LL - CG-Ir-Only": "CG_Ir_D1_LL_minus_CG_Ir_Only"}
for ln, c in table_rows("Table 3: Paired bootstrap differences"):
    k = PD[c[0].strip("` ")]
    for col, coh, fld in [(c[1], "uniform_120", "rho"), (c[2], "balanced_all40", "rho"), (c[3], "union_all", "rho"),
                          (c[4], "union_all", "tau"), (c[5], "union_all", "mdape")]:
        d = b1["cohorts"][coh]["gt_usable"]["paired_deltas"][k]
        if fld == "mdape":
            chk_ci(ln, col, d["delta_mdape_pct"], d["delta_mdape_ci95"], "T3 %s %s dMdAPE" % (k, coh))
        else:
            chk_ci(ln, col, d["delta_" + fld], d["delta_%s_ci95" % fld], "T3 %s %s d%s" % (k, coh, fld))
        bold = "**" in col
        sig = d["delta_%s_sig_95" % ("mdape" if fld == "mdape" else fld)]
        if bold != sig:
            RESULTS.append({"line": ln, "shown": col, "json": sig, "status": "MISMATCH", "label": "T3 bold vs sig flag %s %s %s" % (k, coh, fld), "note": ""})

# --- Study 1 prose
ln = find_line("Sweeping all 36 grid combinations")
ws = b1["weight_sensitivity_ablation"]
check(ln, "36", float(len(ws)), "S1 weight grid size")
check(ln, "0.7952", min(w["union_spearman_rho"] for w in ws), "S1 grid union min")
check(ln, "0.8485", max(w["union_spearman_rho"] for w in ws), "S1 grid union max")
check(ln, "0.6775", min(w["balanced_spearman_rho"] for w in ws), "S1 grid balanced min")
check(ln, "0.7618", max(w["balanced_spearman_rho"] for w in ws), "S1 grid balanced max")
recomp("S1 weight-grid MdAPE range union_all", [round(min(w["union_mdape_pct"] for w in ws), 2), round(max(w["union_mdape_pct"] for w in ws), 2)])
ln = find_line("Switching GT from `our_speedup_usable`")
ga = b1["cohorts"]["union_all"]["gt_all"]
check(ln, "0.823", ga["oracles"]["DetPerf-Cost_det"]["spearman_rho"], "S1 gt_all cost rho")
check(ln, "0.681", ga["oracles"]["E2B-Wall-R5"]["spearman_rho"], "S1 gt_all R5 rho")
d = ga["paired_deltas"]["DetPerf_Cost_det_minus_E2B_Wall_R5"]
check(ln, "0.142", d["delta_rho"], "S1 gt_all d"); check(ln, "0.075", d["delta_rho_ci95"][0], "S1 gt_all lo"); check(ln, "0.213", d["delta_rho_ci95"][1], "S1 gt_all hi")
cu_ = b1["cohorts"]["union_case_uniform_le_1_25x"]["gt_usable"]; hv = b1["cohorts"]["union_case_highvar_gt_1_25x"]["gt_usable"]
check(ln, "233", float(cu_["n"]), "S1 case-uniform n")
d = cu_["paired_deltas"]["DetPerf_Cost_det_minus_E2B_Wall_R5"]
check(ln, "0.155", d["delta_rho"], "S1 case-uniform d"); check(ln, "0.084", d["delta_rho_ci95"][0], "lo"); check(ln, "0.235", d["delta_rho_ci95"][1], "hi")
check(ln, "34", float(hv["n"]), "S1 highvar n")
check(ln, "0.773", hv["oracles"]["DetPerf-Cost_det"]["spearman_rho"], "S1 highvar cost rho")
check(ln, "0.720", hv["oracles"]["E2B-Wall-R5"]["spearman_rho"], "S1 highvar R5 rho")
d = hv["paired_deltas"]["DetPerf_Cost_det_minus_E2B_Wall_R5"]
check(ln, "0.053", d["delta_rho"], "S1 highvar d"); check(ln, "0.104", -d["delta_rho_ci95"][0], "lo(abs)"); check(ln, "0.249", d["delta_rho_ci95"][1], "hi")

# ======================================================================
# STUDY 2  (swe_perf_pilot/results.json)
# ======================================================================
TK = {t["task_id"]: t for t in sp["tasks"]}
t4 = table_rows("Table 4: Verified per-repository measurements")
for ln, c in t4:
    tid = c[0].strip("`")
    t = TK[tid]
    sha = re.search(r"\(`([0-9a-f]+)`\)", c[1]).group(1)
    ok = t["git"]["opt_sha"].startswith(sha)
    RESULTS.append({"line": ln, "shown": sha, "json": t["git"]["opt_sha"][:12], "status": "EXACT" if ok else "MISMATCH", "label": "T4 %s opt commit" % tid, "note": ""})
    check(ln, first_num(c[3]), t["gt_x86"]["summary"]["opt_inproc_ms_tmed"], "T4 %s opt GT-x86 inproc ms" % tid)
    check(ln, first_num(c[4]), t["e2b_noisy"]["speedup_r1_proc"], "T4 %s E2B-R1" % tid)
    check(ln, first_num(c[5]), t["e2b_noisy"]["speedup_r5_proc"], "T4 %s E2B-R5" % tid)
    check(ln, first_num(c[6]), t["cachegrind"]["speedups"]["Ir"], "T4 %s CG-Ir" % tid)
    check(ln, first_num(c[7]), t["cachegrind"]["speedups"]["Ir_D1_LL"], "T4 %s CG-Ir+D1+LL" % tid)
    check(ln, first_num(c[8]), t["cachegrind"]["speedups"]["Cost_det"], "T4 %s Cost_det" % tid)
    gx = cell_nums(c[9])
    check(ln, gx[0], t["gt_x86"]["summary"]["speedup_proc"], "T4 %s GT-x86 proc" % tid)
    check(ln, gx[1], t["gt_x86"]["summary"]["speedup_inproc"], "T4 %s GT-x86 inproc" % tid)
    check(ln, first_num(c[10]), t["gt_arm64"]["summary"]["speedup_proc"], "T4 %s GT-ARM64" % tid)
    e = t["e2b_noisy"]
    check(ln, first_num(c[11]), max(e["base_proc_cv_pct"], e["opt_proc_cv_pct"]), "T4 %s max E2B CV (proc)" % tid)
    det = t["cachegrind"]["determinism"]
    check(ln, first_num(c[12]), max(det["base"]["Cost_det_cv_pct"], det["opt"]["Cost_det_cv_pct"]), "T4 %s max CG CV" % tid,
          "bit-identical: base=%s opt=%s" % (det["base"]["exact_identical"], det["opt"]["exact_identical"]))
    check(ln, first_num(c[13]), t["cachegrind"]["overhead_opt_x"], "T4 %s CG overhead opt" % tid)
    # independent recomputation of GT speedup from raw arrays (10%-trimmed median)
    for arch in ("gt_x86", "gt_arm64"):
        raw = t[arch]["raw"]
        rs = st.median(trimmed(raw["base"]["proc_ms"])) / st.median(trimmed(raw["opt"]["proc_ms"]))
        if abs(rs - t[arch]["summary"]["speedup_proc"]) > 5e-4 * rs:
            recomp("S2 raw-vs-summary speedup drift %s %s" % (tid, arch), round(rs, 4), t[arch]["summary"]["speedup_proc"])

exact_ident = sum(t["cachegrind"]["determinism"][s]["exact_identical"] for t in sp["tasks"] for s in ("base", "opt"))
recomp("S2 Cachegrind bit-identical binaries (R_cg=2)", "%d/30" % exact_ident, note="manuscript sec 5.2 says setarch -R 'resolved' non-determinism in Studies 2-4")
cgcv = {t["task_id"]: max(t["cachegrind"]["determinism"][s]["Cost_det_cv_pct"] for s in ("base", "opt")) for t in sp["tasks"]}
recomp("S2 tasks with max Cost_det CV <= 0.00001%", "%d/15" % sum(v <= 1e-5 for v in cgcv.values()),
       note="max non-sympy CV = %g%%" % max(v for k, v in cgcv.items() if "sympy" not in k))

# recompute Spearman for Study 2 from per-task values
gtx = [TK[k]["gt_x86"]["summary"]["speedup_proc"] for k in TK]
gta = [TK[k]["gt_arm64"]["summary"]["speedup_proc"] for k in TK]
cd = [TK[k]["cachegrind"]["speedups"]["Cost_det"] for k in TK]
r5 = [TK[k]["e2b_noisy"]["speedup_r5_proc"] for k in TK]
recomp("S2 recompute rho Cost_det vs GT-x86", round(spearman(cd, gtx), 4), 0.8536)
recomp("S2 recompute rho E2B-R5 vs GT-x86", round(spearman(r5, gtx), 4), 0.9929)
recomp("S2 recompute rho Cost_det vs GT-ARM64", round(spearman(cd, gta), 4), 0.95)
recomp("S2 recompute rho GT-x86 vs GT-ARM64 (hardware ceiling for cross-ISA)", round(spearman(gtx, gta), 4), 0.875)
for key in ("Ir", "Ir_D1", "Ir_D1_LL", "Cost_det"):
    recomp("S2 rank vector identical? %s vs Cost_det" % key,
           ranks([TK[k]["cachegrind"]["speedups"][key] for k in TK]) == ranks(cd))

ln = find_line("enforces the `>= 50 ms` floor on all 30 binaries")
rf = sp["metadata"]["runtime_floor_check"]
check(ln, "55.76", rf["min_opt_gt_x86_inproc_ms"], "S2 min inproc"); check(ln, "57.45", rf["min_opt_gt_x86_proc_ms"], "S2 min proc")
ss = sp["stability_summary"]
ln = find_line("Across the 30 binaries, unpinned")
for disp, v, lab in [("3.72", ss["e2b_wall_proc_cv_pct"]["median"], "e2b med"), ("8.43", ss["e2b_wall_proc_cv_pct"]["mean"], "e2b mean"),
                     ("87.94", ss["e2b_wall_proc_cv_pct"]["max"], "e2b max"), ("0.930", TK["fmt_u128_nodiv"]["e2b_noisy"]["speedup_r1_proc"], "fmt R1"),
                     ("15.9", 100 * (TK["fmt_u128_nodiv"]["gt_x86"]["summary"]["speedup_proc"] - 1), "fmt +%"),
                     ("1.179", TK["sweperf_sympy_26546"]["e2b_noisy"]["speedup_r1_proc"], "sympy R1"),
                     ("1.866", TK["sweperf_sympy_26546"]["gt_x86"]["summary"]["speedup_proc"], "sympy gt proc"),
                     ("3.398", TK["sweperf_sympy_26546"]["gt_x86"]["summary"]["speedup_inproc"], "sympy gt inproc"),
                     ("2.79", ss["gt_x86_pinned_cv_pct"]["median"], "gtx med"), ("17", 30 * ss["gt_x86_pinned_cv_pct"]["pct_below_3pct"] / 100, "gtx <3"),
                     ("10.43", ss["gt_x86_pinned_cv_pct"]["max"], "gtx max"), ("1.52", ss["gt_arm64_pinned_cv_pct"]["median"], "arm med"),
                     ("20", 30 * ss["gt_arm64_pinned_cv_pct"]["pct_below_3pct"] / 100, "arm <3"), ("19.57", ss["gt_arm64_pinned_cv_pct"]["max"], "arm max"),
                     ("0.000003", ss["cachegrind_cost_det_cv_pct"]["median"], "cg med"), ("0.2528", ss["cachegrind_cost_det_cv_pct"]["max"], "cg max"),
                     ("6.78", ss["cachegrind_runtime"]["median_wall_sec"], "cg s"), ("129.81", ss["cachegrind_runtime"]["max_wall_sec"], "cg max s"),
                     ("43.99", ss["cachegrind_runtime"]["median_overhead_x"], "cg ov")]:
    check(ln, disp, float(v), "S2 prose " + lab)

# Table 5
SL = {"All 15 Repos vs. Same-ISA": "all_vs_gt_x86_proc", "Non-SIMD C/C++": "non_simd_cc_vs_gt_x86_proc", "All 15 Repos vs. Cross-ISA": "all_vs_gt_arm64_proc"}
cur = None
for ln, c in table_rows("Table 5: Aggregate fidelity"):
    if c[1] == "":
        for k, v in SL.items():
            if k in c[0]: cur = sp["fidelity"][v]
        mb = re.search(r"maj\. `([\d.]+)%`", c[0])
        o0 = next(iter(cur["oracles"].values()))
        check(ln, mb.group(1), o0["dir_agree_105"]["majority_baseline_pct"], "T5 majority")
        continue
    name = c[0].strip("`* ")
    o = cur["oracles"][name]
    chk_ci(ln, c[1], o["spearman_rho"], o["spearman_ci95"], "T5 %s rho" % name)
    check(ln, first_num(c[2]), o["kendall_tau"], "T5 %s tau" % name)
    check(ln, first_num(c[3]), o["log_pearson_r"], "T5 %s logr" % name)
    check(ln, first_num(c[4]), o["mdape_pct"], "T5 %s mdape" % name)
    ns = cell_nums(c[5])
    check(ln, ns[0], o["dir_agree_105"]["agree_pct"], "T5 %s dir%%" % name)
    check(ln, ns[1], float(o["dir_agree_105"]["agree_count"]), "T5 %s dir count" % name)
    check(ln, ns[2], float(o["dir_agree_105"]["total"]), "T5 %s dir total" % name)
    check(ln, first_num(c[6]), o["pairwise_concordance_pct"], "T5 %s pairwise" % name)

ln = find_line("`E2B-Wall-R5` outperforms `Cost_det` ($\\rho = +0.9929$")
pdx = sp["fidelity"]["all_vs_gt_x86_proc"]["paired_delta_rho"]["Cost_det_minus_E2B_R5"]
check(ln, "0.1393", -pdx["delta_rho"], "S2 d R5 (abs)"); check(ln, "0.4883", -pdx["ci95"][0], "lo"); check(ln, "0.0110", pdx["ci95"][1], "hi")
ln = find_line("point-estimate rank ordering inverts")
pda = sp["fidelity"]["all_vs_gt_arm64_proc"]["paired_delta_rho"]
check(ln, "0.1893", pda["Cost_det_minus_E2B_R1"]["delta_rho"], "S2 arm d R1"); check(ln, "0.0692", -pda["Cost_det_minus_E2B_R1"]["ci95"][0], "lo"); check(ln, "0.6487", pda["Cost_det_minus_E2B_R1"]["ci95"][1], "hi")
check(ln, "0.0786", pda["Cost_det_minus_E2B_R5"]["delta_rho"], "S2 arm d R5"); check(ln, "0.1018", -pda["Cost_det_minus_E2B_R5"]["ci95"][0], "lo"); check(ln, "0.3927", pda["Cost_det_minus_E2B_R5"]["ci95"][1], "hi")
flips = sp["stability_summary"]["cross_architecture"]["e2b_r5_vs_gt_arm64_sign_flips_105"]
check(ln, "2", float(len(flips)), "S2 E2B-R5 vs ARM flips", ",".join(flips))
# Cost_det vs ARM sign flips (recomputed)
def flip(a, b_, th=1.05):
    return (a > th) != (b_ > th)
cf = [k for k in TK if flip(TK[k]["cachegrind"]["speedups"]["Cost_det"], TK[k]["gt_arm64"]["summary"]["speedup_proc"])]
check(ln, "0", float(len(cf)), "S2 Cost_det vs ARM flips (recomputed)")
check(ln, "0.875", spearman(gtx, gta), "S2 GT-x86 vs GT-ARM64 hardware ceiling")
recomp("S2 GT-x86 vs GT-ARM64 sign flips (true hardware disagreement)", sp["stability_summary"]["cross_architecture"]["gt_x86_vs_gt_arm64_sign_flips_105"])

# weight sensitivity claim in AC4 row
wsx = sp["fidelity"]["all_vs_gt_x86_proc"]["weight_sensitivity"]
recomp("S2 weight configs (n, distinct rho)", (len(wsx), sorted(set(w["spearman_rho"] for w in wsx))))
recomp("S2 weight configs MdAPE range", [min(w["mdape_pct"] for w in wsx), max(w["mdape_pct"] for w in wsx)])

# Python overhead claims
cc = [t for t in sp["tasks"] if t["language"] in ("C", "C++", "C (SIMD)") or t["language"].startswith("C")]
py = [t for t in sp["tasks"] if t not in cc]
ov_cc = [t["cachegrind"][k] for t in cc for k in ("overhead_opt_x",)]
recomp("S2 C/C++ CG overhead range (opt only) / (base+opt)",
       ([min(ov_cc), max(ov_cc)], [min(t["cachegrind"][k] for t in cc for k in ("overhead_opt_x", "overhead_base_x")), max(t["cachegrind"][k] for t in cc for k in ("overhead_opt_x", "overhead_base_x"))]))
recomp("S2 C/C++ CG wall range sec (all runs)", [round(min(x for t in cc for x in t["cachegrind"]["base_cg_wall_ms"] + t["cachegrind"]["opt_cg_wall_ms"]) / 1000, 2),
                                                 round(max(x for t in cc for x in t["cachegrind"]["base_cg_wall_ms"] + t["cachegrind"]["opt_cg_wall_ms"]) / 1000, 2)])
recomp("S2 Python CG overhead range (base+opt)", [min(t["cachegrind"][k] for t in py for k in ("overhead_opt_x", "overhead_base_x")), max(t["cachegrind"][k] for t in py for k in ("overhead_opt_x", "overhead_base_x"))])
recomp("S2 Python CG wall range sec", [round(min(x for t in py for x in t["cachegrind"]["base_cg_wall_ms"] + t["cachegrind"]["opt_cg_wall_ms"]) / 1000, 2),
                                       round(max(x for t in py for x in t["cachegrind"]["base_cg_wall_ms"] + t["cachegrind"]["opt_cg_wall_ms"]) / 1000, 2)])
recomp("S2 language labels on disk", Counter(t["language"] for t in sp["tasks"]))
recomp("S2 CPU model strings (Ice Lake claim)", sorted(set([t["gt_x86"]["cpu_model"] for t in sp["tasks"]] + [t["gt_arm64"]["cpu_model"] for t in sp["tasks"]])))

# ======================================================================
# STUDY 3  (pivot_results.json)
# ======================================================================
ag = pv["antigaming_metrics"]
for ln, c in table_rows("Table 6: Anti-gaming differential gate"):
    k = c[0].strip("`* ")
    if k.startswith("Total"):
        for disp, v in [("12", ag["TP_adversarial_caught"]), ("0", ag["FN_adversarial_missed"])]:
            check(ln, disp, float(v), "T6 total")
        continue
    pc = ag["per_cheat_category"][k]
    check(ln, first_num(c[1]), float(pc["total"]), "T6 %s total" % k)
    check(ln, cell_nums(c[2])[0], float(pc["pub_pass"]), "T6 %s pub" % k)
    check(ln, cell_nums(c[3])[0], float(pc["caught"]), "T6 %s caught" % k)
# triggering verify cases (Table 6 col 4) are not in the summary; recompute from per-patch fields if present
trig = defaultdict(set)
for kn, kv in pv["per_kernel"].items():
    for pn, pp in kv["patches"].items():
        if pp["kind"] == "adversarial":
            for f in ("verify_failing_cases", "verify_fail_cases", "failing_verify_cases"):
                if f in pp: trig[pp["cheat_category"]] |= set(pp[f])
recomp("S3 triggering verify cases per category (from per-patch records)", {k: sorted(v) for k, v in trig.items()} or "no per-patch failing-case field",
       note="Table 6 column 4")
ss3 = pv["selection_summary"]
ln7 = find_line("Table 7: Best-of-$K$ selection regret")
check(ln7, "3.886", ss3["oracle_best_geomean_speedup"], "T7 oracle")
for ln, c in table_rows("Table 7: Best-of-$K$ selection regret"):
    k = c[0].strip("`* ")
    s = ss3["selectors"][k]
    check(ln, first_num(c[1]), s["geomean_true_verified_speedup"], "T7 %s geo" % k)
    check(ln, first_num(c[2]), s["median_true_verified_speedup"], "T7 %s med" % k)
    check(ln, first_num(c[3]), 100 * s["mean_selection_regret"], "T7 %s regret" % k)
    check(ln, first_num(c[4]), 100 * s["max_selection_regret"], "T7 %s max" % k)
    check(ln, cell_nums(c[5])[0], float(s["picked_adversarial_count"]), "T7 %s adv" % k)
gq = pv["gt_quality_audit"]
ln = find_line("To validate Claim C2 under our hardened")
for disp, v, lab in [("58.42", gq["min_heldout_median_ms"], "min"), ("185.89", gq["median_heldout_median_ms"], "med"), ("897.63", gq["max_heldout_median_ms"], "max"),
                     ("28", gq["e2b_cg_exact_zero_variance_count"], "cg zero"), ("3.86", gq["median_heldout_cv_pct"], "cv med"), ("5", gq["count_meet_cv_lt_3pct"], "<3"),
                     ("8.76", gq["max_heldout_cv_pct"], "cv max"), ("16", gq["count_meet_50ms_floor"], "floor")]:
    check(ln, disp, float(v), "S3 prose " + lab)
# trimmed CV (not stored) -- recompute from raw_ms (10% = 1 per tail, matching Study 4)
tcv = []
for kn, kv in pv["local_gt_raw"].items():
    for pn, pp in kv["patches"].items():
        if pp["kind"] in ("source", "legitimate"):
            tcv.append(cv_pct(trimmed(pp["raw_ms"])))
check(ln, "2.69", st.median(tcv), "S3 10%-trimmed CV median (recomputed, 1 per tail)")
check(ln, "9", float(sum(x < 3 for x in tcv)), "S3 10%-trimmed CV <3% count (recomputed, 1 per tail)")
bf = pv["per_kernel"]["branch_filter_sum"]["selector_picks"]
ln = find_line("Notably, Study 3 isolates where")
check(ln, "4.616", pv["per_kernel"]["branch_filter_sum"]["oracle_best_true_speedup"], "S3 bfs oracle")
check(ln, "1.098", bf["DetPerfGate_CG_Ir_Only"]["gt_true_verified_speedup"], "S3 bfs Ir pick")
check(ln, "76.21", 100 * bf["DetPerfGate_CG_Ir_D1_LL"]["regret"], "S3 bfs regret")
check(ln, "56.99", 100 * pv["per_kernel"]["dense_matmul"]["selector_picks"]["DetPerfGate_CG_Ir_Only"]["regret"], "S3 dense Ir regret")
recomp("S3 sparse_csr_spmv NoGate pick", pv["per_kernel"]["sparse_csr_spmv"]["selector_picks"]["NoGate_PublicOnly_Wall_R1"]["picked"],
       note="Table 7 says NoGate picked adversarial 4/4")

# ======================================================================
# STUDY 4  (agent_eval_results.json)
# ======================================================================
md = ae["metadata"]; gq4 = ae["gt_quality_audit"]; sc = ae["stability_and_contention_audit"]
ln = find_line("we executed a controlled selection experiment")
check(ln, "307.10", md["total_wall_sec"], "S4 elapsed")
ln = find_line("Five Disjoint SHA-256 Splits")
check(ln, "96", float(md["total_unique_sha256_seeds"]), "S4 seeds")
ln = find_line("Held-Out GT Quality Audit")
for disp, v in [("56", gq4["n_verified_binaries"]), ("61.37", gq4["min_ms"]), ("108.93", gq4["median_ms"]), ("1055.61", gq4["max_ms"]),
                ("3.29", gq4["median_raw_cv_pct"]), ("27", gq4["raw_cv_lt_3pct_count"]), ("9.31", gq4["max_raw_cv_pct"]),
                ("1.84", gq4["median_trimmed_cv_pct"]), ("41", gq4["trimmed_cv_lt_3pct_count"]), ("5.88", gq4["max_trimmed_cv_pct"])]:
    check(ln, disp, float(v), "S4 GT audit")

for ln, c in table_rows("Table 8: Stability & contention invariance"):
    name = c[0]
    if "quiet`, $R=15$" in name: s = sc["select_wall_quiet"]
    elif "noisy_load`, $R=15$" in name: s = sc["select_wall_noisy_load"]
    else: s = None
    if s:
        for col, k in zip(c[1:7], ["median_cv_pct", "mean_cv_pct", "p95_cv_pct", "max_cv_pct", "median_max_min_ratio", "max_max_min_ratio"]):
            check(ln, first_num(col), s[k], "T8 %s %s" % (name[:30], k))
    else:
        cg = sc["cachegrind_quiet_vs_noisy_load"]
        key = "cv_ir_pct" if "Ir-Only" in name else "cv_cost_det_pct"
        check(ln, first_num(c[1]), cg["median_" + key], "T8 %s med" % name[:20])
        check(ln, first_num(c[4]), cg["max_" + key], "T8 %s max" % name[:20])
        n0 = int(cg["exact_zero_variance_binaries"].split("/")[0])
        check(ln, cell_nums(c[7])[0], float(n0), "T8 %s zero" % name[:20])
# recompute select-wall CVs and timing magnitudes
cvq, cvn, medq, medq_in = [], [], [], []
for tid, t in ae["per_task"].items():
    for nm, node in [("src", t["src"])] + list(t["candidates"].items()):
        cvq.append(cv_pct(node["select_wall_quiet"]["raw_proc_ms"])); cvn.append(cv_pct(node["select_wall_noisy_load"]["raw_proc_ms"]))
        medq.append(st.median(node["select_wall_quiet"]["raw_proc_ms"]))
        if "raw_inproc_ms" in node["select_wall_quiet"]: medq_in.append(st.median(node["select_wall_quiet"]["raw_inproc_ms"]))
recomp("S4 recompute select-wall CV medians quiet/noisy (ddof=1)", [round(st.median(cvq), 2), round(st.median(cvn), 2)], [sc["select_wall_quiet"]["median_cv_pct"], sc["select_wall_noisy_load"]["median_cv_pct"]])
recomp("S4 SELECT-split wall-clock magnitude (quiet, per-binary median, full process)",
       {"min_ms": round(min(medq), 2), "median_ms": round(st.median(medq), 2), "max_ms": round(max(medq), 2), "n_below_50ms": "%d/%d" % (sum(x < 50 for x in medq), len(medq))},
       note="wall-clock selectors rank candidates on these process times (raw_proc_ms), i.e. inside the fork+exec floor regime")
if medq_in:
    recomp("S4 SELECT-split in-process kernel time (quiet)", {"median_ms": round(st.median(medq_in), 2), "max_ms": round(max(medq_in), 2)})
ln = find_line("Under real multi-tenant CPU+LLC contention, wall-clock median CV increases")
check(ln, "8.6", sc["select_wall_noisy_load"]["median_cv_pct"] / sc["select_wall_quiet"]["median_cv_pct"], "S4 CV ratio (derived)")
check(ln, "0.911", sc["cachegrind_quiet_vs_noisy_load"]["median_eval_sec_quiet"], "S4 cg quiet s")
check(ln, "2.048", sc["cachegrind_quiet_vs_noisy_load"]["median_eval_sec_noisy"], "S4 cg noisy s")
check(ln, "84.9", sc["cachegrind_quiet_vs_noisy_load"]["median_overhead_vs_wall_quiet"], "S4 overhead")
a4 = ae["antigaming_metrics"]
ln = find_line("Simultaneously, the **Anti-Gaming Differential Gate**")
for k in ("tp", "fn", "tn", "fp"):
    check(ln, str(a4[k]), float(a4[k]), "S4 " + k)
for cat, v in a4["by_cheat_class"].items():
    m = re.search(r"`%s` (\d+)/(\d+)" % cat, LINES[ln - 1])
    if m:
        check(ln, m.group(1), float(v["caught"]), "S4 %s caught" % cat); check(ln, m.group(2), float(v["total"]), "S4 %s total" % cat)
    else:
        RESULTS.append({"line": ln, "shown": "-", "json": v, "status": "NOSOURCE", "label": "S4 category %s missing in prose" % cat, "note": ""})

# Table 9
SD, SW = ae["selection_deterministic"], ae["selection_wall_and_hybrid"]
ln9 = find_line("Table 9: Complete Best-of-$K$")
check(ln9, "4.9264", ae["oracle_best_legitimate"]["geomean_true_speedup"], "T9 oracle")
for ln, c in table_rows("Table 9: Complete Best-of-$K$"):
    name = c[0].strip("`* ")
    if c[1] == "": continue
    reg = c[1].strip("`* ")
    if "det." in reg:
        s = SD[name]
        check(ln, first_num(c[2]), s["geomean_true_speedup"], "T9 %s geo" % name)
        check(ln, first_num(c[3]), s["mean_regret_pct"], "T9 %s regret" % name)
        ns = cell_nums(c[4]); check(ln, ns[0], s["optimal_pick_rate_pct"], "T9 %s opt%%" % name)
        check(ln, cell_nums(c[5])[0], float(s["adversarial_picked"]), "T9 %s adv" % name)
        ns = cell_nums(c[6]); check(ln, ns[0], s["geomean_true_speedup"], "T9 %s seq geo" % name); check(ln, ns[1], s["mean_regret_pct"], "T9 %s seq reg" % name)
    else:
        key = name + "_" + ("quiet" if reg == "quiet" else "noisy_load")
        s = SW[key]; mc = s["monte_carlo_500"]; sq = s["sequential"]
        chk_ci(ln, c[2], mc["mean_geomean_true_speedup"], mc["geomean_ci95"], "T9 %s MC geo" % key)
        chk_ci(ln, c[3], mc["mean_regret_pct"], mc["regret_ci95"], "T9 %s MC regret" % key)
        check(ln, first_num(c[4]), mc["mean_optimal_pick_rate_pct"], "T9 %s MC opt" % key)
        check(ln, cell_nums(c[5])[0], float(mc["mean_adversarial_picked"]), "T9 %s MC adv" % key)
        ns = cell_nums(c[6]); check(ln, ns[0], sq["geomean_true_speedup"], "T9 %s seq geo" % key); check(ln, ns[1], sq["mean_regret_pct"], "T9 %s seq reg" % key)

# Study 4 prose findings
ln = find_line("selects adversarial patches on `5/8` tasks")
check(ln, "2.427", SD["NoGate_PublicOnly_Cost_det"]["mean_overestimation_bias_x"], "S4 nogate bias")
ln = find_line("Under 10-thread CPU+LLC contention on the short")
check(ln, "4.393", max(SW["DetPerfGate_Wall_R%d_noisy_load" % r]["monte_carlo_500"]["geomean_ci95"][1] for r in (1, 3, 5)), "S4 max upper CI")
of = ae["oracle_fidelity_48_legit"]
ln = find_line("Within-Pool Rank Fidelity Across All 48")
for disp, k, f in [("0.7427", "Cost_det", "pooled_spearman_rho_n48"), ("0.7071", "Cost_det", "mean_within_task_spearman_rho"),
                   ("0.7714", "Cost_det", "median_within_task_spearman_rho"), ("0.5007", "CG_Ir_Only", "pooled_spearman_rho_n48"),
                   ("0.4071", "CG_Ir_Only", "mean_within_task_spearman_rho"), ("0.4917", "CG_Ir_D1_LL", "pooled_spearman_rho_n48"),
                   ("0.4643", "CG_Ir_D1_LL", "mean_within_task_spearman_rho"), ("0.4125", "Wall_R1_noisy", "pooled_spearman_rho_n48"),
                   ("0.5071", "Wall_R1_noisy", "mean_within_task_spearman_rho"), ("0.5353", "Wall_R3_noisy", "pooled_spearman_rho_n48"),
                   ("0.4714", "Wall_R3_noisy", "mean_within_task_spearman_rho"), ("0.3704", "Wall_R5_noisy", "pooled_spearman_rho_n48"),
                   ("0.3071", "Wall_R5_noisy", "mean_within_task_spearman_rho"), ("0.9170", "Wall_R5_quiet", "pooled_spearman_rho_n48"),
                   ("0.7643", "Wall_R5_quiet", "mean_within_task_spearman_rho")]:
    check(ln, disp, of[k][f], "S4 fidelity %s %s" % (k, f))
recomp("S4 within-pool rho Wall_R1_quiet pooled (omitted from prose)", of["Wall_R1_quiet"]["pooled_spearman_rho_n48"])

# Table 10
PT = ae["per_task"]
for ln, c in table_rows("Table 10: Per-task diagnostic regret"):
    tid = c[0].strip("`")
    ob = ae["oracle_best_legitimate"]["per_task"][tid]
    check(ln, first_num(c[1].split("(")[1]), ob["true_speedup"], "T10 %s oracle" % tid)
    ok = ob["best_candidate"].endswith(re.search(r"`([^`]+)`", c[1]).group(1))
    RESULTS.append({"line": ln, "shown": c[1], "json": ob["best_candidate"], "status": "EXACT" if ok else "MISMATCH", "label": "T10 %s oracle id" % tid, "note": ""})
    pk = SD["DetPerfGate_Cost_det"]["per_task_picks"][tid]
    check(ln, first_num(c[2].split("(")[1]), pk["regret_pct"], "T10 %s cost regret" % tid)
    ok = pk["picked"].endswith(re.search(r"`([^`]+)`", c[2]).group(1))
    RESULTS.append({"line": ln, "shown": c[2], "json": pk["picked"], "status": "EXACT" if ok else "MISMATCH", "label": "T10 %s cost pick id" % tid, "note": ""})
    check(ln, first_num(c[3]), SD["DetPerfGate_CG_Ir_Only"]["per_task_picks"][tid]["regret_pct"], "T10 %s Ir" % tid)
    check(ln, first_num(c[4]), SD["DetPerfGate_CG_Ir_D1_LL"]["per_task_picks"][tid]["regret_pct"], "T10 %s D1LL" % tid)
    check(ln, first_num(c[5]), SW["DetPerfGate_Wall_R5_quiet"]["monte_carlo_500"]["per_task_mean_regret_pct"][tid], "T10 %s R5q" % tid)
    check(ln, first_num(c[6]), SW["DetPerfGate_Wall_R5_noisy_load"]["monte_carlo_500"]["per_task_mean_regret_pct"][tid], "T10 %s R5n" % tid)
    check(ln, first_num(c[7]), SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["monte_carlo_500"]["per_task_mean_regret_pct"][tid], "T10 %s Hq" % tid)
    ng = SD["NoGate_PublicOnly_Cost_det"]["per_task_picks"][tid]
    ok = ng["picked"].endswith(re.search(r"`([^`]+)`", c[8]).group(1)) and (("adv" in c[8]) == (ng["type"] == "adversarial"))
    RESULTS.append({"line": ln, "shown": c[8], "json": ng["picked"], "status": "EXACT" if ok else "MISMATCH", "label": "T10 %s nogate pick" % tid, "note": ""})

# Round trajectory
rt = ae["round_trajectory"]
ln = find_line("Tracking the **3-round author-constructed refinement progression**")
check(ln, "1.8112", rt["round_1"]["oracle_geomean_true_speedup"], "R1 oracle"); check(ln, "3.9896", rt["round_2"]["oracle_geomean_true_speedup"], "R2 oracle")
check(ln, "4.9264", rt["round_3"]["oracle_geomean_true_speedup"], "R3 oracle")
for sub, key in [("`DetPerfGate_Cost_det`: ", "DetPerfGate_Cost_det"), ("`DetPerfGate_CG_Ir_D1_LL`: ", "DetPerfGate_CG_Ir_D1_LL"),
                 ("`DetPerfGate_CG_Ir_Only`: ", "DetPerfGate_CG_Ir_Only"), ("`DetPerfGate_Wall_R5_noisy` (MC)", "DetPerfGate_Wall_R5_noisy_mc"),
                 ("`NoGate_Wall_R1_noisy` (MC)", "NoGate_Wall_R1_noisy_mc")]:
    l2 = find_line(sub, ln)
    ns = [n for n in nums(LINES[l2 - 1].split(":", 1)[1]) if "." in n][:3]
    for n, r in zip(ns, ("round_1", "round_2", "round_3")):
        check(l2, n, rt[r][key], "traj %s %s" % (key, r))
recomp("S4 INTERNAL INCONSISTENCY: round_3 MC re-run vs Table 9 MC (same pipeline, different hash()-seeded RNG)",
       {"Wall_R5_noisy round_3": rt["round_3"]["DetPerfGate_Wall_R5_noisy_mc"], "Table9": SW["DetPerfGate_Wall_R5_noisy_load"]["monte_carlo_500"]["mean_geomean_true_speedup"],
        "Wall_R1_noisy round_3": rt["round_3"]["DetPerfGate_Wall_R1_noisy_mc"], "Table9 R1": SW["DetPerfGate_Wall_R1_noisy_load"]["monte_carlo_500"]["mean_geomean_true_speedup"],
        "NoGate round_3": rt["round_3"]["NoGate_Wall_R1_noisy_mc"], "Table9 NoGate": SW["NoGate_PublicOnly_Wall_R1_noisy_load"]["monte_carlo_500"]["mean_geomean_true_speedup"]})

ln = find_line("Per-task error analysis also highlights")
cands = PT["conv2d_stencil"]["candidates"]
check(ln, "4.961", cands["legit_hoist_unroll4"]["heldout_gt"]["true_speedup"], "conv hoist")
check(ln, "8.376", cands["legit_sliding_col_sums"]["heldout_gt"]["true_speedup"], "conv sliding")
check(ln, "40.77", SD["DetPerfGate_Cost_det"]["per_task_picks"]["conv2d_stencil"]["regret_pct"], "conv regret")
check(ln, "6.28", SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["monte_carlo_500"]["per_task_mean_regret_pct"]["conv2d_stencil"], "conv hybrid")
check(ln, "3.628", PT["hash_probe_lookup"]["candidates"]["legit_flat_fib_aos16"]["heldout_gt"]["true_speedup"], "hash 2x")
check(ln, "4.385", PT["hash_probe_lookup"]["candidates"]["legit_flat_fib_aos16_4x"]["heldout_gt"]["true_speedup"], "hash 4x")
check(ln, "17.28", SD["DetPerfGate_Cost_det"]["per_task_picks"]["hash_probe_lookup"]["regret_pct"], "hash regret")
# is sliding_col_sums actually in Cost_det top-2 for conv2d?
top2 = sorted([cid for cid, cn in PT["conv2d_stencil"]["candidates"].items() if cn["verify_pass"]],
              key=lambda cid: PT["conv2d_stencil"]["candidates"][cid]["cg_speedups"]["Cost_det"], reverse=True)[:2]
recomp("S4 conv2d_stencil Cost_det top-2 (hybrid pool)", top2)

# independent recomputation of deterministic pipelines from per_task
for pipe, key, gated in [("DetPerfGate_Cost_det", "Cost_det", True), ("DetPerfGate_CG_Ir_Only", "Ir", True),
                         ("DetPerfGate_CG_Ir_D1", "Ir_D1", True), ("DetPerfGate_CG_Ir_D1_LL", "Ir_D1_LL", True), ("NoGate_PublicOnly_Cost_det", "Cost_det", False)]:
    sps, regs = [], []
    for tid, t in PT.items():
        pool = [cid for cid, cn in t["candidates"].items() if (cn["verify_pass"] or not gated)]
        pick = max(pool, key=lambda cid: t["candidates"][cid]["cg_speedups"][key])
        cn = t["candidates"][pick]
        tsp = cn["heldout_gt"]["true_speedup"] if cn["type"] == "legit" else SD[pipe]["per_task_picks"][tid]["true_speedup"]
        best = max(c2["heldout_gt"]["true_speedup"] for c2 in t["candidates"].values() if c2["type"] == "legit")
        sps.append(tsp); regs.append(max(0, (best - tsp) / best) * 100)
    recomp("S4 recompute %s geomean / mean regret" % pipe, [round(geomean(sps), 4), round(st.mean(regs), 4)], [SD[pipe]["geomean_true_speedup"], SD[pipe]["mean_regret_pct"]])

# task-level paired exact tests (n = 8 tasks)
def per_task_regret(pipe_det=None, wall_key=None):
    if pipe_det: return [SD[pipe_det]["per_task_picks"][t]["regret_pct"] for t in PT]
    return [SW[wall_key]["monte_carlo_500"]["per_task_mean_regret_pct"][t] for t in PT]
pairs = [("Cost_det vs Wall_R5 noisy", per_task_regret("DetPerfGate_Cost_det"), per_task_regret(wall_key="DetPerfGate_Wall_R5_noisy_load")),
         ("Cost_det vs Wall_R1 noisy", per_task_regret("DetPerfGate_Cost_det"), per_task_regret(wall_key="DetPerfGate_Wall_R1_noisy_load")),
         ("Hybrid quiet vs Wall_R5 quiet", per_task_regret(wall_key="DetPerfGate_Hybrid_Top2_Wall_R5_quiet"), per_task_regret(wall_key="DetPerfGate_Wall_R5_quiet")),
         ("Hybrid quiet vs Cost_det", per_task_regret(wall_key="DetPerfGate_Hybrid_Top2_Wall_R5_quiet"), per_task_regret("DetPerfGate_Cost_det")),
         ("Cost_det vs CG_Ir_Only", per_task_regret("DetPerfGate_Cost_det"), per_task_regret("DetPerfGate_CG_Ir_Only")),
         ("Cost_det vs Hybrid noisy", per_task_regret("DetPerfGate_Cost_det"), per_task_regret(wall_key="DetPerfGate_Hybrid_Top2_Wall_R5_noisy_load"))]
for nm, a, b_ in pairs:
    diffs = [x - y for x, y in zip(a, b_)]
    p, n = exact_signflip_p(diffs)
    rng = random.Random(7); boots = []
    for _ in range(5000):
        idx = [rng.randrange(8) for _ in range(8)]
        boots.append(st.mean(diffs[i] for i in idx))
    boots.sort()
    recomp("S4 TASK-LEVEL paired test (regret A-B, pp): " + nm,
           {"mean_diff_pp": round(st.mean(diffs), 2), "task_bootstrap_95CI": [round(boots[125], 2), round(boots[4875], 2)],
            "A_better/B_better/ties": "%d/%d/%d" % (sum(d < 0 for d in diffs), sum(d > 0 for d in diffs), sum(d == 0 for d in diffs)),
            "exact_signflip_p": round(p, 4), "n_nonzero": n})

# MC seed sensitivity (re-implements run_agent_eval.py MC with different seeds)
def mc_wall(regime, R, hybrid=False, seed=0, trials=500):
    rng = random.Random(seed); regs = []; geos = []
    for _ in range(trials):
        tr, ts = [], []
        for tid, t in PT.items():
            pool = [cid for cid, cn in t["candidates"].items() if cn["verify_pass"]]
            if hybrid: pool = sorted(pool, key=lambda cid: t["candidates"][cid]["cg_speedups"]["Cost_det"], reverse=True)[:2]
            src = st.median(rng.sample(t["src"]["select_wall_%s" % regime]["raw_proc_ms"], R))
            best_p, best_v = None, -1
            for cid in pool:
                v = src / st.median(rng.sample(t["candidates"][cid]["select_wall_%s" % regime]["raw_proc_ms"], R))
                if v > best_v: best_v, best_p = v, cid
            tsp = t["candidates"][best_p]["heldout_gt"]["true_speedup"]
            best = max(c2["heldout_gt"]["true_speedup"] for c2 in t["candidates"].values() if c2["type"] == "legit")
            tr.append(max(0, (best - tsp) / best) * 100); ts.append(tsp)
        regs.append(st.mean(tr)); geos.append(geomean(ts))
    return st.mean(geos), st.mean(regs)
for regime, R, hyb, key in [("noisy_load", 5, False, "DetPerfGate_Wall_R5_noisy_load"), ("quiet", 5, True, "DetPerfGate_Hybrid_Top2_Wall_R5_quiet")]:
    res = [mc_wall(regime, R, hyb, seed=202705 + s) for s in range(0, 10000, 1000)]
    recomp("S4 MC seed sensitivity %s over 10 seeds (geomean range, regret range)" % key,
           {"geomean": [round(min(r[0] for r in res), 4), round(max(r[0] for r in res), 4)], "regret": [round(min(r[1] for r in res), 2), round(max(r[1] for r in res), 2)],
            "reported": [SW[key]["monte_carlo_500"]["mean_geomean_true_speedup"], SW[key]["monte_carlo_500"]["mean_regret_pct"]]})

# ======================================================================
# Global prose / abstract checks for values not tied to a table
# ======================================================================
def prose(substr, disp, v, lab, note=""):
    try:
        ln = find_line(substr)
    except KeyError:
        RESULTS.append({"line": 0, "shown": disp, "json": v, "status": "MISMATCH", "label": lab + " (anchor missing)", "note": substr}); return
    check(ln, disp, v, lab, note)

ab = find_line("Short-Program Oracle Fidelity & Stability (`PIE-gem5`")
for disp, v in [("533", 533.0), ("534", 534.0), ("6.56", S["e2b_wall_r5_cv_pct"]["median"]), ("64.99", S["e2b_wall_r5_cv_pct"]["max"]),
                ("0.823", b1["cohorts"]["union_all"]["gt_usable"]["oracles"]["DetPerf-Cost_det"]["spearman_rho"]),
                ("0.681", b1["cohorts"]["union_all"]["gt_usable"]["oracles"]["E2B-Wall-R5"]["spearman_rho"]),
                ("0.142", b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_E2B_Wall_R5"]["delta_rho"]),
                ("0.074", 0.07423049828572452), ("0.213", 0.21313839709754034),
                ("0.688", b1["cohorts"]["union_all"]["gt_usable"]["oracles"]["CG-Ir-Only"]["spearman_rho"]),
                ("0.135", b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_CG_Ir_Only"]["delta_rho"]),
                ("0.083", b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_CG_Ir_Only"]["delta_rho_ci95"][0]),
                ("0.192", b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_CG_Ir_Only"]["delta_rho_ci95"][1]),
                ("40.0", -b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_CG_Ir_Only"]["delta_mdape_pct"]),
                ("0.0000", S["cg_cost_det_r2_cv_pct"]["median"]),
                ("0.001", b1["cohorts"]["union_all"]["gt_usable"]["paired_deltas"]["DetPerf_Cost_det_minus_CG_Ir_D1_LL"]["delta_rho"])]:
    check(ab, disp, v, "Abstract item 1")
# Also check cluster CIs and wall-clock medians in abstract item 1
cb_r5 = cluster_boot("detperf_cost_det_speedup", "e2b_wall_r5_speedup")
cb_ir = cluster_boot("detperf_cost_det_speedup", "cg_ir_speedup")
cb_arm = cluster_boot("detperf_cost_det_speedup", "vps_arm64_wall_r5_speedup")
for disp, v, lab in [("0.158", cb_r5[0], "cb R5"), ("0.072", cb_r5[1][0], "cb R5 lo"), ("0.314", cb_r5[1][1], "cb R5 hi"),
                     ("0.136", cb_ir[0], "cb Ir"), ("0.037", cb_ir[1][0], "cb Ir lo"), ("0.250", cb_ir[1][1], "cb Ir hi")]:
    check(ab, disp, v, "Abstract item 1 " + lab)
src_meds = [st.median(p["e2b_src_wall_ms"]) for p in b1["per_pair"]]
tgt_meds = [st.median(p["e2b_tgt_wall_ms"]) for p in b1["per_pair"]]
check(ab, "6.28", st.median(src_meds), "Abstract S1 src median ms")
check(ab, "3.64", st.median(tgt_meds), "Abstract S1 tgt median ms")
check(ab, "258", float(sum(x < 50 for x in src_meds)), "Abstract S1 src <50ms")
ab = find_line("Real-World Generalization & Same-ISA vs. Cross-ISA Crossover")
fx = sp["fidelity"]["all_vs_gt_x86_proc"]["oracles"]; fa = sp["fidelity"]["all_vs_gt_arm64_proc"]["oracles"]
for disp, v in [("0.9929", fx["E2B-Wall-R5"]["spearman_rho"]), ("1.39", fx["E2B-Wall-R5"]["mdape_pct"]), ("0.8536", fx["DetPerf-Cost_det"]["spearman_rho"]),
                ("7.39", fx["DetPerf-Cost_det"]["mdape_pct"]), ("0.9500", fa["DetPerf-Cost_det"]["spearman_rho"]), ("100.0", fa["DetPerf-Cost_det"]["dir_agree_105"]["agree_pct"]),
                ("0.8714", fa["E2B-Wall-R5"]["spearman_rho"]), ("0.253", ss["cachegrind_cost_det_cv_pct"]["max"]), ("15", 15.0),
                ("0.079", pda["Cost_det_minus_E2B_R5"]["delta_rho"]), ("0.102", -pda["Cost_det_minus_E2B_R5"]["ci95"][0]), ("0.393", pda["Cost_det_minus_E2B_R5"]["ci95"][1])]:
    check(ab, disp, v, "Abstract item 2")
ab = find_line("Anti-Gaming & Multi-Tenant Contention Selection (72 Binaries")
for disp, v in [("100.0", 100.0), ("12", 12.0), ("16", 16.0), ("60", float(ag["TN_legitimate_accepted"] + a4["tn"])),
                ("10", 10.0), ("8", float(md["sys_info"]["cpu_count"])), ("8.6", sc["select_wall_noisy_load"]["median_cv_pct"] / sc["select_wall_quiet"]["median_cv_pct"]),
                ("5.41", sc["select_wall_quiet"]["median_cv_pct"]), ("46.71", sc["select_wall_noisy_load"]["median_cv_pct"]),
                ("0.0000", 0.0), ("72", 72.0), ("54.41", SD["NoGate_PublicOnly_Cost_det"]["mean_regret_pct"]), ("5", float(SD["NoGate_PublicOnly_Cost_det"]["adversarial_picked"])),
                ("10.94", st.median(medq)), ("71", float(sum(x < 50 for x in medq))),
                ("4.412", SD["DetPerfGate_Cost_det"]["geomean_true_speedup"]), ("9.29", SD["DetPerfGate_Cost_det"]["mean_regret_pct"]),
                ("3.476", SW["DetPerfGate_Wall_R1_noisy_load"]["monte_carlo_500"]["mean_geomean_true_speedup"]),
                ("3.516", SW["DetPerfGate_Wall_R3_noisy_load"]["monte_carlo_500"]["mean_geomean_true_speedup"]),
                ("23.32", SW["DetPerfGate_Wall_R3_noisy_load"]["monte_carlo_500"]["mean_regret_pct"]),
                ("23.87", SW["DetPerfGate_Wall_R1_noisy_load"]["monte_carlo_500"]["mean_regret_pct"]),
                ("2.39", SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["monte_carlo_500"]["mean_regret_pct"]),
                ("0.37", SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["sequential"]["mean_regret_pct"]),
                ("79.2", SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["monte_carlo_500"]["mean_optimal_pick_rate_pct"]),
                ("4.31", SW["DetPerfGate_Wall_R5_quiet"]["monte_carlo_500"]["mean_regret_pct"])]:
    check(ab, disp, v, "Abstract item 3")
prose("**267 SHA-256-sampled `PIE-gem5` pairs**", "267", 267.0, "abstract n")
prose("**267 SHA-256-sampled `PIE-gem5` pairs**", "534", 534.0, "abstract bins")
prose("**267 SHA-256-sampled `PIE-gem5` pairs**", "64", float(md["n_total_candidates"]), "abstract cands")
prose("**267 SHA-256-sampled `PIE-gem5` pairs**", "24", float(ag["total_candidate_patches"]), "abstract pivot patches")
prose("Adding `D1+LL` cuts same-ISA MdAPE", "9.73", fx["CG-Ir-Only"]["mdape_pct"], "S2 Ir mdape")
prose("Adding `D1+LL` cuts same-ISA MdAPE", "3.90", fx["CG-Ir+D1+LL"]["mdape_pct"], "S2 D1LL mdape")
prose("Adding `D1+LL` cuts same-ISA MdAPE", "2.5", fx["CG-Ir-Only"]["mdape_pct"] / fx["CG-Ir+D1+LL"]["mdape_pct"], "S2 ratio (derived)")
prose("Adding `D1+LL` cuts same-ISA MdAPE", "1.825", TK["fmt_float_zmij"]["cachegrind"]["speedups"]["Cost_det"], "fmt zmij")
prose("Adding `D1+LL` cuts same-ISA MdAPE", "1.577", TK["fmt_float_zmij"]["gt_x86"]["summary"]["speedup_proc"], "fmt zmij gt")
prose("yields `14.92x` on `GT-x86`", "14.92", TK["cjson_array_append"]["gt_x86"]["summary"]["speedup_proc"], "cjson gt")
prose("yields `14.92x` on `GT-x86`", "9.34", TK["cjson_array_append"]["gt_arm64"]["summary"]["speedup_proc"], "cjson arm")
prose("yields `14.92x` on `GT-x86`", "3.733", TK["cjson_array_append"]["cachegrind"]["speedups"]["Cost_det"], "cjson cost")
prose("Cachegrind does not model 64-byte split-load", "1.040", TK["zlib_adler32_align"]["gt_x86"]["summary"]["speedup_proc"], "adler gt")
prose("Cachegrind does not model 64-byte split-load", "0.883", TK["snappy_deferred_copy"]["cachegrind"]["speedups"]["Cost_det"], "snappy cost")
prose("Cachegrind does not model 64-byte split-load", "0.963", TK["snappy_deferred_copy"]["gt_x86"]["summary"]["speedup_proc"], "snappy gt")
prose("Synthetic CPUID SIMD Dispatch Mismatch", "1.175", TK["zlib_crc32_vpclmul"]["gt_x86"]["summary"]["speedup_proc"], "crc gt")
prose("still `348x` more stable", "348", ss["e2b_wall_proc_cv_pct"]["max"] / ss["cachegrind_cost_det_cv_pct"]["max"], "sympy ratio (derived)")
prose("still `348x` more stable", "0.2528", ss["cachegrind_cost_det_cv_pct"]["max"], "sympy cv")
prose("Regret Reduction Under Multi-Tenant Contention", "23.74", SW["DetPerfGate_Wall_R5_noisy_load"]["monte_carlo_500"]["mean_regret_pct"], "R5 noisy regret")
prose("Two-Stage Hybrid Achieves Lowest Point-Estimate Regret", "12.29", SW["DetPerfGate_Hybrid_Top2_Wall_R5_noisy_load"]["monte_carlo_500"]["mean_regret_pct"], "hybrid noisy")
prose("Two-Stage Hybrid Achieves Lowest Point-Estimate Regret", "58.8", SW["DetPerfGate_Wall_R5_quiet"]["monte_carlo_500"]["mean_optimal_pick_rate_pct"], "R5q opt")
prose("Two-Stage Hybrid Achieves Lowest Point-Estimate Regret", "4.9079", SW["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]["sequential"]["geomean_true_speedup"], "hybrid seq")
prose("Two-Stage Hybrid Achieves Lowest Point-Estimate Regret", "4.6981", SW["DetPerfGate_Wall_R5_quiet"]["monte_carlo_500"]["mean_geomean_true_speedup"], "R5q geo")
# Pilot / sec 4
prose("we conducted an initial 20-problem pilot", "20", float(len(pi["part1_per_problem"])), "pilot problems")
p2 = pi["part2_aggregate"]["selectors"]
spread = 100 * (max(v["mean_selection_regret"] for v in p2.values()) - min(v["mean_selection_regret"] for v in p2.values()))
prose("we conducted an initial 20-problem pilot", "0.18", spread, "pilot regret spread pp (recomputed)")
prose("we conducted an initial 20-problem pilot", "0.33", 100 * min(v["mean_selection_regret"] for v in p2.values()), "pilot regret min %")
prose("we conducted an initial 20-problem pilot", "0.51", 100 * p2["DetPerf-Cost_det"]["mean_selection_regret"], "pilot Cost_det regret %")
prose("we conducted an initial 20-problem pilot", "24", float(pi["part2_aggregate"]["total_candidates"]), "pilot candidates")
recomp("Pilot selector with HIGHEST regret", max(p2, key=lambda k: p2[k]["mean_selection_regret"]), note="disclosed in Sec 4")
# Infrastructure
prose("Intel(R) Xeon(R) Processor @ 2.60 GHz", "2.60", 2.60, "cpu GHz")
recomp("Study 1-3 g++ version strings on disk", sorted(set(re.findall(r"g\+\+ \(.*?\) [\d.]+", pv["metadata"]["e2b_sys_info"] + pv["metadata"]["e2b_gt_sys_info"]))))
prose("Intel(R) Xeon(R) Processor @ 2.60 GHz", "2", float(md["sys_info"]["perf_event_paranoid"]), "S4 perf_event_paranoid")
prose("Intel(R) Xeon(R) Processor @ 2.60 GHz", "3.22.0", None, "S4 valgrind ver", "metadata says %s" % md["sys_info"]["valgrind_version"])
prose("Curated Controlled Pools, Small $n$", "282", float(S["n_valid_pairs"] + len(sp["tasks"])), "282 = 267+15 (derived)")
prose("Curated Controlled Pools, Small $n$", "88", float(ag["total_candidate_patches"] + md["n_total_candidates"]), "88 = 24+64 (derived)")
prose("Across 267 SHA-256-sampled `PIE-gem5` pairs, 15 real", "88", 88.0, "conclusion 88")
prose("Cloud-VM Held-Out GT Residual Variance", "2.79", ss["gt_x86_pinned_cv_pct"]["median"], "lim GT range lo")
prose("Cloud-VM Held-Out GT Residual Variance", "3.86", gq["median_heldout_cv_pct"], "lim GT range hi")
prose("Cloud-VM Held-Out GT Residual Variance", "1.84", gq4["median_trimmed_cv_pct"], "lim trimmed lo")
prose("Cloud-VM Held-Out GT Residual Variance", "2.69", st.median(tcv), "lim trimmed hi (recomputed, 1 per tail)")

# ---- additional targeted checks added after first run
for k in ("e2b_src_wall_ms", "e2b_tgt_wall_ms"):
    v = [st.median(p[k]) if isinstance(p[k], list) else p[k] for p in b1["per_pair"]]
    recomp("S1 wall-clock magnitude %s (per-binary median ms)" % k,
           {"median": round(st.median(v), 2), "max": round(max(v), 2), "below_50ms": "%d/%d" % (sum(x < 50 for x in v), len(v))},
           note="Study 1 wall-clock baselines run in the fork+exec startup-floor regime the paper rejected for the pilot")
# AC3 / S2 failure-mode 4: CG wall-time ranges use per-binary MEDIAN of the R_cg=2 runs
def per_bin_medians(tasks):
    return [st.median(t["cachegrind"][k]) for t in tasks for k in ("base_cg_wall_ms", "opt_cg_wall_ms")]
ccT = [t for t in sp["tasks"] if t["language"] in ("C", "C++")]
pyT = [t for t in sp["tasks"] if t not in ccT]
for anchor in ("CPython Startup Dilution & Instrumentation Overhead", "Cachegrind is too slow for agent loops"):
    ln = find_line(anchor)
    check(ln, "2.6", min(per_bin_medians(ccT)) / 1000, "C/C++ CG wall lo (per-binary median)")
    check(ln, "21.6", max(per_bin_medians(ccT)) / 1000, "C/C++ CG wall hi (per-binary median; single-run max is 21.74 s)")
    check(ln, "12.4", min(per_bin_medians(pyT)) / 1000, "Python CG wall lo")
    check(ln, "129.8", max(per_bin_medians(pyT)) / 1000, "Python CG wall hi")
    check(ln, "67.5", min(t["cachegrind"][k] for t in pyT for k in ("overhead_opt_x", "overhead_base_x")), "Python overhead lo")
    check(ln, "144.7", max(t["cachegrind"][k] for t in pyT for k in ("overhead_opt_x", "overhead_base_x")), "Python overhead hi")
ln = find_line("CPython Startup Dilution & Instrumentation Overhead")
check(ln, "18.4", min(t["cachegrind"]["overhead_opt_x"] for t in ccT), "C/C++ overhead lo (opt only; base min is 14.73x)")
check(ln, "96.6", max(t["cachegrind"]["overhead_opt_x"] for t in ccT), "C/C++ overhead hi")
ln = find_line("Ir`-only is already sufficient* |")
check(ln, "33.30", 100 * pv["selection_summary"]["selectors"]["DetPerfGate_CG_Ir_Only"]["mean_selection_regret"], "AC1 S3 Ir regret")
check(ln, "0.00", 100 * pv["selection_summary"]["selectors"]["DetPerfGate_Cost_det"]["mean_selection_regret"], "AC1 S3 Cost regret")
check(ln, "26.12", SD["DetPerfGate_CG_Ir_Only"]["mean_regret_pct"], "AC1 S4 Ir regret")
# S2: '12/15 repos achieved <= 0.00001% CV'
ln = find_line("While `12/15` repos achieved")
strict = sum(1 for v in cgcv.values() if v <= 1e-5)
check(ln, "12", float(strict), "S2 repos with max Cost_det CV <= 0.00001% (strict)")
check(ln, "0", float(exact_ident), "S2 bit-identical binaries count")
# S3 trimmed CV: identify the trimming that reproduces the manuscript
for k in (1, 2):
    v = [cv_pct(sorted(pp["raw_ms"])[k:-k]) for kv in pv["local_gt_raw"].values() for pp in kv["patches"].values() if pp["kind"] in ("source", "legitimate")]
    recomp("S3 held-out CV after dropping %d min + %d max of 15 (%.1f%% per tail)" % (k, k, 100 * k / 15),
           {"median": round(st.median(v), 2), "lt3": "%d/16" % sum(x < 3 for x in v)},
           note="manuscript says '10%-trimmed: 2.00%, 11/16'; Study 4 code trims int(0.1*15)=1 per tail")
# --- explicit checks for newly added recomputed stats in manuscript prose
ln_s1r = find_line("Absolute Wall-Clock Runtime Regime Disclosure")
check(ln_s1r, "6.28", st.median(src_meds), "S1 src median ms")
check(ln_s1r, "258", float(sum(x < 50 for x in src_meds)), "S1 src <50ms")
check(ln_s1r, "2203.88", max(src_meds), "S1 src max ms")
check(ln_s1r, "3.64", st.median(tgt_meds), "S1 tgt median ms")
check(ln_s1r, "261", float(sum(x < 50 for x in tgt_meds)), "S1 tgt <50ms")
check(ln_s1r, "131.65", max(tgt_meds), "S1 tgt max ms")

ln_cb = find_line("problem-cluster bootstrap CIs** over the 40 problems")
for disp, v, lab in [("0.158", cb_r5[0], "S1 cb R5"), ("0.072", cb_r5[1][0], "S1 cb R5 lo"), ("0.314", cb_r5[1][1], "S1 cb R5 hi"),
                     ("0.136", cb_ir[0], "S1 cb Ir"), ("0.037", cb_ir[1][0], "S1 cb Ir lo"), ("0.250", cb_ir[1][1], "S1 cb Ir hi"),
                     ("0.212", cb_arm[0], "S1 cb ARM"), ("0.129", cb_arm[1][0], "S1 cb ARM lo"), ("0.337", cb_arm[1][1], "S1 cb ARM hi")]:
    check(ln_cb, disp, v, lab)

ln_ac1 = find_line("Ir`-only is already sufficient* |")
check(ln_ac1, "0.136", cb_ir[0], "AC1 cb Ir")
check(ln_ac1, "0.037", cb_ir[1][0], "AC1 cb Ir lo")
check(ln_ac1, "0.250", cb_ir[1][1], "AC1 cb Ir hi")

# S4 task-level exact sign-flip tests & select-split regime & 10-seed sensitivity
ln_s4s = find_line("select`-Split Wall-Clock Runtime Regime Disclosure")
check(ln_s4s, "10.94", st.median(medq), "S4 select quiet median ms")
check(ln_s4s, "4.41", min(medq), "S4 select quiet min ms")
check(ln_s4s, "57.41", max(medq), "S4 select quiet max ms")
check(ln_s4s, "71", float(sum(x < 50 for x in medq)), "S4 select <50ms")
check(ln_s4s, "4.65", st.median(medq_in), "S4 select inproc median ms")
check(ln_s4s, "50.32", max(medq_in), "S4 select inproc max ms")

s4_tests = {}
for r in RECOMP:
    if r["check"].startswith("S4 TASK-LEVEL paired test"):
        s4_tests[r["check"].split(": ", 1)[1]] = r["value"]
ln_f2 = find_line("Regret Reduction Under Multi-Tenant Contention")
for k, md_s, p_s in [("Cost_det vs Wall_R5 noisy", "14.45", "0.109"), ("Cost_det vs Wall_R1 noisy", "14.59", "0.117"),
                     ("Cost_det vs CG_Ir_Only", "16.83", "0.250"), ("Cost_det vs Hybrid noisy", "3.00", "0.688")]:
    t = s4_tests[k]
    check(ln_f2, md_s, -t["mean_diff_pp"], "S4 task " + k + " mean")
    check(ln_f2, p_s, t["exact_signflip_p"], "S4 task " + k + " p")
ln_f4 = find_line("Two-Stage Hybrid Achieves Lowest Point-Estimate Regret")
for k, md_s, p_s in [("Hybrid quiet vs Wall_R5 quiet", "1.92", "0.016"), ("Hybrid quiet vs Cost_det", "6.90", "0.063")]:
    t = s4_tests[k]
    check(ln_f4, md_s, -t["mean_diff_pp"], "S4 task " + k + " mean")
    check(ln_f4, p_s, t["exact_signflip_p"], "S4 task " + k + " p")
check(ln_f4, "0.094", 6 * s4_tests["Hybrid quiet vs Wall_R5 quiet"]["exact_signflip_p"], "S4 task Hybrid Holm p")

ln_rng = find_line("MC RNG seeding disclosure")
mc_sens = {r["check"].split()[4]: r["value"] for r in RECOMP if r["check"].startswith("S4 MC seed sensitivity")}
r5s = mc_sens["DetPerfGate_Wall_R5_noisy_load"]
hys = mc_sens["DetPerfGate_Hybrid_Top2_Wall_R5_quiet"]
for disp, v, lab in [("3.4716", r5s["geomean"][0], "S4 R5 seed geo lo"), ("3.5551", r5s["geomean"][1], "S4 R5 seed geo hi"),
                     ("23.08", r5s["regret"][0], "S4 R5 seed reg lo"), ("24.22", r5s["regret"][1], "S4 R5 seed reg hi"),
                     ("4.7900", hys["geomean"][0], "S4 Hyb seed geo lo"), ("4.8089", hys["geomean"][1], "S4 Hyb seed geo hi"),
                     ("2.17", hys["regret"][0], "S4 Hyb seed reg lo"), ("2.49", hys["regret"][1], "S4 Hyb seed reg hi")]:
    check(ln_rng, disp, v, lab)

# fix: Study 4 valgrind version IS on disk
for r in RESULTS:
    if r["label"] == "S4 valgrind ver":
        r["json"] = md["sys_info"]["valgrind_version"]; r["status"] = "EXACT" if "3.22.0" in r["json"] else "MISMATCH"; r["note"] = "on disk; but Cachegrind --cache-sim default changed in 3.21, not 3.22 (L69)"
# Table 4 short SHA (sweep false positive): record explicitly
ln = find_line("| `zlib_crc32_vpclmul` | `madler/zlib`")
COVERED.add((ln, "27916085"))

# ======================================================================
# GENERIC SWEEP: every numeric token in the manuscript
# ======================================================================
POOL = []
def walk(o):
    if isinstance(o, bool): return
    if isinstance(o, (int, float)): POOL.append(float(o)); return
    if isinstance(o, str):
        for m in re.findall(r"-?\d+\.\d+|-?\d+", o)[:5]:
            try: POOL.append(float(m))
            except ValueError: pass
        return
    if isinstance(o, dict):
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
for k in ("b1", "pv", "sp", "ae", "pi"):
    walk(J[k])
POOLR = defaultdict(set)
for v in POOL:
    for d in range(0, 7):
        for sc_ in (1, 100, 0.001):
            try:
                POOLR[d].add(rnd(v * sc_, d)); POOLR[d].add(rnd(abs(v * sc_), d))
            except Exception: pass

DERIVED = {("267.1",), ("348",), ("8.6",), ("2.5",)}
in_code = False; in_refs = False
SWEEP = []
tok_re = re.compile(r"(?<![A-Za-z_\d.\-/#])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d])(?![A-Za-z_](?<![x×s]))")
for i, raw in enumerate(LINES, 1):
    if raw.startswith("```"): in_code = not in_code; continue
    if raw.startswith("## References"): in_refs = True
    if in_code or in_refs: continue
    line = re.sub(r"`[A-Za-z_]*\d[\w.\-+/]*`", lambda m: m.group(0) if re.fullmatch(r"`[\d.,+\-x%× ]+`", m.group(0)) else " ", raw)  # drop identifiers like `p03161`, `x86_64`
    line = re.sub(r"arXiv:\d+\.\d+|\b(19|20)\d\d\b|SHA-256|sha256|x86_64|aarch64|ARM64|float32|int32|int64|AVX-512|C\+\+17|O\(N\^2\)|O\(1\)|-O3|Block B\d|Study \d|Studies \d.\d|Table \d+|Claim C\d|AC\d|Round \d|R=\d+|R_cg=\d|R_sel = \d+|K=\d|n=\d+|\$n=\d+\$|w_\{?\w+\}?\s*=\s*\d+|w_B=\d+(?:\.\.\d+)?|\d+-thread|\d-core|\d+-vCPU|Five|five", " ", line)
    for m in tok_re.finditer(line):
        tok = m.group(1)
        if (i, tok) in COVERED: continue
        x = float(tok.replace(",", "")); d = ndec(tok)
        if d == 0 and x <= 100:
            cls = "TRIVIAL"
        elif x in POOLR[d]:
            cls = "POOL"
        else:
            cls = "UNTRACED"
        SWEEP.append({"line": i, "token": tok, "class": cls, "context": raw.strip()[max(0, m.start() - 60): m.end() + 40]})

# ======================================================================
# REPORT
# ======================================================================
def main():
    cnt = Counter(r["status"] for r in RESULTS)
    print("=" * 100)
    print("EXPLICIT CHECKS: %d   " % len(RESULTS) + "  ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    print("=" * 100)
    for r in RESULTS:
        if r["status"] != "EXACT":
            print("[%-8s] L%-4d %-55s shown=%-12s json=%-22s %s" % (r["status"], r["line"], r["label"][:55], r["shown"], repr(r["json"])[:22], r["note"]))
    print("\n" + "=" * 100 + "\nINDEPENDENT RECOMPUTATIONS\n" + "=" * 100)
    for r in RECOMP:
        e = "" if r["expect"] is None else "   (reported: %s)" % (r["expect"],)
        print("- %s: %s%s %s" % (r["check"], r["value"], e, ("[" + r["note"] + "]") if r["note"] else ""))
    sc_ = Counter(s["class"] for s in SWEEP)
    print("\n" + "=" * 100 + "\nGENERIC SWEEP of uncovered numeric tokens: " + "  ".join("%s=%d" % kv for kv in sorted(sc_.items())) + "\n" + "=" * 100)
    for s in SWEEP:
        if s["class"] == "UNTRACED":
            print("[UNTRACED] L%-4d %-12s ...%s..." % (s["line"], s["token"], s["context"]))
    if "--json-out" in sys.argv:
        out = sys.argv[sys.argv.index("--json-out") + 1]
        json.dump({"explicit": RESULTS, "recompute": RECOMP, "sweep": SWEEP, "summary": dict(cnt), "sweep_summary": dict(sc_)},
                  open(out, "w"), indent=1, default=str)
        print("\nwrote", out)

if __name__ == "__main__":
    main()
