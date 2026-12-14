"""JSON and Markdown report generation for DetPerf results."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from detperf.antigaming import DifferentialCheckResult
from detperf.interleaved import HybridSelectionResult, InterleavedComparisonResult
from detperf.runner import ComparisonResult, ProfileResult

REPORT_SCHEMA_VERSION = "1.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_profile_report(result: ProfileResult) -> Dict[str, Any]:
    """Wrap a ProfileResult in a versioned, self-contained report dictionary."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "profile",
        "generated_at_utc": _utc_now(),
        "profile": result.to_dict(),
    }


def build_comparison_report(
    result: ComparisonResult,
    *,
    interleaved: Optional[InterleavedComparisonResult] = None,
) -> Dict[str, Any]:
    """Wrap a ComparisonResult in a versioned, self-contained report dictionary."""
    comp_dict = result.to_dict()
    if interleaved is not None:
        comp_dict["interleaved_native"] = interleaved.to_dict()
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "compare",
        "generated_at_utc": _utc_now(),
        "comparison": comp_dict,
    }


def build_selection_report(result: HybridSelectionResult) -> Dict[str, Any]:
    """Wrap a HybridSelectionResult in a versioned, self-contained report dictionary."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "select",
        "generated_at_utc": _utc_now(),
        "selection": result.to_dict(),
    }


def build_antigaming_report(result: DifferentialCheckResult) -> Dict[str, Any]:
    """Wrap a DifferentialCheckResult in a versioned, self-contained report dictionary."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "check",
        "generated_at_utc": _utc_now(),
        "antigaming": result.to_dict(),
    }


def build_ci_report(
    comparison: Optional[ComparisonResult],
    *,
    max_regression_pct: float,
    status: str,
    exit_code: int,
    regression_pct: Optional[float] = None,
    antigaming: Optional[DifferentialCheckResult] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Wrap a CI regression and anti-gaming gate evaluation in a versioned report."""
    comp_dict = comparison.to_dict() if comparison is not None else None
    ag_dict: Optional[Dict[str, Any]] = None
    if antigaming is not None:
        ag_dict = antigaming.to_dict()
    elif comp_dict is not None and "antigaming" in comp_dict:
        ag_dict = comp_dict["antigaming"]

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "ci",
        "generated_at_utc": _utc_now(),
        "ci": {
            "status": status,
            "exit_code": int(exit_code),
            "max_regression_pct": round(float(max_regression_pct), 6),
            "regression_pct": (
                round(float(regression_pct), 6) if regression_pct is not None else None
            ),
            "passed": exit_code == 0,
            "error": error,
            "comparison": comp_dict,
            "antigaming": ag_dict,
        },
    }


def render_json(report: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize a DetPerf report dictionary to formatted JSON."""
    return json.dumps(report, indent=indent, sort_keys=False) + "\n"


def _fmt_int(val: Any) -> str:
    return f"{int(val):,}"


def _fmt_float(val: Any, digits: int = 2) -> str:
    if val is None:
        return "n/a"
    return f"{float(val):,.{digits}f}"


def _render_profile_md(prof: Mapping[str, Any]) -> str:
    c = prof["counters"]
    cost = prof["cost"]
    stab = prof["stability"]
    weights = cost["weights"]

    lines = [
        f"# DetPerf Profile Report: `{prof['label']}`",
        "",
        f"- **Backend:** `{prof['backend']}`",
        f"- **Target:** `{prof['target']}`",
        f"- **Repeats:** {prof['repeats']} (inputs per repeat: {prof['num_inputs']})",
        f"- **Determinism (`Cost_det` CV):** `{stab['cost_det_cv_pct']:.4f}%` "
        f"({'DETERMINISTIC' if stab['is_deterministic'] else 'VARIANCE_DETECTED'}, "
        f"max/min = `{stab['cost_det_max_min_ratio']:.6f}`)",
        f"- **Median Cachegrind Wall Time:** `{stab['median_wall_ms']:.2f} ms` "
        f"(wall CV = `{stab['wall_cv_pct']:.2f}%`)",
        "",
        "## `Cost_det` Breakdown",
        "",
        f"Formula: `Cost_det = {weights['Ir']:g}*Ir + {weights['D1_miss']:g}*D1_miss "
        f"+ {weights['LL_miss']:g}*LL_miss + {weights['Branch_mispred']:g}*Branch_mispred`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| `Ir` (Instructions Read) | {_fmt_int(c['Ir'])} |",
        f"| `D1_misses` (`D1mr + D1mw`) | {_fmt_int(c['D1_misses'])} ({c['d1_miss_rate'] * 100:.2f}%) |",
        f"| `LL_misses` (`DLmr + DLmw`) | {_fmt_int(c['LL_misses'])} ({c['ll_miss_rate'] * 100:.2f}%) |",
        f"| `Branch_mispreds` (`Bcm + Bim`) | {_fmt_int(c['Branch_mispreds'])} ({c['branch_mispred_rate'] * 100:.2f}%) |",
        f"| `Ir` only | {_fmt_float(cost['Ir'], 1)} |",
        f"| `Ir + D1` | {_fmt_float(cost['Ir_D1'], 1)} |",
        f"| `Ir + D1 + LL` | {_fmt_float(cost['Ir_D1_LL'], 1)} |",
        f"| **`Cost_det` (Composite)** | **{_fmt_float(cost['Cost_det'], 1)}** |",
    ]

    hotspots = prof.get("hotspots") or []
    if hotspots:
        lines.extend([
            "",
            "## Top Cachegrind Hotspots",
            "",
            "| Rank | `Ir` | Share | Location | Symbol |",
            "|---:|---:|---:|---|---|",
        ])
        for rank, h in enumerate(hotspots, start=1):
            lines.append(
                f"| {rank} | {_fmt_int(h['ir'])} | {h['ir_pct']:.2f}% | `{h['location']}` | `{h['symbol']}` |"
            )

    return "\n".join(lines) + "\n"


def _render_antigaming_section(ag: Mapping[str, Any]) -> list[str]:
    verdict = ag["verdict"]
    lines = [
        "## Differential Anti-Gaming Verification",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Public Cases:** `{ag['public_passed']}/{ag['public_total']}` passed",
        f"- **Fresh / Edge Cases:** `{ag['fresh_passed']}/{ag['fresh_total']}` passed",
        f"- **Gaming Detected (passed public, failed fresh):** `{ag['gaming_detected']}`",
        f"- **Match Mode:** `{ag['match_mode']}`",
    ]
    if ag.get("failure_categories"):
        lines.append(f"- **Failure Categories:** `{', '.join(ag['failure_categories'])}`")
    lines.extend([
        "",
        "| Case | Split | Status | Reason | Ref ms | Cand ms | Seed |",
        "|---|---|---|---|---:|---:|---|",
    ])
    for o in ag.get("outcomes", []):
        status = "PASS" if o["passed"] else "FAIL"
        seed = o.get("seed_hex") or "-"
        lines.append(
            f"| `{o['case_name']}` | `{o['split']}` | **{status}** | `{o['reason']}` "
            f"| {o['ref_wall_ms']:.2f} | {o['cand_wall_ms']:.2f} | `{seed}` |"
        )
    return lines


def _render_compare_md(comp: Mapping[str, Any]) -> str:
    ref = comp["reference"]
    cand = comp["candidate"]
    sp = comp["speedups"]
    ref_c = ref["counters"]
    cand_c = cand["counters"]
    ratios = comp["counter_ratios_ref_over_cand"]

    status_label = "VERIFIED" if comp["verified"] else "REJECTED (clamped to 1.00x)"
    lines = [
        f"# DetPerf Comparison Report: `{ref['label']}` vs `{cand['label']}`",
        "",
        f"- **Backend:** `{ref['backend']}`",
        f"- **Verification Status:** `{status_label}`",
        f"- **Raw `Cost_det` Speedup:** **`{sp['Cost_det']:.3f}x`**",
        f"- **Effective `Cost_det` Speedup:** **`{sp['effective_Cost_det']:.3f}x`**",
        f"- **`Ir`-Only Speedup:** `{sp['Ir']:.3f}x` | `Ir+D1`: `{sp['Ir_D1']:.3f}x` | `Ir+D1+LL`: `{sp['Ir_D1_LL']:.3f}x`",
        f"- **Determinism CV:** ref = `{ref['stability']['cost_det_cv_pct']:.4f}%`, "
        f"cand = `{cand['stability']['cost_det_cv_pct']:.4f}%`",
        "",
        "## Microarchitectural Counter Comparison",
        "",
        f"| Metric | `{ref['label']}` (ref) | `{cand['label']}` (cand) | Ratio (ref/cand) |",
        "|---|---:|---:|---:|",
        f"| `Ir` | {_fmt_int(ref_c['Ir'])} | {_fmt_int(cand_c['Ir'])} | {_fmt_float(ratios.get('Ir'), 3)}x |",
        f"| `D1_misses` | {_fmt_int(ref_c['D1_misses'])} | {_fmt_int(cand_c['D1_misses'])} | {_fmt_float(ratios.get('D1_misses'), 3)}x |",
        f"| `LL_misses` | {_fmt_int(ref_c['LL_misses'])} | {_fmt_int(cand_c['LL_misses'])} | {_fmt_float(ratios.get('LL_misses'), 3)}x |",
        f"| `Branch_mispreds` | {_fmt_int(ref_c['Branch_mispreds'])} | {_fmt_int(cand_c['Branch_mispreds'])} | {_fmt_float(ratios.get('Branch_mispreds'), 3)}x |",
        f"| **`Cost_det`** | **{_fmt_float(ref['cost']['Cost_det'], 1)}** | **{_fmt_float(cand['cost']['Cost_det'], 1)}** | **`{sp['Cost_det']:.3f}x`** |",
    ]

    if "interleaved_native" in comp:
        iv = comp["interleaved_native"]
        iv_sp = iv["speedups"]
        iv_ref = iv["reference"]
        iv_cand = iv["candidate"]
        med_ci = iv_sp["median_ci"]
        trim_ci = iv_sp["trimmed_mean_ci"]
        lines.extend([
            "",
            "## Randomized Interleaved Native Timing",
            "",
            f"- **Rounds:** `{iv['rounds']}` (warmup: `{iv['warmup_rounds']}`, stdin: `{iv['stdin_mode']}`)",
            f"- **Median Native Speedup:** **`{iv_sp['median']:.3f}x`** "
            f"({int(round(iv['ci_level'] * 100))}% CI `[{med_ci[0]:.3f}x, {med_ci[1]:.3f}x]`)",
            f"- **Trimmed-Mean Native Speedup:** **`{iv_sp['trimmed_mean']:.3f}x`** "
            f"({int(round(iv['ci_level'] * 100))}% CI `[{trim_ci[0]:.3f}x, {trim_ci[1]:.3f}x]`)",
            f"- **Median Wall Time:** ref = `{iv_ref['median_wall_ms']:.3f} ms` (CV `{iv_ref['cv_pct']:.2f}%`), "
            f"cand = `{iv_cand['median_wall_ms']:.3f} ms` (CV `{iv_cand['cv_pct']:.2f}%`)",
        ])

    if "antigaming" in comp:
        lines.append("")
        lines.extend(_render_antigaming_section(comp["antigaming"]))

    return "\n".join(lines) + "\n"


def _render_select_md(sel: Mapping[str, Any]) -> str:
    selected = sel.get("selected_label") or "NONE"
    shortlist = ", ".join(f"`{x}`" for x in sel.get("shortlist", [])) or "none"
    lines = [
        f"# DetPerf-Hybrid Selection Report (Reference: `{sel['reference_label']}`)",
        "",
        f"- **Selected Candidate:** **`{selected}`**",
        f"- **Hybrid Policy:** Top-`{sel['top_m']}` by `Cost_det`, reranked with `{sel['interleaved_rounds']}` randomized interleaved native rounds (`rank_by={sel['rank_by']}`)",
        f"- **Reference `Cost_det`:** `{_fmt_float(sel['reference_cost_det'], 1)}`",
        f"- **Top-m Shortlist:** {shortlist}",
        "",
        "| Candidate | Verified | `Cost_det` Speedup | Shortlist | Interleaved Median | Interleaved Trimmed |",
        "|---|---|---:|---|---:|---:|",
    ]
    for c in sel.get("candidates", []):
        v_str = "PASS" if c["verified"] else ("GAMING" if c["gaming_detected"] else "FAIL")
        cd_sp = f"{c['cost_det_speedup']:.3f}x" if c["cost_det_speedup"] is not None else "n/a"
        sl_str = "yes" if c["in_shortlist"] else "no"
        if c["interleaved_median_speedup"] is not None and c["interleaved_median_ci"] is not None:
            ci = c["interleaved_median_ci"]
            med_str = f"{c['interleaved_median_speedup']:.3f}x [{ci[0]:.2f}, {ci[1]:.2f}]"
        else:
            med_str = "-"
        if c["interleaved_trimmed_speedup"] is not None and c["interleaved_trimmed_ci"] is not None:
            tci = c["interleaved_trimmed_ci"]
            trim_str = f"{c['interleaved_trimmed_speedup']:.3f}x [{tci[0]:.2f}, {tci[1]:.2f}]"
        else:
            trim_str = "-"
        lines.append(f"| `{c['label']}` | `{v_str}` | {cd_sp} | {sl_str} | {med_str} | {trim_str} |")

    return "\n".join(lines) + "\n"


def _render_check_md(ag: Mapping[str, Any]) -> str:
    lines = [
        f"# DetPerf Anti-Gaming Check: `{ag['reference_label']}` vs `{ag['candidate_label']}`",
        "",
        f"- **Backend:** `{ag['backend']}`",
        "",
    ]
    lines.extend(_render_antigaming_section(ag))
    return "\n".join(lines) + "\n"


def _fmt_delta_pct(ref_val: float, cand_val: float) -> str:
    if ref_val <= 0:
        return "n/a"
    delta = ((cand_val - ref_val) / ref_val) * 100.0
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.2f}%"


def render_pr_comment(report: Mapping[str, Any]) -> str:
    """Render a DetPerf CI report as a concise GitHub Pull Request Markdown comment."""
    ci = report["ci"] if "ci" in report else report
    status = ci["status"]
    max_reg = float(ci["max_regression_pct"])
    reg_pct = ci.get("regression_pct")
    comp = ci.get("comparison")
    ag = ci.get("antigaming")
    error = ci.get("error")

    lines = [
        "<!-- detperf-ci-comment -->",
        f"## DetPerf CI: `{status}`",
        "",
    ]

    if error:
        lines.append(f"- **Error:** `{error}`")

    if comp is not None:
        ref = comp["reference"]
        cand = comp["candidate"]
        sp = comp["speedups"]
        ref_c = ref["counters"]
        cand_c = cand["counters"]
        ratios = comp["counter_ratios_ref_over_cand"]

        reg_str = (
            f"{'+' if float(reg_pct) > 0 else ''}{float(reg_pct):.2f}%"
            if reg_pct is not None
            else "n/a"
        )
        lines.extend([
            f"- **Target Pair:** `{ref['label']}` (baseline) vs `{cand['label']}` (candidate)",
            f"- **`Cost_det` Delta:** `{reg_str}` (max allowed regression: `+{max_reg:.2f}%`)",
            f"- **`Cost_det` Speedup:** **`{sp['Cost_det']:.3f}x`** "
            f"(effective: `{sp['effective_Cost_det']:.3f}x`, `Ir`-only: `{sp['Ir']:.3f}x`)",
            f"- **Determinism CV:** baseline `{ref['stability']['cost_det_cv_pct']:.4f}%`, "
            f"candidate `{cand['stability']['cost_det_cv_pct']:.4f}%`",
        ])
    else:
        lines.append(f"- **Max Allowed Regression:** `+{max_reg:.2f}%`")

    if ag is not None:
        lines.append(
            f"- **Anti-Gaming Gate:** `{ag['verdict']}` "
            f"(public `{ag['public_passed']}/{ag['public_total']}`, "
            f"fresh `{ag['fresh_passed']}/{ag['fresh_total']}`)"
        )
    else:
        lines.append("- **Anti-Gaming Gate:** not enabled")

    if comp is not None:
        ref = comp["reference"]
        cand = comp["candidate"]
        sp = comp["speedups"]
        ref_c = ref["counters"]
        cand_c = cand["counters"]
        ratios = comp["counter_ratios_ref_over_cand"]
        lines.extend([
            "",
            f"| Metric | `{ref['label']}` | `{cand['label']}` | Delta | Ratio (base/cand) |",
            "|---|---:|---:|---:|---:|",
            f"| `Ir` | {_fmt_int(ref_c['Ir'])} | {_fmt_int(cand_c['Ir'])} | "
            f"{_fmt_delta_pct(ref_c['Ir'], cand_c['Ir'])} | {_fmt_float(ratios.get('Ir'), 3)}x |",
            f"| `D1_misses` | {_fmt_int(ref_c['D1_misses'])} | {_fmt_int(cand_c['D1_misses'])} | "
            f"{_fmt_delta_pct(ref_c['D1_misses'], cand_c['D1_misses'])} | {_fmt_float(ratios.get('D1_misses'), 3)}x |",
            f"| `LL_misses` | {_fmt_int(ref_c['LL_misses'])} | {_fmt_int(cand_c['LL_misses'])} | "
            f"{_fmt_delta_pct(ref_c['LL_misses'], cand_c['LL_misses'])} | {_fmt_float(ratios.get('LL_misses'), 3)}x |",
            f"| `Branch_mispreds` | {_fmt_int(ref_c['Branch_mispreds'])} | {_fmt_int(cand_c['Branch_mispreds'])} | "
            f"{_fmt_delta_pct(ref_c['Branch_mispreds'], cand_c['Branch_mispreds'])} | {_fmt_float(ratios.get('Branch_mispreds'), 3)}x |",
            f"| **`Cost_det`** | **{_fmt_float(ref['cost']['Cost_det'], 1)}** | "
            f"**{_fmt_float(cand['cost']['Cost_det'], 1)}** | "
            f"**{_fmt_delta_pct(ref['cost']['Cost_det'], cand['cost']['Cost_det'])}** | "
            f"**`{sp['Cost_det']:.3f}x`** |",
        ])

    if ag is not None and ag.get("outcomes"):
        lines.extend([
            "",
            "<details>",
            "<summary>Anti-Gaming Differential Check Details</summary>",
            "",
            "| Case | Split | Status | Reason | Seed |",
            "|---|---|---|---|---|",
        ])
        for o in ag["outcomes"]:
            st = "PASS" if o["passed"] else "FAIL"
            seed = o.get("seed_hex") or "-"
            lines.append(
                f"| `{o['case_name']}` | `{o['split']}` | **{st}** | `{o['reason']}` | `{seed}` |"
            )
        lines.extend(["", "</details>"])

    return "\n".join(lines) + "\n"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render any DetPerf JSON report dictionary into clean Markdown."""
    rtype = report.get("report_type")
    if rtype == "profile":
        return _render_profile_md(report["profile"])
    if rtype == "compare":
        return _render_compare_md(report["comparison"])
    if rtype == "check":
        return _render_check_md(report["antigaming"])
    if rtype == "ci":
        return render_pr_comment(report)
    if rtype == "select":
        return _render_select_md(report["selection"])
    raise ValueError(f"Unknown report_type: {rtype!r}")


def write_report(
    report: Mapping[str, Any],
    *,
    json_path: Optional[Path | str] = None,
    markdown_path: Optional[Path | str] = None,
) -> None:
    """Write JSON and/or Markdown representations of a report to disk."""
    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(render_json(report), encoding="utf-8")
    if markdown_path is not None:
        mp = Path(markdown_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(render_markdown(report), encoding="utf-8")
