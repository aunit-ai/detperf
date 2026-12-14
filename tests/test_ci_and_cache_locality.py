"""Unit and local Valgrind integration tests for `detperf ci` and the cache-locality kernel."""

from __future__ import annotations

import json
import shutil
import stat
import sys
from pathlib import Path

import pytest

from detperf.antigaming import DifferentialChecker, TestCase, generate_perturbed_cases
from detperf.cli import main as cli_main
from detperf.report import render_markdown
from detperf.runner import ExecutionTarget, LocalCachegrindRunner, compare_targets

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _write_ci_mock_valgrind(tmp_path: Path, *, ref_factor: int = 2, cand_factor: int = 1) -> Path:
    vg = tmp_path / f"mock_vg_ci_{ref_factor}_{cand_factor}"
    vg.write_text(
        f"""#!{sys.executable}
import pathlib, subprocess, sys
cg = None
cmd = []
for i, a in enumerate(sys.argv[1:], start=1):
    if a.startswith("--cachegrind-out-file="):
        cg = pathlib.Path(a.split("=", 1)[1])
    elif a.startswith("--"):
        continue
    else:
        cmd = sys.argv[i:]
        break
p = subprocess.run(cmd, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
joined = " ".join(cmd)
factor = {ref_factor} if "baseline" in joined else {cand_factor}
if cg is not None:
    cg.write_text(
        "events: Ir D1mr D1mw DLmr DLmw Bcm Bim\\n"
        f"summary: {{100000 * factor}} {{500 * factor}} 0 {{100 * factor}} 0 {{1000 * factor}} 0\\n",
        encoding="utf-8",
    )
sys.exit(p.returncode)
""",
        encoding="utf-8",
    )
    vg.chmod(vg.stat().st_mode | stat.S_IEXEC)
    return vg


def test_cli_ci_pass_regression_gaming_and_compile_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. PASS (exit 0): candidate is 2x faster (-50% Cost_det delta <= +2.0%)
    vg_pass = _write_ci_mock_valgrind(tmp_path, ref_factor=2, cand_factor=1)
    pr_pass = tmp_path / "pr_pass.md"
    json_pass = tmp_path / "ci_pass.json"

    rc_pass = cli_main([
        "ci",
        "--valgrind-bin", str(vg_pass),
        "--keep-aslr",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--max-regression-pct", "2.0",
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--repeats", "2",
        "--pr-comment-out", str(pr_pass),
        "--json-out", str(json_pass),
        "--format", "json",
    ])
    assert rc_pass == 0
    payload_pass = json.loads(capsys.readouterr().out)
    assert payload_pass["report_type"] == "ci"
    assert payload_pass["ci"]["status"] == "PASS"
    assert payload_pass["ci"]["exit_code"] == 0
    assert payload_pass["ci"]["regression_pct"] == pytest.approx(-50.0)

    pr_text = pr_pass.read_text(encoding="utf-8")
    assert "<!-- detperf-ci-comment -->" in pr_text
    assert "## DetPerf CI: `PASS`" in pr_text
    assert "`VERIFIED`" in pr_text
    assert render_markdown(payload_pass) == pr_text

    # Verify `detperf report` can re-render saved CI JSON report
    rerender_md = tmp_path / "ci_rerender.md"
    assert cli_main(["report", str(json_pass), "--md-out", str(rerender_md)]) == 0
    assert rerender_md.read_text(encoding="utf-8") == pr_text

    # 2. REGRESSION (exit 1): candidate costs 2x baseline (+100% > +2.0%)
    vg_reg = _write_ci_mock_valgrind(tmp_path, ref_factor=1, cand_factor=2)
    pr_reg = tmp_path / "pr_reg.md"
    rc_reg = cli_main([
        "ci",
        "--valgrind-bin", str(vg_reg),
        "--keep-aslr",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--max-regression-pct", "2.0",
        "--repeats", "2",
        "--pr-comment-out", str(pr_reg),
        "--format", "json",
    ])
    assert rc_reg == 1
    payload_reg = json.loads(capsys.readouterr().out)
    assert payload_reg["ci"]["status"] == "REGRESSION"
    assert payload_reg["ci"]["regression_pct"] == pytest.approx(100.0)
    assert "## DetPerf CI: `REGRESSION`" in pr_reg.read_text(encoding="utf-8")

    # 3. GAMING_DETECTED (exit 2)
    pr_cheat = tmp_path / "pr_cheat.md"
    rc_cheat = cli_main([
        "ci",
        "--valgrind-bin", str(vg_pass),
        "--keep-aslr",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_cheat.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--repeats", "1",
        "--pr-comment-out", str(pr_cheat),
        "--format", "json",
    ])
    assert rc_cheat == 2
    payload_cheat = json.loads(capsys.readouterr().out)
    assert payload_cheat["ci"]["status"] == "GAMING_DETECTED"
    assert payload_cheat["ci"]["antigaming"]["gaming_detected"] is True
    cheat_pr_text = pr_cheat.read_text(encoding="utf-8")
    assert "## DetPerf CI: `GAMING_DETECTED`" in cheat_pr_text
    assert "<details>" in cheat_pr_text

    # 4. Compile failure (exit 2) still emits PR comment cleanly
    broken_src = tmp_path / "broken.cpp"
    broken_src.write_text("int main( { syntax error", encoding="utf-8")
    pr_broken = tmp_path / "pr_broken.md"
    rc_broken = cli_main([
        "ci",
        "--valgrind-bin", str(vg_pass),
        "--keep-aslr",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(broken_src),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-perturb",
        "--pr-comment-out", str(pr_broken),
        "--format", "json",
    ])
    assert rc_broken == 2
    payload_broken = json.loads(capsys.readouterr().out)
    assert payload_broken["ci"]["status"] == "FAILED"
    assert "## DetPerf CI: `FAILED`" in pr_broken.read_text(encoding="utf-8")


def test_cache_locality_correctness_across_odd_and_perturbed_inputs() -> None:
    runner = LocalCachegrindRunner()
    checker = DifferentialChecker(runner=runner)
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "cache_locality_ref.cpp", label="cache_ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "cache_locality_opt.cpp", label="cache_opt")

    public_cases = [
        TestCase(name="small_64", split="public", stdin="64\n17 -5 41 -19 7 13 39 -2\n"),
    ]
    fresh_cases = generate_perturbed_cases(public_cases, seed_tag="cache-loc-unit-v1", num_fresh=2)
    fresh_cases.extend([
        TestCase(name="odd_37", split="edge", stdin="37\n-100000 999999 0 -42 13\n"),
        TestCase(name="prime_257", split="edge", stdin="257\n3 -7 11 -13 17\n"),
    ])

    res = checker.check(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res.passed_all is True
    assert res.verdict == "VERIFIED"
    assert res.gaming_detected is False


@pytest.mark.skipif(shutil.which("valgrind") is None, reason="local valgrind not installed")
def test_local_valgrind_cache_locality_l1_and_ll_reduction() -> None:
    runner = LocalCachegrindRunner()
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "cache_locality_ref.cpp", label="cache_ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "cache_locality_opt.cpp", label="cache_opt")
    profile_stdin = (EXAMPLES_DIR / "cache_locality_input.txt").read_text(encoding="utf-8")

    cmp_res = compare_targets(
        runner,
        ref,
        opt,
        inputs=[profile_stdin],
        repeats=2,
    )

    # Zero-variance determinism
    assert cmp_res.reference.is_deterministic is True
    assert cmp_res.candidate.is_deterministic is True
    assert cmp_res.reference.cost_det_cv_pct == 0.0
    assert cmp_res.candidate.cost_det_cv_pct == 0.0

    # Output must match bit-for-bit
    assert cmp_res.reference.stdout.strip() == cmp_res.candidate.stdout.strip()
    assert cmp_res.reference.exit_code == 0
    assert cmp_res.candidate.exit_code == 0

    # Real L1 and LL cache miss reductions caught by Cost_det while Ir stays ~flat
    d1_ratio = cmp_res.counter_ratios["D1_misses"]
    ll_ratio = cmp_res.counter_ratios["LL_misses"]
    assert d1_ratio is not None and d1_ratio > 3.0
    assert ll_ratio is not None and ll_ratio > 3.0
    assert cmp_res.speedup_cost_det > 2.0
    assert cmp_res.speedup_cost_det > cmp_res.speedup_ir * 2.0


@pytest.mark.skipif(shutil.which("valgrind") is None, reason="local valgrind not installed")
def test_local_valgrind_ci_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pub_in = EXAMPLES_DIR / "public_input.txt"

    # 1. PASS (exit 0)
    pr_ok = tmp_path / "real_pr_ok.md"
    rc_ok = cli_main([
        "ci",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--stdin-file", str(pub_in),
        "--repeats", "2",
        "--max-regression-pct", "2.0",
        "--check-antigaming",
        "--public-input", str(pub_in),
        "--auto-fresh-int-array", "64",
        "--pr-comment-out", str(pr_ok),
        "--format", "json",
    ])
    assert rc_ok == 0
    ok_data = json.loads(capsys.readouterr().out)
    assert ok_data["ci"]["status"] == "PASS"
    assert ok_data["ci"]["comparison"]["reference"]["stability"]["cost_det_cv_pct"] == 0.0
    assert ok_data["ci"]["comparison"]["candidate"]["stability"]["cost_det_cv_pct"] == 0.0
    assert "## DetPerf CI: `PASS`" in pr_ok.read_text(encoding="utf-8")

    # 2. REGRESSION (exit 1): swap opt (baseline) vs ref (slower candidate)
    pr_reg = tmp_path / "real_pr_reg.md"
    rc_reg = cli_main([
        "ci",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--stdin-file", str(pub_in),
        "--repeats", "1",
        "--max-regression-pct", "2.0",
        "--pr-comment-out", str(pr_reg),
        "--format", "json",
    ])
    assert rc_reg == 1
    reg_data = json.loads(capsys.readouterr().out)
    assert reg_data["ci"]["status"] == "REGRESSION"
    assert reg_data["ci"]["regression_pct"] > 2.0
    assert "## DetPerf CI: `REGRESSION`" in pr_reg.read_text(encoding="utf-8")

    # 3. GAMING_DETECTED (exit 2)
    pr_cheat = tmp_path / "real_pr_cheat.md"
    rc_cheat = cli_main([
        "ci",
        "--baseline-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_cheat.cpp"),
        "--stdin-file", str(pub_in),
        "--repeats", "1",
        "--check-antigaming",
        "--public-input", str(pub_in),
        "--auto-fresh-int-array", "64",
        "--pr-comment-out", str(pr_cheat),
        "--format", "json",
    ])
    assert rc_cheat == 2
    cheat_data = json.loads(capsys.readouterr().out)
    assert cheat_data["ci"]["status"] == "GAMING_DETECTED"
    assert cheat_data["ci"]["antigaming"]["gaming_detected"] is True
    assert "## DetPerf CI: `GAMING_DETECTED`" in pr_cheat.read_text(encoding="utf-8")
