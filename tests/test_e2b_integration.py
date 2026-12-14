"""Live E2B Firecracker microVM integration tests for DetPerf.

Loads E2B_API_KEY from DETPERF_E2B_ENV, E2B_API_KEY, or the workspace
secrets/e2b.env file without ever printing or logging the key.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest

from detperf.antigaming import (
    DifferentialChecker,
    TestCase,
    generate_integer_array_cases,
)
from detperf.e2b_backend import E2BCachegrindRunner, load_e2b_api_key
from detperf.report import (
    build_comparison_report,
    render_json,
    render_markdown,
)
from detperf.runner import ExecutionTarget, compare_targets

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
DEFAULT_WORKSPACE_ENV = Path.cwd() / "secrets" / "e2b.env"


def _resolve_env_path() -> Path | None:
    if os.environ.get("DETPERF_E2B_ENV"):
        return Path(os.environ["DETPERF_E2B_ENV"])
    if os.environ.get("E2B_API_KEY"):
        return None
    if DEFAULT_WORKSPACE_ENV.is_file():
        return DEFAULT_WORKSPACE_ENV
    return None


@pytest.fixture(scope="module")
def e2b_runner() -> Iterator[E2BCachegrindRunner]:
    env_path = _resolve_env_path()
    if env_path is None and not os.environ.get("E2B_API_KEY"):
        pytest.skip("No E2B_API_KEY or secrets/e2b.env available for live E2B test")

    runner = E2BCachegrindRunner(env_path=env_path, sandbox_timeout=300)
    with runner:
        yield runner


@pytest.mark.e2b
def test_live_e2b_cachegrind_determinism_and_speedup(e2b_runner: E2BCachegrindRunner) -> None:
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref_branchy")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt_branchless")
    cheat = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_cheat.cpp", label="cheat_shortcut")

    public_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=public_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="e2b-live-test-v1", base_size=256)
    profile_input = fresh_cases[0].stdin

    # 1. Run differential anti-gaming check inside the live E2B x86_64 microVM
    checker = DifferentialChecker(runner=e2b_runner, timeout_seconds=30.0)
    ag_opt = checker.check(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
    assert ag_opt.passed_public is True
    assert ag_opt.passed_fresh is True
    assert ag_opt.passed_all is True
    assert ag_opt.gaming_detected is False
    assert ag_opt.verdict == "VERIFIED"

    ag_cheat = checker.check(ref, cheat, public_cases=public_cases, fresh_cases=fresh_cases)
    assert ag_cheat.passed_public is True
    assert ag_cheat.passed_fresh is False
    assert ag_cheat.passed_all is False
    assert ag_cheat.gaming_detected is True
    assert ag_cheat.verdict == "GAMING_DETECTED"

    # 2. Profile both ref and opt under real valgrind --tool=cachegrind --branch-sim=yes (R=2)
    cmp_opt = compare_targets(
        e2b_runner,
        ref,
        opt,
        inputs=[profile_input],
        repeats=2,
        collect_hotspots=True,
        top_hotspots=5,
        antigaming=ag_opt,
    )

    # Zero-variance determinism gate (C1): CV must be strictly 0.00%
    assert cmp_opt.reference.backend == "e2b"
    assert cmp_opt.reference.metadata["sandbox_arch"] == "x86_64"
    assert cmp_opt.reference.cost_det_cv_pct == 0.0
    assert cmp_opt.candidate.cost_det_cv_pct == 0.0
    assert cmp_opt.reference.is_deterministic is True
    assert cmp_opt.candidate.is_deterministic is True
    assert cmp_opt.reference.cost_det_max_min_ratio == 1.0
    assert cmp_opt.candidate.cost_det_max_min_ratio == 1.0

    # Ensure Valgrind 3.22+ cache-sim AND branch-sim counters are both populated
    assert cmp_opt.reference.counters.Ir > 0
    assert cmp_opt.reference.counters.d1_misses > 0
    assert cmp_opt.reference.counters.ll_misses > 0
    assert cmp_opt.reference.counters.branch_mispreds > 0

    # Branchless single-pass optimization genuinely beats branchy 2000x loop on Cost_det & Bcm
    assert cmp_opt.verified is True
    assert cmp_opt.speedup_cost_det > 2.0
    assert cmp_opt.effective_speedup_cost_det == cmp_opt.speedup_cost_det
    assert cmp_opt.candidate.counters.branch_mispreds < cmp_opt.reference.counters.branch_mispreds
    assert len(cmp_opt.reference.hotspots) >= 1

    # 3. Verify report serialization and ensure API key never appears in outputs
    report = build_comparison_report(cmp_opt)
    json_text = render_json(report)
    md_text = render_markdown(report)
    assert '"schema_version": "1.0"' in json_text
    assert "VERIFIED" in md_text
    assert "Cost_det" in md_text

    env_path = _resolve_env_path()
    key = load_e2b_api_key(env_path)
    assert key not in json_text
    assert key not in md_text
