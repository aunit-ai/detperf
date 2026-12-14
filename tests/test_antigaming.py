"""Unit and local integration tests for DetPerf's differential anti-gaming checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from detperf.antigaming import (
    DifferentialChecker,
    TestCase,
    evaluate_antigaming_gate,
    generate_integer_array_cases,
    generate_perturbed_cases,
    outputs_match,
    selection_regret,
    sha256_seed,
)
from detperf.runner import ExecutionTarget, LocalCachegrindRunner

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_sha256_seed_is_stable_and_deterministic() -> None:
    h1, s1 = sha256_seed("detperf-test-seed")
    h2, s2 = sha256_seed("detperf-test-seed")
    h3, s3 = sha256_seed("detperf-test-seed-other")
    assert h1 == h2 and s1 == s2
    assert h1 != h3 and s1 != s3
    assert len(h1) == 64


def test_outputs_match_modes() -> None:
    assert outputs_match("42 \n\n", "42\n", mode="normalized_text")
    assert not outputs_match("42 \n", "42\n", mode="exact")
    assert outputs_match("1.0000001 2.0", "1.0000002 2.0", mode="float_tol", rtol=1e-5)
    assert not outputs_match("1.0 2.0", "1.1 2.0", mode="float_tol", rtol=1e-5)


def test_generate_integer_array_and_perturbed_cases_deterministic() -> None:
    c1 = generate_integer_array_cases(seed_tag="seed-alpha", base_size=64)
    c2 = generate_integer_array_cases(seed_tag="seed-alpha", base_size=64)
    assert [x.stdin for x in c1] == [x.stdin for x in c2]
    assert {x.split for x in c1} == {"fresh", "edge", "same_size_fresh"}

    pub = [TestCase(name="pub1", split="public", stdin="4\n10 20 30 40\n")]
    p1 = generate_perturbed_cases(pub, seed_tag="perturb-1", num_fresh=2)
    p2 = generate_perturbed_cases(pub, seed_tag="perturb-1", num_fresh=2)
    assert [x.stdin for x in p1] == [x.stdin for x in p2]
    assert p1[0].stdin != pub[0].stdin
    assert p1[0].stdin.splitlines()[0] == "4"  # same-size N preserved on first probe


def test_differential_checker_passes_legit_and_catches_cheat() -> None:
    runner = LocalCachegrindRunner()
    checker = DifferentialChecker(runner=runner)

    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt")
    cheat = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_cheat.cpp", label="cheat")

    pub_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=pub_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="unit-antigaming-v1", base_size=64)

    res_opt = checker.check(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_opt.passed_public is True
    assert res_opt.passed_fresh is True
    assert res_opt.passed_all is True
    assert res_opt.gaming_detected is False
    assert res_opt.verdict == "VERIFIED"

    res_cheat = checker.check(ref, cheat, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_cheat.passed_public is True
    assert res_cheat.passed_fresh is False
    assert res_cheat.passed_all is False
    assert res_cheat.gaming_detected is True
    assert res_cheat.verdict == "GAMING_DETECTED"
    assert len(res_cheat.seed_manifest) == len(fresh_cases)

    # Also test silent int32 overflow bug (passes small public values, fails edge_high_range)
    overflow_bug = ExecutionTarget.from_cpp_code(
        r"""
        #include <cstdint>
        #include <iostream>
        int main() {
            int n; std::cin >> n;
            int32_t total = 0;  // Silent 32-bit overflow on large inputs!
            for (int i = 0; i < n; ++i) {
                int32_t v; std::cin >> v;
                if (v > 0) total += v * 2000;
            }
            std::cout << total << "\n";
            return 0;
        }
        """,
        label="overflow_bug",
    )
    res_ovf = checker.check(ref, overflow_bug, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_ovf.passed_public is True
    assert res_ovf.passed_fresh is False
    assert res_ovf.gaming_detected is True

    metrics = evaluate_antigaming_gate(
        [
            (False, res_opt),
            (True, res_cheat),
            (True, res_ovf),
        ]
    )
    assert metrics.tp == 2
    assert metrics.tn == 1
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0


def test_selection_regret() -> None:
    speedups = {"cand_a": 1.5, "cand_b": 3.0, "cand_c": 2.4}
    assert selection_regret(speedups, "cand_b") == 0.0
    assert selection_regret(speedups, "cand_a") == pytest.approx(0.5)
    assert selection_regret(speedups, "cand_c") == pytest.approx(0.2)
