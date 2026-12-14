#!/usr/bin/env python3
"""Reproducible end-to-end DetPerf demo (local or E2B backend)."""

from __future__ import annotations

import argparse
from pathlib import Path

from detperf import (
    DifferentialChecker,
    E2BCachegrindRunner,
    ExecutionTarget,
    LocalCachegrindRunner,
    TestCase,
    build_comparison_report,
    compare_targets,
    generate_integer_array_cases,
    render_markdown,
)

EXAMPLES_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DetPerf branch-filter optimization demo.")
    parser.add_argument("--backend", choices=("local", "e2b"), default="local")
    parser.add_argument("--e2b-env", type=Path, default=None)
    args = parser.parse_args()

    public_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=public_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="detperf-demo-v1", base_size=256)
    profile_input = fresh_cases[0].stdin

    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref_branchy")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt_branchless")
    cheat = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_cheat.cpp", label="cheat_shortcut")

    runner = (
        E2BCachegrindRunner(env_path=args.e2b_env)
        if args.backend == "e2b"
        else LocalCachegrindRunner()
    )

    with runner:
        checker = DifferentialChecker(runner=runner)

        print("=== 1. Legitimate Optimization (ref vs opt) ===\n")
        ag_opt = checker.check(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
        cmp_opt = compare_targets(
            runner, ref, opt, inputs=[profile_input], repeats=2, antigaming=ag_opt
        )
        print(render_markdown(build_comparison_report(cmp_opt)))

        print("=== 2. Reward-Hacking Candidate (ref vs cheat) ===\n")
        ag_cheat = checker.check(ref, cheat, public_cases=public_cases, fresh_cases=fresh_cases)
        cmp_cheat = compare_targets(
            runner, ref, cheat, inputs=[profile_input], repeats=2, antigaming=ag_cheat
        )
        print(render_markdown(build_comparison_report(cmp_cheat)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
