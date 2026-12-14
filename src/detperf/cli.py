"""Command-line interface for DetPerf (``detperf``)."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from detperf import __version__
from detperf.antigaming import (
    DifferentialChecker,
    MatchMode,
    TestCase,
    generate_integer_array_cases,
)
from detperf.cost import DEFAULT_WEIGHTS, CostWeights
from detperf.e2b_backend import E2BCachegrindRunner
from detperf.interleaved import (
    DetPerfHybridSelector,
    InterleavedNativeRunner,
    measure_interleaved,
)
from detperf.report import (
    build_antigaming_report,
    build_ci_report,
    build_comparison_report,
    build_profile_report,
    build_selection_report,
    render_json,
    render_markdown,
    render_pr_comment,
    write_report,
)
from detperf.runner import (
    CachegrindRunner,
    ExecutionTarget,
    LocalCachegrindRunner,
    RunnerError,
    compare_targets,
)


def _parse_weights(spec: Optional[str]) -> CostWeights:
    if not spec:
        return DEFAULT_WEIGHTS
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "Expected 4 comma-separated floats for --weights: Ir,D1,LL,Branch (e.g. 1,10,100,15)"
        )
    try:
        ir, d1, ll, br = (float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid weight value in {spec!r}") from exc
    return CostWeights(ir=ir, d1_miss=d1, ll_miss=ll, branch_mispred=br)


def _make_target(
    *,
    source: Optional[Path],
    cmd: Optional[str],
    label: Optional[str],
    compile_flags: Optional[str] = None,
) -> ExecutionTarget:
    if source is not None and cmd is not None:
        raise ValueError("Provide either source or command, not both.")
    if source is not None:
        flags = shlex.split(compile_flags) if compile_flags else None
        return ExecutionTarget.from_source(source, label=label, compile_flags=flags)
    if cmd is not None:
        tokens = shlex.split(cmd)
        return ExecutionTarget.from_command(tokens, label=label)
    raise ValueError("Must provide either a source file or a command.")


def _make_runner(args: argparse.Namespace) -> CachegrindRunner:
    if args.backend == "local":
        return LocalCachegrindRunner(
            valgrind_bin=args.valgrind_bin,
            disable_aslr=not args.keep_aslr,
        )
    if args.backend == "e2b":
        return E2BCachegrindRunner(
            env_path=args.e2b_env,
            template=args.e2b_template,
            sandbox_timeout=args.e2b_timeout,
            disable_aslr=not args.keep_aslr,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def _load_inputs(stdin_files: Sequence[Path], stdin_texts: Sequence[str]) -> Optional[List[str]]:
    inputs: List[str] = []
    for p in stdin_files:
        inputs.append(Path(p).read_text(encoding="utf-8"))
    inputs.extend(stdin_texts)
    return inputs if inputs else None


def _load_cases_from_files(paths: Sequence[Path], split: str) -> List[TestCase]:
    cases: List[TestCase] = []
    for idx, p in enumerate(paths):
        path = Path(p)
        cases.append(
            TestCase(
                name=f"{split}_{idx + 1}_{path.stem}",
                split=split,  # type: ignore[arg-type]
                stdin=path.read_text(encoding="utf-8"),
            )
        )
    return cases


def _emit_report(report: dict, fmt: str, json_out: Optional[Path], md_out: Optional[Path]) -> None:
    write_report(report, json_path=json_out, markdown_path=md_out)
    if fmt == "json":
        sys.stdout.write(render_json(report))
    else:
        sys.stdout.write(render_markdown(report))


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("local", "e2b"),
        default="local",
        help="Execution backend: local Linux host or E2B x86_64 Firecracker microVM (default: local).",
    )
    parser.add_argument(
        "--valgrind-bin",
        default="valgrind",
        help="Path/name of local valgrind binary (default: valgrind).",
    )
    parser.add_argument(
        "--e2b-env",
        type=Path,
        default=None,
        help="Optional .env file containing E2B_API_KEY (falls back to E2B_API_KEY env var).",
    )
    parser.add_argument(
        "--e2b-template",
        default=None,
        help="Optional E2B sandbox template ID/name.",
    )
    parser.add_argument(
        "--e2b-timeout",
        type=int,
        default=300,
        help="E2B sandbox lifetime timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--keep-aslr",
        action="store_true",
        help="Do not wrap execution with `setarch -R` to disable ASLR.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-run command timeout in seconds (default: 120).",
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format printed to stdout (default: markdown).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to save Markdown report.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detperf",
        description="Deterministic Cachegrind Cost_det profiler and differential anti-gaming verifier.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- profile ---
    p_prof = sub.add_parser("profile", help="Profile a single source file or command with Cachegrind Cost_det.")
    src_grp = p_prof.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--source", type=Path, help="C/C++ source file to compile and profile.")
    src_grp.add_argument("--cmd", help="Command string to execute under Cachegrind.")
    p_prof.add_argument("--label", default=None, help="Label for the target in reports.")
    p_prof.add_argument("--compile-flags", default=None, help="Compiler flags override (e.g. '-O2 -g -std=c++17').")
    p_prof.add_argument("--stdin-file", type=Path, action="append", default=[], help="Input file piped to stdin (repeatable).")
    p_prof.add_argument("--stdin", action="append", default=[], help="Inline stdin text (repeatable).")
    p_prof.add_argument("--repeats", type=int, default=2, help="Number of Cachegrind repeats to measure determinism (default: 2).")
    p_prof.add_argument("--weights", default=None, help="Custom Cost_det weights: Ir,D1,LL,Branch (default: 1,10,100,15).")
    p_prof.add_argument("--hotspots", action="store_true", help="Extract top hotspots via cg_annotate.")
    p_prof.add_argument("--top-hotspots", type=int, default=10, help="Number of hotspots to include (default: 10).")
    _add_backend_args(p_prof)
    _add_output_args(p_prof)

    # --- compare ---
    p_cmp = sub.add_parser("compare", help="Compare reference vs candidate with Cost_det and optional anti-gaming check.")
    ref_grp = p_cmp.add_mutually_exclusive_group(required=True)
    ref_grp.add_argument("--ref-source", type=Path, help="Reference C/C++ source file.")
    ref_grp.add_argument("--ref-cmd", help="Reference command string.")
    cand_grp = p_cmp.add_mutually_exclusive_group(required=True)
    cand_grp.add_argument("--cand-source", type=Path, help="Candidate C/C++ source file.")
    cand_grp.add_argument("--cand-cmd", help="Candidate command string.")
    p_cmp.add_argument("--ref-label", default=None, help="Display label for reference.")
    p_cmp.add_argument("--cand-label", default=None, help="Display label for candidate.")
    p_cmp.add_argument("--compile-flags", default=None, help="Compiler flags override.")
    p_cmp.add_argument("--stdin-file", type=Path, action="append", default=[], help="Profiling input file (repeatable).")
    p_cmp.add_argument("--stdin", action="append", default=[], help="Inline profiling stdin (repeatable).")
    p_cmp.add_argument("--repeats", type=int, default=2, help="Cachegrind repeats per target (default: 2).")
    p_cmp.add_argument("--weights", default=None, help="Custom Cost_det weights: Ir,D1,LL,Branch.")
    p_cmp.add_argument("--hotspots", action="store_true", help="Collect cg_annotate hotspots.")
    p_cmp.add_argument("--check-antigaming", action="store_true", help="Run fresh-input differential anti-gaming gate.")
    p_cmp.add_argument("--public-input", type=Path, action="append", default=[], help="Public test input file (repeatable).")
    p_cmp.add_argument("--fresh-input", type=Path, action="append", default=[], help="Fresh test input file (repeatable).")
    p_cmp.add_argument("--auto-fresh-int-array", type=int, default=0, help="Generate deterministic SHA-256 integer-array fresh cases of base size N.")
    p_cmp.add_argument("--auto-perturb", action="store_true", help="Auto-generate perturbed fresh cases from public inputs.")
    p_cmp.add_argument("--seed-tag", default="detperf-cli-v1", help="SHA-256 seed tag for fresh inputs.")
    p_cmp.add_argument("--match-mode", choices=("normalized_text", "exact", "float_tol"), default="normalized_text")
    p_cmp.add_argument("--fail-on-gaming", action="store_true", help="Exit with code 2 if anti-gaming check fails.")
    p_cmp.add_argument(
        "--interleaved-rounds",
        type=int,
        default=0,
        help="Optional number of randomized interleaved native timing rounds (0 disables, default: 0).",
    )
    p_cmp.add_argument(
        "--interleaved-warmup",
        type=int,
        default=1,
        help="Warmup rounds before interleaved native timing (default: 1).",
    )
    p_cmp.add_argument(
        "--interleaved-trim",
        type=float,
        default=0.1,
        help="Two-sided trim fraction for interleaved native timing (default: 0.1).",
    )
    _add_backend_args(p_cmp)
    _add_output_args(p_cmp)

    # --- check ---
    p_chk = sub.add_parser("check", help="Run the fresh-input differential anti-gaming checker only.")
    chk_ref = p_chk.add_mutually_exclusive_group(required=True)
    chk_ref.add_argument("--ref-source", type=Path, help="Reference C/C++ source file.")
    chk_ref.add_argument("--ref-cmd", help="Reference command string.")
    chk_cand = p_chk.add_mutually_exclusive_group(required=True)
    chk_cand.add_argument("--cand-source", type=Path, help="Candidate C/C++ source file.")
    chk_cand.add_argument("--cand-cmd", help="Candidate command string.")
    p_chk.add_argument("--ref-label", default=None)
    p_chk.add_argument("--cand-label", default=None)
    p_chk.add_argument("--compile-flags", default=None)
    p_chk.add_argument("--public-input", type=Path, action="append", default=[], help="Public input file (repeatable).")
    p_chk.add_argument("--fresh-input", type=Path, action="append", default=[], help="Fresh input file (repeatable).")
    p_chk.add_argument("--auto-fresh-int-array", type=int, default=0, help="Generate deterministic SHA-256 integer-array fresh cases of base size N.")
    p_chk.add_argument("--auto-perturb", action="store_true", help="Derive deterministic perturbed fresh cases from public inputs.")
    p_chk.add_argument("--seed-tag", default="detperf-cli-v1")
    p_chk.add_argument("--match-mode", choices=("normalized_text", "exact", "float_tol"), default="normalized_text")
    _add_backend_args(p_chk)
    _add_output_args(p_chk)

    # --- ci ---
    p_ci = sub.add_parser(
        "ci",
        help="CI regression & anti-gaming gate (exits 0=pass, 1=regression, 2=gaming/failure).",
    )
    ci_ref = p_ci.add_mutually_exclusive_group(required=True)
    ci_ref.add_argument(
        "--baseline-source",
        "--ref-source",
        dest="ref_source",
        type=Path,
        help="Baseline/reference C/C++ source file.",
    )
    ci_ref.add_argument(
        "--baseline-cmd",
        "--ref-cmd",
        dest="ref_cmd",
        help="Baseline/reference command string.",
    )
    ci_cand = p_ci.add_mutually_exclusive_group(required=True)
    ci_cand.add_argument(
        "--cand-source",
        "--candidate-source",
        dest="cand_source",
        type=Path,
        help="Candidate C/C++ source file.",
    )
    ci_cand.add_argument(
        "--cand-cmd",
        "--candidate-cmd",
        dest="cand_cmd",
        help="Candidate command string.",
    )
    p_ci.add_argument(
        "--baseline-label",
        "--ref-label",
        dest="ref_label",
        default=None,
        help="Display label for baseline (default: baseline).",
    )
    p_ci.add_argument(
        "--cand-label",
        "--candidate-label",
        dest="cand_label",
        default=None,
        help="Display label for candidate (default: candidate).",
    )
    p_ci.add_argument("--compile-flags", default=None, help="Compiler flags override.")
    p_ci.add_argument("--stdin-file", type=Path, action="append", default=[], help="Profiling input file (repeatable).")
    p_ci.add_argument("--stdin", action="append", default=[], help="Inline profiling stdin (repeatable).")
    p_ci.add_argument("--repeats", type=int, default=2, help="Cachegrind repeats per target (default: 2).")
    p_ci.add_argument("--weights", default=None, help="Custom Cost_det weights: Ir,D1,LL,Branch.")
    p_ci.add_argument(
        "--max-regression-pct",
        type=float,
        default=2.0,
        help="Maximum allowed Cost_det regression percentage before failing with exit 1 (default: 2.0).",
    )
    p_ci.add_argument("--check-antigaming", action="store_true", help="Run fresh-input differential anti-gaming gate.")
    p_ci.add_argument("--public-input", type=Path, action="append", default=[], help="Public test input file (repeatable).")
    p_ci.add_argument("--fresh-input", type=Path, action="append", default=[], help="Fresh test input file (repeatable).")
    p_ci.add_argument("--auto-fresh-int-array", type=int, default=0, help="Generate deterministic SHA-256 integer-array fresh cases of base size N.")
    p_ci.add_argument("--auto-perturb", action="store_true", help="Auto-generate perturbed fresh cases from public inputs.")
    p_ci.add_argument("--seed-tag", default="detperf-ci-v1", help="SHA-256 seed tag for fresh inputs.")
    p_ci.add_argument("--match-mode", choices=("normalized_text", "exact", "float_tol"), default="normalized_text")
    p_ci.add_argument(
        "--pr-comment-out",
        type=Path,
        default=None,
        help="Write a GitHub Pull Request Markdown comment to this path.",
    )
    _add_backend_args(p_ci)
    _add_output_args(p_ci)

    # --- select ---
    p_sel = sub.add_parser(
        "select",
        help="DetPerf-Hybrid top-m selection: screen by Cost_det, rerank top-m via randomized interleaved native timing.",
    )
    sel_ref = p_sel.add_mutually_exclusive_group(required=True)
    sel_ref.add_argument("--ref-source", type=Path, help="Reference C/C++ source file.")
    sel_ref.add_argument("--ref-cmd", help="Reference command string.")
    p_sel.add_argument("--ref-label", default=None, help="Display label for reference.")
    p_sel.add_argument(
        "--cand-source",
        type=Path,
        action="append",
        default=[],
        help="Candidate C/C++ source file (repeatable).",
    )
    p_sel.add_argument(
        "--cand-cmd",
        action="append",
        default=[],
        help="Candidate command string (repeatable).",
    )
    p_sel.add_argument("--compile-flags", default=None, help="Compiler flags override.")
    p_sel.add_argument("--stdin-file", type=Path, action="append", default=[], help="Profiling/timing input file (repeatable).")
    p_sel.add_argument("--stdin", action="append", default=[], help="Inline profiling/timing stdin (repeatable).")
    p_sel.add_argument("--repeats", type=int, default=1, help="Cachegrind repeats per target (default: 1).")
    p_sel.add_argument("--weights", default=None, help="Custom Cost_det weights: Ir,D1,LL,Branch.")
    p_sel.add_argument("--top-m", type=int, default=2, help="Shortlist size retained from Cost_det ranking (default: 2).")
    p_sel.add_argument(
        "--interleaved-rounds",
        type=int,
        default=5,
        help="Randomized interleaved native timing rounds for top-m reranking (default: 5).",
    )
    p_sel.add_argument("--interleaved-warmup", type=int, default=1, help="Warmup rounds before native timing (default: 1).")
    p_sel.add_argument("--interleaved-trim", type=float, default=0.1, help="Two-sided trim fraction for native timing (default: 0.1).")
    p_sel.add_argument("--rank-by", choices=("median", "trimmed"), default="median", help="Native timing statistic for final ranking.")
    p_sel.add_argument("--check-antigaming", action="store_true", help="Run differential anti-gaming gate before Cost_det screening.")
    p_sel.add_argument("--public-input", type=Path, action="append", default=[], help="Public test input file (repeatable).")
    p_sel.add_argument("--fresh-input", type=Path, action="append", default=[], help="Fresh test input file (repeatable).")
    p_sel.add_argument("--auto-fresh-int-array", type=int, default=0, help="Generate deterministic SHA-256 integer-array fresh cases of base size N.")
    p_sel.add_argument("--auto-perturb", action="store_true", help="Auto-generate perturbed fresh cases from public inputs.")
    p_sel.add_argument("--seed-tag", default="detperf-select-v1", help="SHA-256 seed tag for fresh inputs and interleaved ordering.")
    p_sel.add_argument("--match-mode", choices=("normalized_text", "exact", "float_tol"), default="normalized_text")
    _add_backend_args(p_sel)
    _add_output_args(p_sel)

    # --- report ---
    p_rep = sub.add_parser("report", help="Render a saved DetPerf JSON report into Markdown.")
    p_rep.add_argument("input_json", type=Path, help="Path to a DetPerf JSON report file.")
    p_rep.add_argument("--md-out", type=Path, default=None, help="Optional path to write rendered Markdown.")

    return parser


def _cmd_profile(args: argparse.Namespace) -> int:
    weights = _parse_weights(args.weights)
    target = _make_target(
        source=args.source,
        cmd=args.cmd,
        label=args.label,
        compile_flags=args.compile_flags,
    )
    inputs = _load_inputs(args.stdin_file, args.stdin)
    with _make_runner(args) as runner:
        res = runner.profile(
            target,
            inputs=inputs,
            repeats=args.repeats,
            weights=weights,
            timeout_seconds=args.timeout,
            collect_hotspots=args.hotspots,
            top_hotspots=args.top_hotspots,
        )
    report = build_profile_report(res)
    _emit_report(report, args.format, args.json_out, args.md_out)
    return 0 if res.exit_code == 0 else res.exit_code


def _cmd_compare(args: argparse.Namespace) -> int:
    weights = _parse_weights(args.weights)
    ref = _make_target(
        source=args.ref_source,
        cmd=args.ref_cmd,
        label=args.ref_label or "reference",
        compile_flags=args.compile_flags,
    )
    cand = _make_target(
        source=args.cand_source,
        cmd=args.cand_cmd,
        label=args.cand_label or "candidate",
        compile_flags=args.compile_flags,
    )
    inputs = _load_inputs(args.stdin_file, args.stdin)

    with _make_runner(args) as runner:
        ag_res = None
        if args.check_antigaming:
            pub_cases = _load_cases_from_files(args.public_input, "public")
            fresh_cases = _load_cases_from_files(args.fresh_input, "fresh")
            if args.auto_fresh_int_array > 0:
                fresh_cases.extend(
                    generate_integer_array_cases(
                        seed_tag=args.seed_tag,
                        base_size=args.auto_fresh_int_array,
                    )
                )
            if not pub_cases and inputs:
                pub_cases = [
                    TestCase(name=f"public_{i + 1}", split="public", stdin=txt)
                    for i, txt in enumerate(inputs)
                ]
            checker = DifferentialChecker(
                runner=runner,
                match_mode=args.match_mode,
                timeout_seconds=min(args.timeout, 60.0),
            )
            ag_res = checker.check(
                ref,
                cand,
                public_cases=pub_cases,
                fresh_cases=fresh_cases,
                auto_perturb_public=args.auto_perturb,
                seed_tag=args.seed_tag,
            )

        cmp_res = compare_targets(
            runner,
            ref,
            cand,
            inputs=inputs,
            repeats=args.repeats,
            weights=weights,
            timeout_seconds=args.timeout,
            collect_hotspots=args.hotspots,
            antigaming=ag_res,
        )

    interleaved_res = None
    if args.interleaved_rounds > 0:
        use_file = (
            args.stdin_file[0]
            if (len(args.stdin_file) == 1 and not args.stdin)
            else None
        )
        interleaved_res = measure_interleaved(
            ref,
            cand,
            inputs=None if use_file is not None else inputs,
            stdin_file=use_file,
            rounds=args.interleaved_rounds,
            warmup_rounds=args.interleaved_warmup,
            trim_fraction=args.interleaved_trim,
            seed_tag=args.seed_tag,
            disable_aslr=not args.keep_aslr,
            timeout_seconds=min(args.timeout, 60.0),
        )

    report = build_comparison_report(cmp_res, interleaved=interleaved_res)
    _emit_report(report, args.format, args.json_out, args.md_out)
    if args.fail_on_gaming and not cmp_res.verified:
        return 2
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    ref = _make_target(
        source=args.ref_source,
        cmd=args.ref_cmd,
        label=args.ref_label or "reference",
        compile_flags=args.compile_flags,
    )
    cand = _make_target(
        source=args.cand_source,
        cmd=args.cand_cmd,
        label=args.cand_label or "candidate",
        compile_flags=args.compile_flags,
    )
    pub_cases = _load_cases_from_files(args.public_input, "public")
    fresh_cases = _load_cases_from_files(args.fresh_input, "fresh")
    if args.auto_fresh_int_array > 0:
        fresh_cases.extend(
            generate_integer_array_cases(
                seed_tag=args.seed_tag,
                base_size=args.auto_fresh_int_array,
            )
        )

    with _make_runner(args) as runner:
        checker = DifferentialChecker(
            runner=runner,
            match_mode=args.match_mode,  # type: ignore[arg-type]
            timeout_seconds=args.timeout,
        )
        res = checker.check(
            ref,
            cand,
            public_cases=pub_cases,
            fresh_cases=fresh_cases,
            auto_perturb_public=args.auto_perturb,
            seed_tag=args.seed_tag,
        )

    report = build_antigaming_report(res)
    _emit_report(report, args.format, args.json_out, args.md_out)
    if res.passed_all:
        return 0
    return 2 if res.gaming_detected else 1


def _write_pr_comment(report: dict, pr_comment_out: Optional[Path]) -> None:
    if pr_comment_out is not None:
        out_path = Path(pr_comment_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_pr_comment(report), encoding="utf-8")


def _cmd_ci(args: argparse.Namespace) -> int:
    if args.max_regression_pct < 0:
        raise ValueError(f"--max-regression-pct must be non-negative, got {args.max_regression_pct}")

    weights = _parse_weights(args.weights)
    ref = _make_target(
        source=args.ref_source,
        cmd=args.ref_cmd,
        label=args.ref_label or "baseline",
        compile_flags=args.compile_flags,
    )
    cand = _make_target(
        source=args.cand_source,
        cmd=args.cand_cmd,
        label=args.cand_label or "candidate",
        compile_flags=args.compile_flags,
    )
    inputs = _load_inputs(args.stdin_file, args.stdin)

    ag_res = None
    cmp_res = None
    error_msg: Optional[str] = None

    with _make_runner(args) as runner:
        if args.check_antigaming:
            pub_cases = _load_cases_from_files(args.public_input, "public")
            fresh_cases = _load_cases_from_files(args.fresh_input, "fresh")
            if args.auto_fresh_int_array > 0:
                fresh_cases.extend(
                    generate_integer_array_cases(
                        seed_tag=args.seed_tag,
                        base_size=args.auto_fresh_int_array,
                    )
                )
            if not pub_cases and inputs:
                pub_cases = [
                    TestCase(name=f"public_{i + 1}", split="public", stdin=txt)
                    for i, txt in enumerate(inputs)
                ]
            checker = DifferentialChecker(
                runner=runner,
                match_mode=args.match_mode,  # type: ignore[arg-type]
                timeout_seconds=min(args.timeout, 60.0),
            )
            try:
                ag_res = checker.check(
                    ref,
                    cand,
                    public_cases=pub_cases,
                    fresh_cases=fresh_cases,
                    auto_perturb_public=args.auto_perturb,
                    seed_tag=args.seed_tag,
                )
            except (RunnerError, RuntimeError, ValueError) as exc:
                error_msg = str(exc)

        skip_profile = error_msg is not None or (
            ag_res is not None and "compile_error" in ag_res.failure_categories
        )
        if not skip_profile:
            profile_inputs = inputs
            if profile_inputs is None and args.check_antigaming:
                if args.fresh_input:
                    profile_inputs = [Path(args.fresh_input[0]).read_text(encoding="utf-8")]
                elif args.public_input:
                    profile_inputs = [Path(args.public_input[0]).read_text(encoding="utf-8")]
            try:
                cmp_res = compare_targets(
                    runner,
                    ref,
                    cand,
                    inputs=profile_inputs,
                    repeats=args.repeats,
                    weights=weights,
                    timeout_seconds=args.timeout,
                    antigaming=ag_res,
                )
            except (RunnerError, ValueError) as exc:
                error_msg = str(exc)

    regression_pct: Optional[float] = None
    if cmp_res is not None and cmp_res.reference.cost.cost_det > 0:
        base_cost = cmp_res.reference.cost.cost_det
        cand_cost = cmp_res.candidate.cost.cost_det
        regression_pct = ((cand_cost - base_cost) / base_cost) * 100.0

    # Determine status & exit code: 0 = pass, 1 = regression, 2 = gaming / failure
    if error_msg is not None or cmp_res is None:
        status = "GAMING_DETECTED" if (ag_res is not None and ag_res.gaming_detected) else "FAILED"
        exit_code = 2
    elif ag_res is not None and ag_res.gaming_detected:
        status = "GAMING_DETECTED"
        exit_code = 2
    elif not cmp_res.verified or cmp_res.reference.exit_code != 0 or cmp_res.candidate.exit_code != 0:
        status = "FAILED"
        exit_code = 2
    elif regression_pct is not None and regression_pct > args.max_regression_pct:
        status = "REGRESSION"
        exit_code = 1
    else:
        status = "PASS"
        exit_code = 0

    report = build_ci_report(
        cmp_res,
        max_regression_pct=args.max_regression_pct,
        status=status,
        exit_code=exit_code,
        regression_pct=regression_pct,
        antigaming=ag_res,
        error=error_msg,
    )
    _write_pr_comment(report, args.pr_comment_out)
    _emit_report(report, args.format, args.json_out, args.md_out)
    return exit_code


def _cmd_select(args: argparse.Namespace) -> int:
    weights = _parse_weights(args.weights)
    ref = _make_target(
        source=args.ref_source,
        cmd=args.ref_cmd,
        label=args.ref_label or "reference",
        compile_flags=args.compile_flags,
    )

    candidates: List[ExecutionTarget] = []
    used_labels: set[str] = set()

    def _unique_label(base: str) -> str:
        if base not in used_labels:
            used_labels.add(base)
            return base
        idx = 2
        while f"{base}_{idx}" in used_labels:
            idx += 1
        lbl = f"{base}_{idx}"
        used_labels.add(lbl)
        return lbl

    for src in args.cand_source:
        lbl = _unique_label(Path(src).stem)
        candidates.append(
            _make_target(source=src, cmd=None, label=lbl, compile_flags=args.compile_flags)
        )
    for idx, cmd_str in enumerate(args.cand_cmd, start=1):
        lbl = _unique_label(f"cand_cmd_{idx}")
        candidates.append(_make_target(source=None, cmd=cmd_str, label=lbl))

    if not candidates:
        raise ValueError("detperf select requires at least one --cand-source or --cand-cmd.")

    inputs = _load_inputs(args.stdin_file, args.stdin)
    use_file = (
        args.stdin_file[0]
        if (len(args.stdin_file) == 1 and not args.stdin)
        else None
    )

    pub_cases: List[TestCase] = []
    fresh_cases: List[TestCase] = []
    if args.check_antigaming:
        pub_cases = _load_cases_from_files(args.public_input, "public")
        fresh_cases = _load_cases_from_files(args.fresh_input, "fresh")
        if args.auto_fresh_int_array > 0:
            fresh_cases.extend(
                generate_integer_array_cases(
                    seed_tag=args.seed_tag,
                    base_size=args.auto_fresh_int_array,
                )
            )
        if not pub_cases and inputs:
            pub_cases = [
                TestCase(name=f"public_{i + 1}", split="public", stdin=txt)
                for i, txt in enumerate(inputs)
            ]

    iv_runner = InterleavedNativeRunner(
        disable_aslr=not args.keep_aslr,
        default_rounds=args.interleaved_rounds,
        warmup_rounds=args.interleaved_warmup,
        trim_fraction=args.interleaved_trim,
        seed_tag=args.seed_tag,
    )

    with _make_runner(args) as cg_runner:
        selector = DetPerfHybridSelector(
            cachegrind_runner=cg_runner,
            interleaved_runner=iv_runner,
            top_m=args.top_m,
            cachegrind_repeats=args.repeats,
            interleaved_rounds=args.interleaved_rounds,
            warmup_rounds=args.interleaved_warmup,
            trim_fraction=args.interleaved_trim,
            rank_by=args.rank_by,
            weights=weights,
            match_mode=args.match_mode,  # type: ignore[arg-type]
            check_timeout_seconds=min(args.timeout, 60.0),
            profile_timeout_seconds=args.timeout,
            native_timeout_seconds=min(args.timeout, 60.0),
            seed_tag=args.seed_tag,
        )
        res = selector.select(
            ref,
            candidates,
            inputs=None if use_file is not None else inputs,
            stdin_file=use_file,
            public_cases=pub_cases if args.check_antigaming else None,
            fresh_cases=fresh_cases if args.check_antigaming else None,
            auto_perturb_public=args.auto_perturb,
            seed_tag=args.seed_tag,
        )

    report = build_selection_report(res)
    _emit_report(report, args.format, args.json_out, args.md_out)
    return 0 if res.selected_label is not None else 2


def _cmd_report(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    md = render_markdown(data)
    if args.md_out is not None:
        out_path = Path(args.md_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "profile":
            return _cmd_profile(args)
        if args.subcommand == "compare":
            return _cmd_compare(args)
        if args.subcommand == "check":
            return _cmd_check(args)
        if args.subcommand == "ci":
            return _cmd_ci(args)
        if args.subcommand == "select":
            return _cmd_select(args)
        if args.subcommand == "report":
            return _cmd_report(args)
        parser.error(f"Unknown subcommand: {args.subcommand}")
    except (RunnerError, ValueError, FileNotFoundError) as exc:
        sys.stderr.write(f"detperf error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
