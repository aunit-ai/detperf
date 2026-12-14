"""Tests for LocalCachegrindRunner and ExecutionTarget."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from detperf.runner import (
    ExecutionTarget,
    LocalCachegrindRunner,
    RunnerError,
    compare_targets,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _write_fake_valgrind(tmp_path: Path, *, ir: int = 500_000, bcm: int = 2000) -> tuple[Path, Path]:
    """Create executable mock valgrind and cg_annotate shims that also run the target command."""
    vg_path = tmp_path / "fake_valgrind"
    vg_script = f"""#!{sys.executable}
import pathlib, subprocess, sys

cg_file = None
target_cmd = []
for i, arg in enumerate(sys.argv[1:], start=1):
    if arg.startswith("--cachegrind-out-file="):
        cg_file = pathlib.Path(arg.split("=", 1)[1])
    elif arg.startswith("--"):
        continue
    else:
        target_cmd = sys.argv[i:]
        break

proc = subprocess.run(target_cmd, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
if cg_file is not None:
    # Vary counters deterministically by target binary name if 'opt' in command
    joined = " ".join(target_cmd)
    scale = 2 if "ref" in joined else 1
    cg_file.write_text(
        "events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw Bc Bcm Bi Bim\\n"
        f"summary: {{{ir} * scale}} 10 2 200000 {{400 * scale}} {{50 * scale}} "
        f"50000 {{100 * scale}} {{20 * scale}} 50000 {{{bcm} * scale}} 100 {{10 * scale}}\\n",
        encoding="utf-8",
    )
sys.exit(proc.returncode)
"""
    vg_path.write_text(vg_script, encoding="utf-8")
    vg_path.chmod(vg_path.stat().st_mode | stat.S_IEXEC)

    ann_path = tmp_path / "fake_cg_annotate"
    ann_script = f"""#!{sys.executable}
print("1,000,000 (100.0%)  PROGRAM TOTALS")
print("  800,000 (80.00%)  kernel.cpp:hot_loop [/tmp/bin]")
"""
    ann_path.write_text(ann_script, encoding="utf-8")
    ann_path.chmod(ann_path.stat().st_mode | stat.S_IEXEC)
    return vg_path, ann_path


def test_execution_target_validation() -> None:
    with pytest.raises(ValueError):
        ExecutionTarget(label="empty")
    with pytest.raises(ValueError):
        ExecutionTarget(label="both", command=["echo"], source_code="int main(){}")


def test_local_run_plain_compiles_and_executes_cpp() -> None:
    runner = LocalCachegrindRunner()
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt")
    public_in = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")

    r_ref = runner.run_plain(ref, stdin_text=public_in)
    r_opt = runner.run_plain(opt, stdin_text=public_in)
    assert r_ref.exit_code == 0
    assert r_opt.exit_code == 0
    assert r_ref.stdout.strip() == "196000"
    assert r_opt.stdout.strip() == "196000"


def test_local_run_plain_compile_error_and_timeout() -> None:
    runner = LocalCachegrindRunner()
    broken = ExecutionTarget.from_cpp_code("int main( { broken syntax", label="broken")
    res = runner.run_plain(broken)
    assert res.exit_code != 0
    assert res.compile_error is not None

    slow = ExecutionTarget.from_command([sys.executable, "-c", "import time; time.sleep(2)"], label="slow")
    res_to = runner.run_plain(slow, timeout_seconds=0.1)
    assert res_to.timed_out is True
    assert res_to.exit_code == 124


def test_local_profile_and_compare_with_valgrind_shim(tmp_path: Path) -> None:
    vg_path, ann_path = _write_fake_valgrind(tmp_path)
    runner = LocalCachegrindRunner(
        valgrind_bin=str(vg_path),
        cg_annotate_bin=str(ann_path),
        disable_aslr=False,
    )
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt")
    public_in = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")

    cmp_res = compare_targets(
        runner,
        ref,
        opt,
        inputs=[public_in, public_in],
        repeats=3,
        collect_hotspots=True,
    )
    assert cmp_res.reference.is_deterministic
    assert cmp_res.candidate.is_deterministic
    assert cmp_res.reference.cost_det_cv_pct == 0.0
    assert cmp_res.candidate.cost_det_cv_pct == 0.0
    assert cmp_res.reference.num_inputs == 2
    assert cmp_res.reference.hotspots[0].symbol == "hot_loop"
    assert cmp_res.speedup_cost_det == pytest.approx(2.0)
    assert cmp_res.speedup_ir == pytest.approx(2.0)


def test_local_runner_missing_valgrind_gives_clear_error() -> None:
    runner = LocalCachegrindRunner(valgrind_bin="definitely_nonexistent_valgrind_binary_xyz")
    target = ExecutionTarget.from_command([sys.executable, "-c", "print(1)"], label="py")
    with pytest.raises(RunnerError, match="not found on local host"):
        runner.profile(target, repeats=1)
