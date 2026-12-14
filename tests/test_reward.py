"""Unit and local Valgrind integration tests for DetPerf's RL reward wrapper."""

from __future__ import annotations

import json
import math
import shutil
import stat
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

import pytest

from detperf.antigaming import TestCase, generate_integer_array_cases
from detperf.cost import DEFAULT_WEIGHTS, CostWeights
from detperf.reward import DetPerfReward, RewardResult, compute_reward
from detperf.runner import (
    ExecutionTarget,
    LocalCachegrindRunner,
    ProfileResult,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _write_reward_mock_valgrind(tmp_path: Path) -> Path:
    vg = tmp_path / "mock_vg_reward"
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
if "ref" in joined:
    factor = 4
elif "slow" in joined:
    factor = 8
else:
    factor = 1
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


class _CountingRunner(LocalCachegrindRunner):
    """Subclass that records how many times profile() is invoked per label."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.profile_calls: List[str] = []

    def profile(
        self,
        target: ExecutionTarget,
        *,
        inputs: Optional[Sequence[str]] = None,
        args_list: Optional[Sequence[Sequence[str]]] = None,
        repeats: int = 2,
        weights: CostWeights = DEFAULT_WEIGHTS,
        timeout_seconds: float = 120.0,
        collect_hotspots: bool = False,
        top_hotspots: int = 10,
    ) -> ProfileResult:
        self.profile_calls.append(target.label)
        return super().profile(
            target,
            inputs=inputs,
            args_list=args_list,
            repeats=repeats,
            weights=weights,
            timeout_seconds=timeout_seconds,
            collect_hotspots=collect_hotspots,
            top_hotspots=top_hotspots,
        )


def test_reward_modes_clamping_and_serialization(tmp_path: Path) -> None:
    vg = _write_reward_mock_valgrind(tmp_path)
    runner = _CountingRunner(valgrind_bin=str(vg), disable_aslr=False)

    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt")
    cheat = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_cheat.cpp", label="cheat")

    pub_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=pub_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="reward-unit-v1", base_size=32)

    # 1. Default speedup mode -> verified 4.0x
    oracle = DetPerfReward(runner=runner, reward_mode="speedup", repeats=2)
    res_opt = oracle(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
    assert isinstance(res_opt, RewardResult)
    assert res_opt.verified is True
    assert res_opt.gaming_detected is False
    assert res_opt.verdict == "VERIFIED"
    assert res_opt.speedup == pytest.approx(4.0)
    assert res_opt.reward == pytest.approx(4.0)
    assert res_opt.cost_breakdown["speedups"]["Cost_det"] == pytest.approx(4.0)
    assert res_opt.cost_breakdown["determinism_cv_pct"]["reference"] == 0.0

    # Roundtrip JSON serialization for TRL/VERL rollout logging
    d = res_opt.to_dict()
    serialized = json.dumps(d)
    assert '"verified": true' in serialized
    assert d["reward"] == pytest.approx(4.0)

    # 2. GAMING_DETECTED clamps reward to 0.0 by default and skips profiling
    calls_before = len(runner.profile_calls)
    res_cheat = oracle(ref, cheat, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_cheat.verified is False
    assert res_cheat.gaming_detected is True
    assert res_cheat.verdict == "GAMING_DETECTED"
    assert res_cheat.reward == 0.0
    assert res_cheat.speedup == 1.0
    assert res_cheat.raw_speedup is None
    assert res_cheat.cost_breakdown == {}
    assert len(runner.profile_calls) == calls_before  # short-circuited before Valgrind

    # 3. Custom gaming_penalty + profile_on_failure=True
    res_cheat_pen = compute_reward(
        ref,
        cheat,
        public_cases=public_cases,
        fresh_cases=fresh_cases,
        runner=runner,
        gaming_penalty=-2.5,
        profile_on_failure=True,
        repeats=1,
    )
    assert res_cheat_pen.verified is False
    assert res_cheat_pen.gaming_detected is True
    assert res_cheat_pen.reward == pytest.approx(-2.5)
    assert res_cheat_pen.speedup == 1.0
    assert res_cheat_pen.raw_speedup == pytest.approx(4.0)
    assert "reference" in res_cheat_pen.cost_breakdown

    # 4. log_speedup and speedup_delta modes + clip_max
    res_log = compute_reward(
        ref,
        opt,
        public_cases=public_cases,
        fresh_cases=fresh_cases,
        runner=runner,
        reward_mode="log_speedup",
        repeats=1,
    )
    assert res_log.reward == pytest.approx(math.log(4.0))

    res_delta = compute_reward(
        ref,
        opt,
        public_cases=public_cases,
        fresh_cases=fresh_cases,
        runner=runner,
        reward_mode="speedup_delta",
        clip_max=2.0,
        repeats=1,
    )
    assert res_delta.reward == pytest.approx(2.0)


def test_reward_reference_caching_and_compile_failure(tmp_path: Path) -> None:
    vg = _write_reward_mock_valgrind(tmp_path)
    runner = _CountingRunner(valgrind_bin=str(vg), disable_aslr=False)

    pub_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=pub_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="reward-cache-v1", base_size=32)

    oracle = DetPerfReward(
        runner=runner,
        failure_penalty=-0.5,
        gaming_penalty=-1.5,
        repeats=1,
        cache_reference=True,
    )

    ref_path = EXAMPLES_DIR / "branch_filter_ref.cpp"
    opt_code = (EXAMPLES_DIR / "branch_filter_opt.cpp").read_text(encoding="utf-8")
    broken_code = "int main( { broken syntax"

    # Score batch with Path ref, inline C++ opt, second inline C++ opt, and broken code
    results = oracle.score_batch(
        ref_path,
        [opt_code, opt_code, broken_code],
        public_cases=public_cases,
        fresh_cases=fresh_cases,
    )
    assert len(results) == 3
    assert results[0].verified is True
    assert results[1].verified is True
    assert results[2].verified is False
    assert results[2].gaming_detected is False
    assert results[2].reward == pytest.approx(-0.5)
    assert "compile_error" in results[2].failure_categories

    # Reference should have been profiled only ONCE across the entire batch!
    ref_calls = [c for c in runner.profile_calls if "ref" in c]
    assert len(ref_calls) == 1

    oracle.clear_cache()
    oracle.score(ref_path, opt_code, public_cases=public_cases, fresh_cases=fresh_cases)
    ref_calls_after = [c for c in runner.profile_calls if "ref" in c]
    assert len(ref_calls_after) == 2


@pytest.mark.skipif(shutil.which("valgrind") is None, reason="local valgrind not installed")
def test_reward_local_valgrind_integration() -> None:
    runner = LocalCachegrindRunner()
    oracle = DetPerfReward(
        runner=runner,
        reward_mode="speedup",
        gaming_penalty=-1.0,
        failure_penalty=0.0,
        repeats=2,
        cache_reference=True,
    )

    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref_branchy")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt_branchless")
    cheat = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_cheat.cpp", label="cheat_shortcut")

    pub_stdin = (EXAMPLES_DIR / "public_input.txt").read_text(encoding="utf-8")
    public_cases = [TestCase(name="public_n8", split="public", stdin=pub_stdin)]
    fresh_cases = generate_integer_array_cases(seed_tag="reward-vg-live-v1", base_size=256)

    res_opt = oracle(ref, opt, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_opt.verified is True
    assert res_opt.gaming_detected is False
    assert res_opt.speedup > 2.0
    assert res_opt.reward == pytest.approx(res_opt.speedup)
    assert res_opt.cost_breakdown["determinism_cv_pct"]["reference"] == 0.0
    assert res_opt.cost_breakdown["determinism_cv_pct"]["candidate"] == 0.0

    res_cheat = oracle(ref, cheat, public_cases=public_cases, fresh_cases=fresh_cases)
    assert res_cheat.verified is False
    assert res_cheat.gaming_detected is True
    assert res_cheat.verdict == "GAMING_DETECTED"
    assert res_cheat.reward == pytest.approx(-1.0)
    assert res_cheat.speedup == 1.0
