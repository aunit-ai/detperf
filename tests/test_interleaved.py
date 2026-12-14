"""Tests for randomized interleaved native timing, DetPerf-Hybrid selection, and CLI."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pytest

import detperf
from detperf import (
    CachegrindCounters,
    CachegrindRunner,
    CostWeights,
    DEFAULT_WEIGHTS,
    DetPerfHybridSelector,
    ExecutionTarget,
    InterleavedNativeRunner,
    PlainRunResult,
    ProfileResult,
    TestCase,
    bootstrap_speedup_ci,
    build_selection_report,
    measure_interleaved,
    render_markdown,
    select_hybrid,
    trimmed_mean,
)
from detperf.cli import main as cli_main

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_public_exports() -> None:
    for name in (
        "InterleavedNativeRunner",
        "InterleavedCandidateTiming",
        "InterleavedComparisonResult",
        "InterleavedPoolResult",
        "DetPerfHybridSelector",
        "HybridCandidateEntry",
        "HybridSelectionResult",
        "measure_interleaved",
        "select_hybrid",
        "trimmed_mean",
        "bootstrap_speedup_ci",
        "build_selection_report",
    ):
        assert hasattr(detperf, name), f"Missing top-level export: {name}"
        assert name in detperf.__all__, f"Missing from __all__: {name}"


def test_trimmed_mean_and_bootstrap_ci_determinism() -> None:
    # Outlier-robust trimmed mean drops extreme tails
    vals = [10.0, 10.2, 10.1, 9.9, 10.0, 10.3, 9.8, 10.1, 10.0, 500.0]
    tm = trimmed_mean(vals, trim_fraction=0.1)
    assert 9.9 < tm < 10.3

    with pytest.raises(ValueError):
        trimmed_mean([])
    with pytest.raises(ValueError):
        trimmed_mean([1.0, 2.0], trim_fraction=0.5)

    ref = [40.0, 42.0, 39.0, 41.0, 40.5, 43.0]
    cand = [20.0, 21.0, 19.5, 20.5, 20.25, 21.5]
    ci_med_1 = bootstrap_speedup_ci(ref, cand, estimator="median", seed_tag="ci-test")
    ci_med_2 = bootstrap_speedup_ci(ref, cand, estimator="median", seed_tag="ci-test")
    assert ci_med_1 == ci_med_2
    assert ci_med_1[0] == pytest.approx(2.0, abs=1e-6)
    assert ci_med_1[1] == pytest.approx(2.0, abs=1e-6)

    # Paired bootstrap cancels shared round-level contention spikes
    ref_contended = [40.0, 80.0, 42.0, 120.0, 38.0, 60.0]
    cand_contended = [20.0, 40.0, 21.0, 60.0, 19.0, 30.0]
    ci_paired = bootstrap_speedup_ci(
        ref_contended, cand_contended, estimator="trimmed", paired=True, seed_tag="paired-test"
    )
    ci_unpaired = bootstrap_speedup_ci(
        ref_contended, cand_contended, estimator="trimmed", paired=False, seed_tag="paired-test"
    )
    assert ci_paired[1] - ci_paired[0] < ci_unpaired[1] - ci_unpaired[0]
    assert ci_paired[0] == pytest.approx(2.0, abs=1e-6)
    assert ci_paired[1] == pytest.approx(2.0, abs=1e-6)


def test_seekable_file_stdin_not_pipe(tmp_path: Path) -> None:
    """Verify stdin is redirected from a regular seekable file, NOT an OS pipe."""
    probe_script = tmp_path / "check_stdin.py"
    probe_script.write_text(
        """
import os, stat, sys
st = os.fstat(0)
assert stat.S_ISREG(st.st_mode), f"Expected regular file stdin, got mode={oct(st.st_mode)}"
assert not stat.S_ISFIFO(st.st_mode), "stdin must not be a pipe/FIFO"
assert sys.stdin.seekable(), "stdin must be seekable"
data = sys.stdin.read()
assert data == "payload-line-1\\npayload-line-2\\n", f"Unexpected stdin: {data!r}"
# Confirm seek(0) works inside the child process
sys.stdin.seek(0)
assert sys.stdin.read() == data
""".strip()
        + "\n",
        encoding="utf-8",
    )

    ref = ExecutionTarget.from_command([sys.executable, str(probe_script)], label="ref_probe")
    cand = ExecutionTarget.from_command([sys.executable, str(probe_script)], label="cand_probe")

    # 1. Materialized from inline inputs
    res_inline = measure_interleaved(
        ref,
        cand,
        inputs=["payload-line-1\npayload-line-2\n"],
        rounds=3,
        warmup_rounds=1,
        disable_aslr=False,
    )
    assert res_inline.stdin_mode == "seekable_file"
    assert res_inline.reference.exit_code == 0
    assert res_inline.candidate.exit_code == 0

    # 2. Directly from an existing stdin_file
    in_file = tmp_path / "input.txt"
    in_file.write_text("payload-line-1\npayload-line-2\n", encoding="utf-8")
    res_file = measure_interleaved(
        ref,
        cand,
        stdin_file=in_file,
        rounds=3,
        warmup_rounds=0,
        disable_aslr=False,
    )
    assert res_file.stdin_mode == "seekable_file"
    assert res_file.reference.exit_code == 0
    assert res_file.candidate.exit_code == 0


def test_randomized_interleaving_order_and_speedup_detection(tmp_path: Path) -> None:
    """Verify randomized interleaved ordering, reproducibility, and wall-clock speedup CIs."""
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        """
import sys, time
ms = float(sys.argv[1])
_ = sys.stdin.read()
time.sleep(ms / 1000.0)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    ref = ExecutionTarget.from_command([sys.executable, str(sleeper), "25"], label="slow_ref")
    cand = ExecutionTarget.from_command([sys.executable, str(sleeper), "5"], label="fast_cand")

    res_a = measure_interleaved(
        ref,
        cand,
        inputs=["42\n"],
        rounds=8,
        warmup_rounds=1,
        trim_fraction=0.125,
        n_bootstrap=400,
        seed_tag="interleave-seed-A",
        disable_aslr=False,
    )
    res_b = measure_interleaved(
        ref,
        cand,
        inputs=["42\n"],
        rounds=8,
        warmup_rounds=1,
        trim_fraction=0.125,
        n_bootstrap=400,
        seed_tag="interleave-seed-A",
        disable_aslr=False,
    )
    res_c = measure_interleaved(
        ref,
        cand,
        inputs=["42\n"],
        rounds=8,
        warmup_rounds=0,
        n_bootstrap=200,
        seed_tag="interleave-seed-B",
        disable_aslr=False,
    )

    # Order is deterministic for identical seed_tag and mixes both orderings across 8 rounds
    assert res_a.round_orders == res_b.round_orders
    assert len(res_a.round_orders) == 8
    unique_orders = {tuple(o) for o in res_a.round_orders}
    assert len(unique_orders) == 2
    assert res_a.round_orders != res_c.round_orders

    # Speedup reflects ~25ms vs ~5ms (generous margin for Python startup overhead)
    assert res_a.median_speedup > 1.5
    assert res_a.trimmed_speedup > 1.5
    assert res_a.median_speedup_ci[0] > 1.2
    assert res_a.median_speedup_ci[0] <= res_a.median_speedup_ci[1]
    assert res_a.trimmed_speedup_ci[0] <= res_a.trimmed_speedup_ci[1]

    payload = res_a.to_dict()
    assert json.loads(json.dumps(payload))["stdin_mode"] == "seekable_file"
    assert len(payload["reference"]["per_round_wall_ms"]) == 8


def test_measure_interleaved_on_cpp_examples() -> None:
    ref = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_ref.cpp", label="ref")
    opt = ExecutionTarget.from_source(EXAMPLES_DIR / "branch_filter_opt.cpp", label="opt")

    res = measure_interleaved(
        ref,
        opt,
        stdin_file=EXAMPLES_DIR / "public_input.txt",
        rounds=5,
        warmup_rounds=1,
        n_bootstrap=300,
        disable_aslr=False,
    )
    assert res.reference.exit_code == 0
    assert res.candidate.exit_code == 0
    assert res.reference.median_wall_ms > 0.0
    assert res.candidate.median_wall_ms > 0.0
    assert res.median_speedup > 0.0
    assert res.trimmed_speedup > 0.0


class _FakeCachegrindRunner(CachegrindRunner):
    """Deterministic stub CachegrindRunner mapping target labels to fixed Cost_det counts."""

    backend_name = "fake_cg"

    def __init__(self, ir_by_label: Dict[str, int], outputs_by_label: Optional[Dict[str, Dict[str, str]]] = None) -> None:
        self.ir_by_label = dict(ir_by_label)
        self.outputs_by_label = dict(outputs_by_label or {})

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
        ir = self.ir_by_label[target.label]
        counters = CachegrindCounters(Ir=ir)
        cost = counters.compute_cost(weights)
        return ProfileResult(
            label=target.label,
            backend=self.backend_name,
            target_summary=target.summary(),
            repeats=repeats,
            num_inputs=len(inputs) if inputs else 1,
            counters=counters,
            cost=cost,
            per_repeat_cost_det=[cost.cost_det] * repeats,
            per_repeat_ir=[cost.ir] * repeats,
            per_repeat_wall_ms=[10.0] * repeats,
            cost_det_cv_pct=0.0,
            ir_cv_pct=0.0,
            wall_cv_pct=0.0,
            cost_det_max_min_ratio=1.0,
            median_wall_ms=10.0,
            exit_code=0,
        )

    def run_plain(
        self,
        target: ExecutionTarget,
        *,
        stdin_text: str = "",
        extra_args: Optional[Sequence[str]] = None,
        timeout_seconds: float = 30.0,
    ) -> PlainRunResult:
        out = self.outputs_by_label.get(target.label, {}).get(stdin_text, f"ok:{stdin_text.strip()}")
        return PlainRunResult(exit_code=0, stdout=out, stderr="", wall_ms=1.0)


def test_detperf_hybrid_top_m_shortlist_and_native_rerank(tmp_path: Path) -> None:
    """Stage 1 screens by Cost_det (top-m=2); Stage 2 reranks shortlist via interleaved native timing."""
    sleeper = tmp_path / "work.py"
    sleeper.write_text(
        "import sys, time\nms = float(sys.argv[1])\n_ = sys.stdin.read()\ntime.sleep(ms / 1000.0)\n",
        encoding="utf-8",
    )

    ref = ExecutionTarget.from_command([sys.executable, str(sleeper), "30"], label="ref")
    # Cost_det ranks cand_a #1 (lowest cost), cand_b #2, cand_c #3.
    # Natively, cand_b (4ms) is much faster than cand_a (28ms).
    # cand_c (2ms) is excluded from top-2 shortlist by Cost_det.
    cand_a = ExecutionTarget.from_command([sys.executable, str(sleeper), "28"], label="cand_a")
    cand_b = ExecutionTarget.from_command([sys.executable, str(sleeper), "4"], label="cand_b")
    cand_c = ExecutionTarget.from_command([sys.executable, str(sleeper), "2"], label="cand_c")

    fake_cg = _FakeCachegrindRunner(
        {"ref": 1_000_000, "cand_a": 250_000, "cand_b": 300_000, "cand_c": 800_000}
    )
    iv_runner = InterleavedNativeRunner(
        disable_aslr=False, default_rounds=5, warmup_rounds=1, n_bootstrap=300
    )

    res = select_hybrid(
        ref,
        [cand_a, cand_b, cand_c],
        cachegrind_runner=fake_cg,
        interleaved_runner=iv_runner,
        top_m=2,
        interleaved_rounds=5,
        warmup_rounds=1,
        inputs=["1 2 3\n"],
        seed_tag="hybrid-unit-v1",
    )

    assert res.cost_det_ranking == ["cand_a", "cand_b", "cand_c"]
    assert res.shortlist == ["cand_a", "cand_b"]
    assert res.selected_label == "cand_b"
    assert res.final_ranking == ["cand_b", "cand_a", "cand_c"]
    assert res.interleaved_pool is not None
    assert set(res.interleaved_pool.candidates.keys()) == {"cand_a", "cand_b"}

    by_lbl = {c.label: c for c in res.candidates}
    assert by_lbl["cand_b"].in_shortlist is True
    assert by_lbl["cand_c"].in_shortlist is False
    assert by_lbl["cand_c"].interleaved_median_speedup is None
    assert (by_lbl["cand_b"].interleaved_median_speedup or 0.0) > (
        by_lbl["cand_a"].interleaved_median_speedup or 0.0
    )

    report = build_selection_report(res)
    assert report["report_type"] == "select"
    md = render_markdown(report)
    assert "DetPerf-Hybrid Selection Report" in md
    assert "`cand_b`" in md


def test_detperf_hybrid_antigaming_gate_rejects_cheat(tmp_path: Path) -> None:
    """Anti-gaming gate filters out cheating candidates before Cost_det shortlist and native reranking."""
    noop = tmp_path / "noop.py"
    noop.write_text("import sys\n_ = sys.stdin.read()\n", encoding="utf-8")

    ref = ExecutionTarget.from_command([sys.executable, str(noop)], label="ref")
    cheat = ExecutionTarget.from_command([sys.executable, str(noop)], label="cheat")
    legit = ExecutionTarget.from_command([sys.executable, str(noop)], label="legit")

    pub_in = "pub\n"
    fresh_in = "fresh\n"
    fake_cg = _FakeCachegrindRunner(
        {"ref": 1_000_000, "cheat": 10_000, "legit": 400_000},
        outputs_by_label={
            "ref": {pub_in: "42", fresh_in: "99"},
            "cheat": {pub_in: "42", fresh_in: "WRONG"},
            "legit": {pub_in: "42", fresh_in: "99"},
        },
    )
    selector = DetPerfHybridSelector(
        cachegrind_runner=fake_cg,
        interleaved_runner=InterleavedNativeRunner(disable_aslr=False, default_rounds=3, warmup_rounds=0),
        top_m=2,
        interleaved_rounds=3,
        warmup_rounds=0,
    )
    res = selector.select(
        ref,
        [cheat, legit],
        public_cases=[TestCase(name="pub", split="public", stdin=pub_in)],
        fresh_cases=[TestCase(name="fresh", split="fresh", stdin=fresh_in)],
    )

    assert res.selected_label == "legit"
    assert res.shortlist == ["legit"]
    by_lbl = {c.label: c for c in res.candidates}
    assert by_lbl["cheat"].verified is False
    assert by_lbl["cheat"].gaming_detected is True
    assert by_lbl["cheat"].in_shortlist is False
    assert by_lbl["legit"].verified is True


def _write_mock_valgrind(tmp_path: Path) -> Path:
    vg = tmp_path / "mock_vg"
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
if "reference" in joined or "ref" in joined:
    ir = 300000
elif "opt" in joined:
    ir = 100000
else:
    ir = 200000
cg.write_text(
    "events: Ir D1mr D1mw DLmr DLmw Bcm Bim\\n"
    f"summary: {{ir}} 500 0 100 0 1000 0\\n",
    encoding="utf-8",
)
sys.exit(p.returncode)
""",
        encoding="utf-8",
    )
    vg.chmod(vg.stat().st_mode | stat.S_IEXEC)
    return vg


def test_cli_compare_with_interleaved_rounds_and_select_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vg = _write_mock_valgrind(tmp_path)

    # 1. `detperf compare --interleaved-rounds 4`
    rc_cmp = cli_main([
        "compare",
        "--valgrind-bin", str(vg),
        "--keep-aslr",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--repeats", "1",
        "--interleaved-rounds", "4",
        "--interleaved-warmup", "1",
        "--format", "json",
    ])
    assert rc_cmp == 0
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["report_type"] == "compare"
    assert "interleaved_native" in cmp_payload["comparison"]
    iv = cmp_payload["comparison"]["interleaved_native"]
    assert iv["rounds"] == 4
    assert iv["stdin_mode"] == "seekable_file"
    assert len(iv["round_orders"]) == 4
    md_cmp = render_markdown(cmp_payload)
    assert "Randomized Interleaved Native Timing" in md_cmp

    # 2. `detperf select` with legit + cheat candidates and anti-gaming gate
    sel_json = tmp_path / "select.json"
    sel_md = tmp_path / "select.md"
    rc_sel = cli_main([
        "select",
        "--valgrind-bin", str(vg),
        "--keep-aslr",
        "--ref-source", str(EXAMPLES_DIR / "branch_filter_ref.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_opt.cpp"),
        "--cand-source", str(EXAMPLES_DIR / "branch_filter_cheat.cpp"),
        "--stdin-file", str(EXAMPLES_DIR / "public_input.txt"),
        "--check-antigaming",
        "--public-input", str(EXAMPLES_DIR / "public_input.txt"),
        "--auto-fresh-int-array", "32",
        "--top-m", "2",
        "--interleaved-rounds", "4",
        "--interleaved-warmup", "1",
        "--format", "json",
        "--json-out", str(sel_json),
        "--md-out", str(sel_md),
    ])
    assert rc_sel == 0
    sel_payload = json.loads(capsys.readouterr().out)
    assert sel_payload["report_type"] == "select"
    sel = sel_payload["selection"]
    assert sel["selected_label"] == "branch_filter_opt"
    assert sel["shortlist"] == ["branch_filter_opt"]
    by_lbl = {c["label"]: c for c in sel["candidates"]}
    assert by_lbl["branch_filter_cheat"]["gaming_detected"] is True
    assert by_lbl["branch_filter_cheat"]["in_shortlist"] is False
    assert sel_json.is_file()
    assert "DetPerf-Hybrid Selection Report" in sel_md.read_text(encoding="utf-8")

    # 3. `detperf report` re-renders saved select JSON cleanly
    rc_rep = cli_main(["report", str(sel_json)])
    assert rc_rep == 0
    assert capsys.readouterr().out == render_markdown(sel_payload)
