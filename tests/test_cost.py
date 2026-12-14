"""Unit tests for Cachegrind parsing and Cost_det microarchitectural cost modeling."""

from __future__ import annotations

from pathlib import Path

import pytest

from detperf.cost import (
    DEFAULT_WEIGHTS,
    CachegrindCounters,
    CostWeights,
    cv_pct,
    geomean,
    max_min_ratio,
    parse_cachegrind_file,
    parse_cachegrind_text,
    parse_cg_annotate,
    speedup_ratio,
    sum_counters,
)

SAMPLE_CG_OUTPUT = """\
# callgrind format
desc: I1 cache: 32768 B, 64 B, 8-way associative
desc: D1 cache: 32768 B, 64 B, 8-way associative
desc: LL cache: 8388608 B, 64 B, 16-way associative
cmd: ./branch_filter_ref
events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw Bc Bcm Bi Bim
fl=branch_filter_ref.cpp
fn=main
10 1000 1 1 500 10 2 200 5 1 100 25 4 1
summary: 1000000 50 10 400000 1200 300 150000 800 200 90000 4500 1000 500
"""

SAMPLE_ANNOTATE_OUTPUT = """\
--------------------------------------------------------------------------------
Ir
--------------------------------------------------------------------------------
1,250,000 (100.0%)  PROGRAM TOTALS

--------------------------------------------------------------------------------
Ir                  file:function
--------------------------------------------------------------------------------
  900,000 (72.00%)  branch_filter_ref.cpp:main [/tmp/ref_bin]
  250,000 (20.00%)  /usr/lib/libstdc++.so.6:std::istream::operator>>(long&)
   50,000 ( 4.00%)  ???:_start
"""


def test_default_weights_match_spec() -> None:
    assert DEFAULT_WEIGHTS.ir == 1.0
    assert DEFAULT_WEIGHTS.d1_miss == 10.0
    assert DEFAULT_WEIGHTS.ll_miss == 100.0
    assert DEFAULT_WEIGHTS.branch_mispred == 15.0
    roundtrip = CostWeights.from_dict(DEFAULT_WEIGHTS.to_dict())
    assert roundtrip == DEFAULT_WEIGHTS


def test_invalid_weights_rejected() -> None:
    with pytest.raises(ValueError):
        CostWeights(ir=-1.0)
    with pytest.raises(ValueError):
        CostWeights(ll_miss=float("nan"))


def test_parse_cachegrind_and_cost_det_exact() -> None:
    counters = parse_cachegrind_text(SAMPLE_CG_OUTPUT)
    assert counters.Ir == 1_000_000
    assert counters.d1_misses == 1200 + 800
    assert counters.ll_misses == 300 + 200
    assert counters.branch_mispreds == 4500 + 500
    assert counters.d1_miss_rate == pytest.approx(2000 / 550_000)
    assert counters.branch_mispred_rate == pytest.approx(5000 / 91_000)

    bd = counters.compute_cost()
    assert bd.ir == 1_000_000.0
    assert bd.ir_d1 == 1_000_000.0 + 10.0 * 2000.0
    assert bd.ir_d1_ll == 1_000_000.0 + 10.0 * 2000.0 + 100.0 * 500.0
    expected_cost_det = 1_000_000.0 + 20_000.0 + 50_000.0 + 15.0 * 5000.0
    assert bd.cost_det == expected_cost_det

    # Sensitivity ablation with custom weights
    custom = CostWeights(ir=1.0, d1_miss=20.0, ll_miss=200.0, branch_mispred=25.0)
    bd_custom = counters.compute_cost(custom)
    assert bd_custom.cost_det == 1_000_000.0 + 40_000.0 + 100_000.0 + 125_000.0


def test_parse_cachegrind_file_and_sum(tmp_path: Path) -> None:
    p = tmp_path / "cg.out"
    p.write_text(SAMPLE_CG_OUTPUT, encoding="utf-8")
    c1 = parse_cachegrind_file(p)
    c2 = parse_cachegrind_file(p)
    total = sum_counters([c1, c2])
    assert total.Ir == 2 * c1.Ir
    assert total.d1_misses == 2 * c1.d1_misses
    assert total.ll_misses == 2 * c1.ll_misses
    assert total.branch_mispreds == 2 * c1.branch_mispreds


def test_parse_cachegrind_malformed_errors() -> None:
    with pytest.raises(ValueError, match="missing"):
        parse_cachegrind_text("events: Ir Dr\n")
    with pytest.raises(ValueError, match="mismatch"):
        parse_cachegrind_text("events: Ir Dr\nsummary: 100\n")
    with pytest.raises(ValueError, match="Malformed"):
        parse_cachegrind_text("events: Ir\nsummary: not_an_int\n")


def test_parse_cg_annotate_hotspots() -> None:
    hotspots = parse_cg_annotate(SAMPLE_ANNOTATE_OUTPUT, top_k=2)
    assert len(hotspots) == 2
    assert hotspots[0].ir == 900_000
    assert hotspots[0].ir_pct == pytest.approx(72.0)
    assert hotspots[0].location == "branch_filter_ref.cpp"
    assert hotspots[0].symbol == "main"
    assert hotspots[1].ir == 250_000


def test_stats_helpers() -> None:
    assert cv_pct([100.0, 100.0, 100.0]) == 0.0
    assert cv_pct([42.0]) == 0.0
    assert max_min_ratio([100.0, 100.0]) == 1.0
    assert max_min_ratio([10.0, 25.0]) == pytest.approx(2.5)
    assert geomean([1.0, 4.0]) == pytest.approx(2.0)
    assert speedup_ratio(300.0, 100.0) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        speedup_ratio(100.0, 0.0)
