"""Deterministic Cachegrind counter parsing and Cost_det microarchitectural model.

Implements the frozen DetPerf composite microarchitectural cycle proxy:

    Cost_det(p) = Ir
                + 10  * (D1mr + D1mw)
                + 100 * (DLmr + DLmw)
                + 15  * (Bcm + Bim)

where counts are collected by ``valgrind --tool=cachegrind --branch-sim=yes``.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class CostWeights:
    """Microarchitectural latency weights for Cost_det.

    Defaults are the frozen textbook modern-CPU cycle penalties from the
    DetPerf specification: Ir=1, D1 miss=10, LL miss=100, branch mispredict=15.
    """

    ir: float = 1.0
    d1_miss: float = 10.0
    ll_miss: float = 100.0
    branch_mispred: float = 15.0

    def __post_init__(self) -> None:
        for name in ("ir", "d1_miss", "ll_miss", "branch_mispred"):
            val = getattr(self, name)
            if val < 0 or not math.isfinite(val):
                raise ValueError(f"Weight '{name}' must be a finite non-negative number, got {val!r}")

    def to_dict(self) -> Dict[str, float]:
        return {
            "Ir": float(self.ir),
            "D1_miss": float(self.d1_miss),
            "LL_miss": float(self.ll_miss),
            "Branch_mispred": float(self.branch_mispred),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CostWeights":
        return cls(
            ir=float(data.get("Ir", data.get("ir", 1.0))),
            d1_miss=float(data.get("D1_miss", data.get("d1_miss", 10.0))),
            ll_miss=float(data.get("LL_miss", data.get("ll_miss", 100.0))),
            branch_mispred=float(data.get("Branch_mispred", data.get("branch_mispred", 15.0))),
        )


DEFAULT_WEIGHTS = CostWeights()


@dataclass(frozen=True)
class CostBreakdown:
    """Composite Cost_det and ablation variants for a Cachegrind run."""

    ir: float
    ir_d1: float
    ir_d1_ll: float
    cost_det: float
    weights: CostWeights = DEFAULT_WEIGHTS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Ir": self.ir,
            "Ir_D1": self.ir_d1,
            "Ir_D1_LL": self.ir_d1_ll,
            "Cost_det": self.cost_det,
            "weights": self.weights.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CostBreakdown":
        weights_raw = data.get("weights")
        weights = CostWeights.from_dict(weights_raw) if isinstance(weights_raw, Mapping) else DEFAULT_WEIGHTS
        return cls(
            ir=float(data["Ir"]),
            ir_d1=float(data["Ir_D1"]),
            ir_d1_ll=float(data["Ir_D1_LL"]),
            cost_det=float(data["Cost_det"]),
            weights=weights,
        )


@dataclass(frozen=True)
class CachegrindCounters:
    """Structured event counters extracted from a Cachegrind output file."""

    Ir: int = 0
    I1mr: int = 0
    ILmr: int = 0
    Dr: int = 0
    D1mr: int = 0
    DLmr: int = 0
    Dw: int = 0
    D1mw: int = 0
    DLmw: int = 0
    Bc: int = 0
    Bcm: int = 0
    Bi: int = 0
    Bim: int = 0
    raw_events: Dict[str, int] = field(default_factory=dict)

    @property
    def d1_misses(self) -> int:
        return self.D1mr + self.D1mw

    @property
    def ll_misses(self) -> int:
        return self.DLmr + self.DLmw

    @property
    def data_refs(self) -> int:
        return self.Dr + self.Dw

    @property
    def branches(self) -> int:
        return self.Bc + self.Bi

    @property
    def branch_mispreds(self) -> int:
        return self.Bcm + self.Bim

    @property
    def d1_miss_rate(self) -> float:
        return (self.d1_misses / self.data_refs) if self.data_refs > 0 else 0.0

    @property
    def ll_miss_rate(self) -> float:
        return (self.ll_misses / self.data_refs) if self.data_refs > 0 else 0.0

    @property
    def branch_mispred_rate(self) -> float:
        return (self.branch_mispreds / self.branches) if self.branches > 0 else 0.0

    def compute_cost(self, weights: CostWeights = DEFAULT_WEIGHTS) -> CostBreakdown:
        """Compute Cost_det and ablation variants using the provided weights."""
        ir_term = weights.ir * float(self.Ir)
        d1_term = weights.d1_miss * float(self.d1_misses)
        ll_term = weights.ll_miss * float(self.ll_misses)
        br_term = weights.branch_mispred * float(self.branch_mispreds)
        return CostBreakdown(
            ir=ir_term,
            ir_d1=ir_term + d1_term,
            ir_d1_ll=ir_term + d1_term + ll_term,
            cost_det=ir_term + d1_term + ll_term + br_term,
            weights=weights,
        )

    def __add__(self, other: "CachegrindCounters") -> "CachegrindCounters":
        if not isinstance(other, CachegrindCounters):
            return NotImplemented
        merged_raw = dict(self.raw_events)
        for key, val in other.raw_events.items():
            merged_raw[key] = merged_raw.get(key, 0) + int(val)
        return CachegrindCounters(
            Ir=self.Ir + other.Ir,
            I1mr=self.I1mr + other.I1mr,
            ILmr=self.ILmr + other.ILmr,
            Dr=self.Dr + other.Dr,
            D1mr=self.D1mr + other.D1mr,
            DLmr=self.DLmr + other.DLmr,
            Dw=self.Dw + other.Dw,
            D1mw=self.D1mw + other.D1mw,
            DLmw=self.DLmw + other.DLmw,
            Bc=self.Bc + other.Bc,
            Bcm=self.Bcm + other.Bcm,
            Bi=self.Bi + other.Bi,
            Bim=self.Bim + other.Bim,
            raw_events=merged_raw,
        )

    @classmethod
    def from_event_map(cls, events: Mapping[str, int]) -> "CachegrindCounters":
        raw = {str(k): int(v) for k, v in events.items()}
        return cls(
            Ir=raw.get("Ir", 0),
            I1mr=raw.get("I1mr", 0),
            ILmr=raw.get("ILmr", 0),
            Dr=raw.get("Dr", 0),
            D1mr=raw.get("D1mr", 0),
            DLmr=raw.get("DLmr", 0),
            Dw=raw.get("Dw", 0),
            D1mw=raw.get("D1mw", 0),
            DLmw=raw.get("DLmw", 0),
            Bc=raw.get("Bc", 0),
            Bcm=raw.get("Bcm", 0),
            Bi=raw.get("Bi", 0),
            Bim=raw.get("Bim", 0),
            raw_events=raw,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Ir": self.Ir,
            "I1mr": self.I1mr,
            "ILmr": self.ILmr,
            "Dr": self.Dr,
            "D1mr": self.D1mr,
            "DLmr": self.DLmr,
            "Dw": self.Dw,
            "D1mw": self.D1mw,
            "DLmw": self.DLmw,
            "Bc": self.Bc,
            "Bcm": self.Bcm,
            "Bi": self.Bi,
            "Bim": self.Bim,
            "D1_misses": self.d1_misses,
            "LL_misses": self.ll_misses,
            "Branch_mispreds": self.branch_mispreds,
            "d1_miss_rate": round(self.d1_miss_rate, 6),
            "ll_miss_rate": round(self.ll_miss_rate, 6),
            "branch_mispred_rate": round(self.branch_mispred_rate, 6),
        }


def sum_counters(items: Iterable[CachegrindCounters]) -> CachegrindCounters:
    """Sum an iterable of CachegrindCounters into a single aggregate counter set."""
    total = CachegrindCounters()
    for item in items:
        total = total + item
    return total


@dataclass(frozen=True)
class HotspotEntry:
    """A single top hotspot extracted from ``cg_annotate`` output."""

    ir: int
    ir_pct: float
    location: str
    symbol: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_cachegrind_text(text: str) -> CachegrindCounters:
    """Parse ``events:`` and ``summary:`` lines from Cachegrind output text."""
    events: Optional[List[str]] = None
    summary: Optional[List[int]] = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("events:"):
            events = line.split(":", 1)[1].strip().split()
        elif line.startswith("summary:"):
            tokens = line.split(":", 1)[1].strip().split()
            try:
                summary = [int(tok.replace(",", "")) for tok in tokens]
            except ValueError as exc:
                raise ValueError(f"Malformed Cachegrind summary line: {raw_line!r}") from exc

    if not events or summary is None:
        raise ValueError("Cachegrind output missing 'events:' or 'summary:' line")
    if len(events) != len(summary):
        raise ValueError(
            f"Cachegrind events/summary length mismatch: {len(events)} events vs {len(summary)} values"
        )

    return CachegrindCounters.from_event_map(dict(zip(events, summary)))


def parse_cachegrind_file(path: Path | str) -> CachegrindCounters:
    """Read and parse a Cachegrind output file from disk."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_cachegrind_text(text)


_HOTSPOT_RE = re.compile(
    r"^\s*(?P<ir>[\d,]+)\s*\(\s*(?P<pct>[\d.]+)%\)\s+(?P<rest>.+?)\s*$"
)


def parse_cg_annotate(text: str, top_k: int = 10) -> List[HotspotEntry]:
    """Parse top function/file hotspots from ``cg_annotate`` output."""
    entries: List[HotspotEntry] = []
    in_table = False

    for line in text.splitlines():
        if "PROGRAM TOTALS" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if not line.strip():
            if entries:
                break
            continue
        if line.strip().startswith("-"):
            continue
        match = _HOTSPOT_RE.match(line)
        if not match:
            continue
        ir = int(match.group("ir").replace(",", ""))
        pct = float(match.group("pct"))
        rest = match.group("rest")
        # Strip trailing binary tag like `[/tmp/a.out]` when present
        rest_clean = re.sub(r"\s+\[[^\]]+\]\s*$", "", rest).strip()
        if ":" in rest_clean:
            loc, sym = rest_clean.split(":", 1)
        else:
            loc, sym = "", rest_clean
        entries.append(HotspotEntry(ir=ir, ir_pct=pct, location=loc.strip(), symbol=sym.strip()))
        if len(entries) >= top_k:
            break

    return entries


def cv_pct(values: Sequence[float]) -> float:
    """Sample coefficient of variation expressed as a percentage."""
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    if mean == 0:
        return 0.0
    return 100.0 * statistics.stdev(values) / mean


def max_min_ratio(values: Sequence[float]) -> float:
    """Ratio of maximum to minimum observation (1.0 when perfectly constant)."""
    if not values:
        return 1.0
    lo = min(values)
    hi = max(values)
    if lo <= 0:
        return 1.0 if hi == lo else float("inf")
    return float(hi / lo)


def geomean(values: Sequence[float]) -> float:
    """Geometric mean of positive numeric values."""
    if not values:
        raise ValueError("geomean requires at least one value")
    return float(math.exp(sum(math.log(max(float(v), 1e-12)) for v in values) / len(values)))


def speedup_ratio(reference_cost: float, candidate_cost: float) -> float:
    """Compute reference / candidate speedup ratio safely."""
    if candidate_cost <= 0:
        raise ValueError(f"Candidate cost must be positive, got {candidate_cost}")
    return float(reference_cost) / float(candidate_cost)
