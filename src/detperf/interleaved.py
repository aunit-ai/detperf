"""Randomized interleaved native timing and DetPerf-Hybrid top-m candidate selection.

Implements the practical Study 5 methodology from DetPerf:
  1. ``InterleavedNativeRunner`` / ``measure_interleaved``: executes compiled
     baseline and candidate targets in randomized interleaved rounds with stdin
     redirected from a seekable regular file (avoiding OS pipe-chunking variance)
     and computes median / trimmed-mean wall-clock speedups with SHA-256-seeded
     bootstrap confidence intervals.
  2. ``DetPerfHybridSelector`` / ``select_hybrid``: two-stage DetPerf-Hybrid
     selector that screens (and optionally anti-gaming gates) candidates via
     deterministic ``Cost_det``, retains the top-m shortlist, and reranks the
     shortlist using randomized interleaved native timing regardless of score gap.
"""

from __future__ import annotations

import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from detperf.antigaming import (
    DifferentialChecker,
    DifferentialCheckResult,
    MatchMode,
    TestCase,
    sha256_seed,
)
from detperf.cost import DEFAULT_WEIGHTS, CostWeights, cv_pct, speedup_ratio
from detperf.runner import (
    CachegrindRunner,
    ExecutionTarget,
    LocalCachegrindRunner,
    ProfileResult,
    RunnerError,
)

RankMetric = Literal["median", "trimmed"]


def trimmed_mean(values: Sequence[float], trim_fraction: float = 0.1) -> float:
    """Compute a two-sided trimmed mean, dropping ``floor(n * trim_fraction)`` from each tail."""
    if not values:
        raise ValueError("trimmed_mean requires at least one value")
    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError(f"trim_fraction must be in [0.0, 0.5), got {trim_fraction!r}")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    k = int(math.floor(n * trim_fraction))
    if k > 0 and 2 * k < n:
        ordered = ordered[k : n - k]
    return float(statistics.mean(ordered))


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on a pre-sorted non-empty sequence (q in [0, 1])."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _location(values: Sequence[float], estimator: RankMetric, trim_fraction: float) -> float:
    if estimator == "median":
        return float(statistics.median(values))
    if estimator == "trimmed":
        return trimmed_mean(values, trim_fraction=trim_fraction)
    raise ValueError(f"Unsupported estimator: {estimator!r}")


def bootstrap_speedup_ci(
    ref_samples: Sequence[float],
    cand_samples: Sequence[float],
    *,
    estimator: RankMetric = "median",
    trim_fraction: float = 0.1,
    ci_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed_tag: str = "detperf-interleaved-ci-v1",
    paired: bool = True,
) -> Tuple[float, float]:
    """Compute a deterministic SHA-256-seeded bootstrap CI for ``loc(ref) / loc(cand)``.

    When ``paired=True`` and ``len(ref_samples) == len(cand_samples)``, resamples
    interleaved round indices jointly so shared round-level contention cancels out.
    """
    if not ref_samples or not cand_samples:
        raise ValueError("ref_samples and cand_samples must be non-empty")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level!r}")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap!r}")

    ref_vals = [float(x) for x in ref_samples]
    cand_vals = [float(x) for x in cand_samples]
    point = speedup_ratio(
        _location(ref_vals, estimator, trim_fraction),
        max(_location(cand_vals, estimator, trim_fraction), 1e-12),
    )
    if len(ref_vals) == 1 and len(cand_vals) == 1:
        return (point, point)

    _, seed_int = sha256_seed(f"{seed_tag}:{estimator}:{len(ref_vals)}:{len(cand_vals)}")
    rng = random.Random(seed_int)

    ratios: List[float] = []
    use_paired = paired and len(ref_vals) == len(cand_vals)
    n_ref = len(ref_vals)
    n_cand = len(cand_vals)

    for _ in range(n_bootstrap):
        if use_paired:
            idxs = [rng.randrange(n_ref) for _ in range(n_ref)]
            r_draw = [ref_vals[i] for i in idxs]
            c_draw = [cand_vals[i] for i in idxs]
        else:
            r_draw = [ref_vals[rng.randrange(n_ref)] for _ in range(n_ref)]
            c_draw = [cand_vals[rng.randrange(n_cand)] for _ in range(n_cand)]
        r_loc = _location(r_draw, estimator, trim_fraction)
        c_loc = _location(c_draw, estimator, trim_fraction)
        if c_loc > 0:
            ratios.append(r_loc / c_loc)

    if not ratios:
        return (point, point)
    ratios.sort()
    alpha = (1.0 - ci_level) / 2.0
    return (_percentile(ratios, alpha), _percentile(ratios, 1.0 - alpha))


@dataclass(frozen=True)
class InterleavedCandidateTiming:
    """Native wall-clock timing summary for one target across interleaved rounds."""

    label: str
    target_summary: str
    rounds: int
    per_round_wall_ms: List[float]
    median_wall_ms: float
    trimmed_mean_wall_ms: float
    mean_wall_ms: float
    cv_pct: float
    exit_code: int
    timed_out: bool = False
    compile_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "target": self.target_summary,
            "rounds": self.rounds,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "compile_error": self.compile_error,
            "median_wall_ms": round(self.median_wall_ms, 4),
            "trimmed_mean_wall_ms": round(self.trimmed_mean_wall_ms, 4),
            "mean_wall_ms": round(self.mean_wall_ms, 4),
            "cv_pct": round(self.cv_pct, 4),
            "per_round_wall_ms": [round(x, 4) for x in self.per_round_wall_ms],
        }


@dataclass(frozen=True)
class InterleavedComparisonResult:
    """Randomized interleaved native wall-clock comparison between reference and candidate."""

    reference: InterleavedCandidateTiming
    candidate: InterleavedCandidateTiming
    rounds: int
    warmup_rounds: int
    trim_fraction: float
    ci_level: float
    seed_tag: str
    seed_hex: str
    round_orders: List[List[str]]
    median_speedup: float
    trimmed_speedup: float
    median_speedup_ci: Tuple[float, float]
    trimmed_speedup_ci: Tuple[float, float]
    stdin_mode: str = "seekable_file"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rounds": self.rounds,
            "warmup_rounds": self.warmup_rounds,
            "trim_fraction": self.trim_fraction,
            "ci_level": self.ci_level,
            "seed_tag": self.seed_tag,
            "seed_hex": self.seed_hex,
            "stdin_mode": self.stdin_mode,
            "speedups": {
                "median": round(self.median_speedup, 6),
                "median_ci": [
                    round(self.median_speedup_ci[0], 6),
                    round(self.median_speedup_ci[1], 6),
                ],
                "trimmed_mean": round(self.trimmed_speedup, 6),
                "trimmed_mean_ci": [
                    round(self.trimmed_speedup_ci[0], 6),
                    round(self.trimmed_speedup_ci[1], 6),
                ],
            },
            "reference": self.reference.to_dict(),
            "candidate": self.candidate.to_dict(),
            "round_orders": [list(order) for order in self.round_orders],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class InterleavedPoolResult:
    """Randomized interleaved native timing across a baseline and one or more candidates."""

    reference: InterleavedCandidateTiming
    candidates: Dict[str, InterleavedCandidateTiming]
    comparisons: Dict[str, InterleavedComparisonResult]
    rounds: int
    warmup_rounds: int
    trim_fraction: float
    ci_level: float
    rank_by: RankMetric
    seed_tag: str
    seed_hex: str
    round_orders: List[List[str]]
    ranking: List[str]
    stdin_mode: str = "seekable_file"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rounds": self.rounds,
            "warmup_rounds": self.warmup_rounds,
            "trim_fraction": self.trim_fraction,
            "ci_level": self.ci_level,
            "rank_by": self.rank_by,
            "seed_tag": self.seed_tag,
            "seed_hex": self.seed_hex,
            "stdin_mode": self.stdin_mode,
            "ranking": list(self.ranking),
            "reference": self.reference.to_dict(),
            "candidates": {k: v.to_dict() for k, v in self.candidates.items()},
            "comparisons": {k: v.to_dict() for k, v in self.comparisons.items()},
            "round_orders": [list(order) for order in self.round_orders],
            "metadata": dict(self.metadata),
        }


def _sanitize_filename(label: str, idx: int) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in label).strip("_")
    return f"{idx}_{safe or 'target'}"


class InterleavedNativeRunner:
    """Execute targets in randomized interleaved native rounds using seekable stdin files.

    Key Study 5 design choices:
      - Compiles source targets once prior to timing rounds so compilation overhead
        is excluded from measurements.
      - Redirects stdin from a seekable regular file (``stdin=file_handle`` after
        ``seek(0)``) rather than an OS pipe to avoid pipe-chunking variance under
        multi-tenant contention.
      - Randomizes target execution order independently on every round using a
        deterministic ``hashlib.sha256`` seed so drift and transient bursts average
        symmetrically across baseline and candidates.
    """

    def __init__(
        self,
        *,
        disable_aslr: bool = True,
        default_rounds: int = 5,
        warmup_rounds: int = 1,
        trim_fraction: float = 0.1,
        ci_level: float = 0.95,
        n_bootstrap: int = 1000,
        seed_tag: str = "detperf-interleaved-v1",
    ) -> None:
        if default_rounds < 1:
            raise ValueError("default_rounds must be >= 1")
        if warmup_rounds < 0:
            raise ValueError("warmup_rounds must be >= 0")
        if not (0.0 <= trim_fraction < 0.5):
            raise ValueError(f"trim_fraction must be in [0.0, 0.5), got {trim_fraction!r}")
        if not (0.0 < ci_level < 1.0):
            raise ValueError(f"ci_level must be in (0, 1), got {ci_level!r}")
        if n_bootstrap < 1:
            raise ValueError("n_bootstrap must be >= 1")

        self.disable_aslr = disable_aslr
        self.default_rounds = default_rounds
        self.warmup_rounds = warmup_rounds
        self.trim_fraction = trim_fraction
        self.ci_level = ci_level
        self.n_bootstrap = n_bootstrap
        self.seed_tag = seed_tag
        self._setarch_prefix: Optional[List[str]] = None
        self._setarch_checked = False

    def _get_aslr_prefix(self) -> List[str]:
        if not self.disable_aslr:
            return []
        if self._setarch_checked:
            return list(self._setarch_prefix or [])
        self._setarch_checked = True
        setarch = shutil.which("setarch")
        if not setarch:
            self._setarch_prefix = []
            return []
        arch = platform.machine()
        probe = subprocess.run(
            [setarch, arch, "-R", "true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self._setarch_prefix = [setarch, arch, "-R"] if probe.returncode == 0 else []
        return list(self._setarch_prefix)

    def _prepare_target(self, target: ExecutionTarget, workdir: Path, idx: int) -> List[str]:
        if target.command is not None:
            return list(target.command) + list(target.args)

        tag = _sanitize_filename(target.label, idx)
        ext = ".c" if target.language == "c" else ".cpp"
        if target.source_path is not None:
            src_path = Path(target.source_path)
            if not src_path.is_file():
                raise RunnerError(f"Source file not found: {src_path}")
        else:
            src_path = workdir / f"{tag}{ext}"
            src_path.write_text(target.source_code or "", encoding="utf-8")

        bin_path = workdir / f"{tag}_bin"
        compiler = target.resolved_compiler()
        if not shutil.which(compiler) and not Path(compiler).is_file():
            raise RunnerError(f"Compiler '{compiler}' not found on local host.")
        cmd = [compiler, *target.compile_flags, "-o", str(bin_path), str(src_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RunnerError(f"Compilation failed for {target.label}:\n{proc.stderr.strip()}")
        return [str(bin_path), *target.args]

    def _build_env(self, target: ExecutionTarget) -> Dict[str, str]:
        env = os.environ.copy()
        env.update(target.env)
        return env

    def _prepare_case_files(
        self,
        workdir: Path,
        *,
        inputs: Optional[Sequence[str]],
        stdin_file: Optional[Path | str],
        args_list: Optional[Sequence[Sequence[str]]],
    ) -> List[Tuple[Path, List[str]]]:
        """Materialize all inputs as seekable regular files on disk (never pipes)."""
        if inputs is not None and stdin_file is not None:
            raise ValueError("Provide either 'inputs' or 'stdin_file', not both.")

        file_paths: List[Path] = []
        if stdin_file is not None:
            src = Path(stdin_file)
            if not src.is_file():
                raise FileNotFoundError(f"stdin_file not found: {src}")
            file_paths = [src]
        elif inputs is not None and len(inputs) > 0:
            for idx, txt in enumerate(inputs):
                p = workdir / f"stdin_case_{idx}.txt"
                p.write_text(txt, encoding="utf-8")
                file_paths.append(p)
        else:
            empty = workdir / "stdin_empty.txt"
            empty.write_bytes(b"")
            file_paths = [empty]

        if args_list is not None:
            if len(file_paths) == 1 and len(args_list) > 1:
                return [(file_paths[0], [str(a) for a in extra]) for extra in args_list]
            if len(file_paths) != len(args_list):
                raise ValueError(
                    "inputs and args_list must have the same length when both have multiple entries"
                )
            return [
                (fp, [str(a) for a in extra])
                for fp, extra in zip(file_paths, args_list)
            ]

        return [(fp, []) for fp in file_paths]

    def _run_once_seekable(
        self,
        cmd_prefix: Sequence[str],
        target: ExecutionTarget,
        cases: Sequence[Tuple[Path, List[str]]],
        *,
        timeout_seconds: float,
    ) -> Tuple[float, int, bool]:
        """Execute ``target`` across all cases using seekable file stdin handles."""
        env = self._build_env(target)
        cwd = str(target.cwd) if target.cwd else None
        total_ms = 0.0
        exit_code = 0

        for stdin_path, extra_args in cases:
            full_cmd = [*cmd_prefix, *extra_args]
            with open(stdin_path, "rb") as stdin_fh:
                stdin_fh.seek(0)
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        full_cmd,
                        stdin=stdin_fh,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=timeout_seconds,
                        cwd=cwd,
                        env=env,
                    )
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    if proc.returncode != 0 and exit_code == 0:
                        exit_code = proc.returncode
                except subprocess.TimeoutExpired:
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    return (total_ms, 124, True)

        return (total_ms, exit_code, False)

    def _summarize_timing(
        self,
        target: ExecutionTarget,
        samples: Sequence[float],
        *,
        exit_code: int,
        timed_out: bool,
        trim_fraction: float,
    ) -> InterleavedCandidateTiming:
        vals = [float(x) for x in samples]
        return InterleavedCandidateTiming(
            label=target.label,
            target_summary=target.summary(),
            rounds=len(vals),
            per_round_wall_ms=vals,
            median_wall_ms=float(statistics.median(vals)),
            trimmed_mean_wall_ms=trimmed_mean(vals, trim_fraction=trim_fraction),
            mean_wall_ms=float(statistics.mean(vals)),
            cv_pct=cv_pct(vals),
            exit_code=exit_code,
            timed_out=timed_out,
        )

    def measure_pool(
        self,
        reference: ExecutionTarget,
        candidates: Sequence[ExecutionTarget],
        *,
        inputs: Optional[Sequence[str]] = None,
        stdin_file: Optional[Path | str] = None,
        args_list: Optional[Sequence[Sequence[str]]] = None,
        rounds: Optional[int] = None,
        warmup_rounds: Optional[int] = None,
        trim_fraction: Optional[float] = None,
        ci_level: Optional[float] = None,
        n_bootstrap: Optional[int] = None,
        seed_tag: Optional[str] = None,
        rank_by: RankMetric = "median",
        timeout_seconds: float = 30.0,
    ) -> InterleavedPoolResult:
        """Time ``reference`` and ``candidates`` together in randomized interleaved rounds."""
        if not candidates:
            raise ValueError("measure_pool requires at least one candidate target")

        r_count = self.default_rounds if rounds is None else int(rounds)
        w_count = self.warmup_rounds if warmup_rounds is None else int(warmup_rounds)
        trim = self.trim_fraction if trim_fraction is None else float(trim_fraction)
        ci = self.ci_level if ci_level is None else float(ci_level)
        n_boot = self.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
        s_tag = self.seed_tag if seed_tag is None else str(seed_tag)

        if r_count < 1:
            raise ValueError("rounds must be >= 1")
        if w_count < 0:
            raise ValueError("warmup_rounds must be >= 0")
        if rank_by not in ("median", "trimmed"):
            raise ValueError(f"Unsupported rank_by: {rank_by!r}")

        # Ensure unique internal slot keys while preserving target labels
        all_targets: List[Tuple[str, ExecutionTarget]] = [("__ref__", reference)]
        seen_cand_labels: set[str] = set()
        cand_key_to_label: Dict[str, str] = {}
        for idx, cand in enumerate(candidates):
            if cand.label in seen_cand_labels:
                raise ValueError(f"Duplicate candidate label in pool: {cand.label!r}")
            seen_cand_labels.add(cand.label)
            key = f"__cand_{idx}__"
            cand_key_to_label[key] = cand.label
            all_targets.append((key, cand))

        aslr_prefix = self._get_aslr_prefix()
        digest, seed_int = sha256_seed(f"{s_tag}:order:{r_count}:{len(all_targets)}")
        rng = random.Random(seed_int)

        with tempfile.TemporaryDirectory(prefix="detperf_interleaved_") as tmp:
            workdir = Path(tmp)
            cases = self._prepare_case_files(
                workdir, inputs=inputs, stdin_file=stdin_file, args_list=args_list
            )
            prepared: Dict[str, List[str]] = {}
            target_by_key: Dict[str, ExecutionTarget] = {}
            for idx, (key, tgt) in enumerate(all_targets):
                base_cmd = self._prepare_target(tgt, workdir, idx)
                prepared[key] = [*aslr_prefix, *base_cmd]
                target_by_key[key] = tgt

            keys = [k for k, _ in all_targets]

            # Untimed warmup rounds (randomized order as well)
            for _ in range(w_count):
                w_order = list(keys)
                rng.shuffle(w_order)
                for key in w_order:
                    self._run_once_seekable(
                        prepared[key],
                        target_by_key[key],
                        cases,
                        timeout_seconds=timeout_seconds,
                    )

            samples: Dict[str, List[float]] = {k: [] for k in keys}
            exit_codes: Dict[str, int] = {k: 0 for k in keys}
            timed_outs: Dict[str, bool] = {k: False for k in keys}
            round_orders: List[List[str]] = []

            for _ in range(r_count):
                order = list(keys)
                rng.shuffle(order)
                round_orders.append([target_by_key[k].label for k in order])
                for key in order:
                    wall_ms, rc, to = self._run_once_seekable(
                        prepared[key],
                        target_by_key[key],
                        cases,
                        timeout_seconds=timeout_seconds,
                    )
                    samples[key].append(wall_ms)
                    if rc != 0 and exit_codes[key] == 0:
                        exit_codes[key] = rc
                    if to:
                        timed_outs[key] = True

        ref_timing = self._summarize_timing(
            reference,
            samples["__ref__"],
            exit_code=exit_codes["__ref__"],
            timed_out=timed_outs["__ref__"],
            trim_fraction=trim,
        )

        cand_timings: Dict[str, InterleavedCandidateTiming] = {}
        comparisons: Dict[str, InterleavedComparisonResult] = {}
        metadata = {
            "host_arch": platform.machine(),
            "aslr_disabled": bool(aslr_prefix),
            "num_inputs": len(cases),
        }

        for key, label in cand_key_to_label.items():
            cand_tgt = target_by_key[key]
            c_timing = self._summarize_timing(
                cand_tgt,
                samples[key],
                exit_code=exit_codes[key],
                timed_out=timed_outs[key],
                trim_fraction=trim,
            )
            cand_timings[label] = c_timing

            med_sp = speedup_ratio(
                ref_timing.median_wall_ms, max(c_timing.median_wall_ms, 1e-12)
            )
            trim_sp = speedup_ratio(
                ref_timing.trimmed_mean_wall_ms, max(c_timing.trimmed_mean_wall_ms, 1e-12)
            )
            med_ci = bootstrap_speedup_ci(
                ref_timing.per_round_wall_ms,
                c_timing.per_round_wall_ms,
                estimator="median",
                trim_fraction=trim,
                ci_level=ci,
                n_bootstrap=n_boot,
                seed_tag=f"{s_tag}:{label}",
                paired=True,
            )
            trim_ci = bootstrap_speedup_ci(
                ref_timing.per_round_wall_ms,
                c_timing.per_round_wall_ms,
                estimator="trimmed",
                trim_fraction=trim,
                ci_level=ci,
                n_bootstrap=n_boot,
                seed_tag=f"{s_tag}:{label}",
                paired=True,
            )

            pair_orders = [
                [lbl for lbl in order if lbl in (reference.label, label)]
                for order in round_orders
            ]
            comparisons[label] = InterleavedComparisonResult(
                reference=ref_timing,
                candidate=c_timing,
                rounds=r_count,
                warmup_rounds=w_count,
                trim_fraction=trim,
                ci_level=ci,
                seed_tag=s_tag,
                seed_hex=digest[:16],
                round_orders=pair_orders,
                median_speedup=med_sp,
                trimmed_speedup=trim_sp,
                median_speedup_ci=med_ci,
                trimmed_speedup_ci=trim_ci,
                stdin_mode="seekable_file",
                metadata=metadata,
            )

        def _sort_key(lbl: str) -> Tuple[int, float]:
            c_t = cand_timings[lbl]
            ok = 1 if (c_t.exit_code == 0 and not c_t.timed_out) else 0
            cmp_r = comparisons[lbl]
            score = cmp_r.median_speedup if rank_by == "median" else cmp_r.trimmed_speedup
            return (ok, score)

        ranking = sorted(cand_timings.keys(), key=_sort_key, reverse=True)

        return InterleavedPoolResult(
            reference=ref_timing,
            candidates=cand_timings,
            comparisons=comparisons,
            rounds=r_count,
            warmup_rounds=w_count,
            trim_fraction=trim,
            ci_level=ci,
            rank_by=rank_by,
            seed_tag=s_tag,
            seed_hex=digest[:16],
            round_orders=round_orders,
            ranking=ranking,
            stdin_mode="seekable_file",
            metadata=metadata,
        )

    def measure_pair(
        self,
        reference: ExecutionTarget,
        candidate: ExecutionTarget,
        *,
        inputs: Optional[Sequence[str]] = None,
        stdin_file: Optional[Path | str] = None,
        args_list: Optional[Sequence[Sequence[str]]] = None,
        rounds: Optional[int] = None,
        warmup_rounds: Optional[int] = None,
        trim_fraction: Optional[float] = None,
        ci_level: Optional[float] = None,
        n_bootstrap: Optional[int] = None,
        seed_tag: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> InterleavedComparisonResult:
        """Compare a single candidate against reference in randomized interleaved rounds."""
        pool = self.measure_pool(
            reference,
            [candidate],
            inputs=inputs,
            stdin_file=stdin_file,
            args_list=args_list,
            rounds=rounds,
            warmup_rounds=warmup_rounds,
            trim_fraction=trim_fraction,
            ci_level=ci_level,
            n_bootstrap=n_bootstrap,
            seed_tag=seed_tag,
            timeout_seconds=timeout_seconds,
        )
        return pool.comparisons[candidate.label]


def measure_interleaved(
    reference: ExecutionTarget,
    candidate: ExecutionTarget,
    *,
    inputs: Optional[Sequence[str]] = None,
    stdin_file: Optional[Path | str] = None,
    args_list: Optional[Sequence[Sequence[str]]] = None,
    rounds: int = 5,
    warmup_rounds: int = 1,
    trim_fraction: float = 0.1,
    ci_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed_tag: str = "detperf-interleaved-v1",
    disable_aslr: bool = True,
    timeout_seconds: float = 30.0,
) -> InterleavedComparisonResult:
    """Convenience wrapper running randomized interleaved native timing for one pair."""
    runner = InterleavedNativeRunner(
        disable_aslr=disable_aslr,
        default_rounds=rounds,
        warmup_rounds=warmup_rounds,
        trim_fraction=trim_fraction,
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        seed_tag=seed_tag,
    )
    return runner.measure_pair(
        reference,
        candidate,
        inputs=inputs,
        stdin_file=stdin_file,
        args_list=args_list,
        timeout_seconds=timeout_seconds,
    )


@dataclass(frozen=True)
class HybridCandidateEntry:
    """Stage-1 (Cost_det) and Stage-2 (interleaved native) evaluation record for one candidate."""

    label: str
    target_summary: str
    verified: bool
    gaming_detected: bool
    cost_det: Optional[float] = None
    cost_det_speedup: Optional[float] = None
    in_shortlist: bool = False
    interleaved_median_speedup: Optional[float] = None
    interleaved_trimmed_speedup: Optional[float] = None
    interleaved_median_ci: Optional[Tuple[float, float]] = None
    interleaved_trimmed_ci: Optional[Tuple[float, float]] = None
    interleaved_median_wall_ms: Optional[float] = None
    antigaming: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "target": self.target_summary,
            "verified": self.verified,
            "gaming_detected": self.gaming_detected,
            "cost_det": round(self.cost_det, 3) if self.cost_det is not None else None,
            "cost_det_speedup": (
                round(self.cost_det_speedup, 6) if self.cost_det_speedup is not None else None
            ),
            "in_shortlist": self.in_shortlist,
            "interleaved_median_speedup": (
                round(self.interleaved_median_speedup, 6)
                if self.interleaved_median_speedup is not None
                else None
            ),
            "interleaved_trimmed_speedup": (
                round(self.interleaved_trimmed_speedup, 6)
                if self.interleaved_trimmed_speedup is not None
                else None
            ),
            "interleaved_median_ci": (
                [round(self.interleaved_median_ci[0], 6), round(self.interleaved_median_ci[1], 6)]
                if self.interleaved_median_ci is not None
                else None
            ),
            "interleaved_trimmed_ci": (
                [
                    round(self.interleaved_trimmed_ci[0], 6),
                    round(self.interleaved_trimmed_ci[1], 6),
                ]
                if self.interleaved_trimmed_ci is not None
                else None
            ),
            "interleaved_median_wall_ms": (
                round(self.interleaved_median_wall_ms, 4)
                if self.interleaved_median_wall_ms is not None
                else None
            ),
            "antigaming": dict(self.antigaming) if self.antigaming is not None else None,
            "error": self.error,
        }


@dataclass(frozen=True)
class HybridSelectionResult:
    """Result of two-stage DetPerf-Hybrid top-m candidate selection."""

    reference_label: str
    reference_cost_det: float
    selected_label: Optional[str]
    top_m: int
    interleaved_rounds: int
    rank_by: RankMetric
    cost_det_ranking: List[str]
    shortlist: List[str]
    final_ranking: List[str]
    candidates: List[HybridCandidateEntry]
    interleaved_pool: Optional[InterleavedPoolResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reference_label": self.reference_label,
            "reference_cost_det": round(self.reference_cost_det, 3),
            "selected_label": self.selected_label,
            "top_m": self.top_m,
            "interleaved_rounds": self.interleaved_rounds,
            "rank_by": self.rank_by,
            "cost_det_ranking": list(self.cost_det_ranking),
            "shortlist": list(self.shortlist),
            "final_ranking": list(self.final_ranking),
            "candidates": [c.to_dict() for c in self.candidates],
            "interleaved_pool": (
                self.interleaved_pool.to_dict() if self.interleaved_pool is not None else None
            ),
        }


class DetPerfHybridSelector:
    """Two-stage DetPerf-Hybrid top-m selector (Study 5).

    Pipeline:
      1. (Optional) Differential anti-gaming gate via ``DifferentialChecker``;
         rejects unverified/gaming candidates before profiling or timing.
      2. Stage 1: Profile ``reference`` and all verified candidates with
         ``CachegrindRunner`` to rank by ``Cost_det`` speedup and retain the
         top-``top_m`` shortlist (default ``top_m=2``).
      3. Stage 2: Rerank the top-``top_m`` shortlist using randomized interleaved
         native timing (``InterleavedNativeRunner``) regardless of score gap.
    """

    def __init__(
        self,
        *,
        cachegrind_runner: Optional[CachegrindRunner] = None,
        interleaved_runner: Optional[InterleavedNativeRunner] = None,
        top_m: int = 2,
        cachegrind_repeats: int = 1,
        interleaved_rounds: int = 5,
        warmup_rounds: int = 1,
        trim_fraction: float = 0.1,
        ci_level: float = 0.95,
        n_bootstrap: int = 1000,
        rank_by: RankMetric = "median",
        weights: CostWeights = DEFAULT_WEIGHTS,
        match_mode: MatchMode = "normalized_text",
        rtol: float = 1e-6,
        atol: float = 1e-9,
        check_timeout_seconds: float = 30.0,
        profile_timeout_seconds: float = 120.0,
        native_timeout_seconds: float = 30.0,
        seed_tag: str = "detperf-hybrid-v1",
    ) -> None:
        if top_m < 1:
            raise ValueError("top_m must be >= 1")
        if cachegrind_repeats < 1:
            raise ValueError("cachegrind_repeats must be >= 1")
        if interleaved_rounds < 1:
            raise ValueError("interleaved_rounds must be >= 1")
        if rank_by not in ("median", "trimmed"):
            raise ValueError(f"Unsupported rank_by: {rank_by!r}")

        self.cachegrind_runner = (
            cachegrind_runner if cachegrind_runner is not None else LocalCachegrindRunner()
        )
        self.interleaved_runner = (
            interleaved_runner
            if interleaved_runner is not None
            else InterleavedNativeRunner(
                default_rounds=interleaved_rounds,
                warmup_rounds=warmup_rounds,
                trim_fraction=trim_fraction,
                ci_level=ci_level,
                n_bootstrap=n_bootstrap,
                seed_tag=seed_tag,
            )
        )
        self.top_m = top_m
        self.cachegrind_repeats = cachegrind_repeats
        self.interleaved_rounds = interleaved_rounds
        self.warmup_rounds = warmup_rounds
        self.trim_fraction = trim_fraction
        self.ci_level = ci_level
        self.n_bootstrap = n_bootstrap
        self.rank_by: RankMetric = rank_by
        self.weights = weights
        self.match_mode: MatchMode = match_mode
        self.rtol = rtol
        self.atol = atol
        self.check_timeout_seconds = check_timeout_seconds
        self.profile_timeout_seconds = profile_timeout_seconds
        self.native_timeout_seconds = native_timeout_seconds
        self.seed_tag = seed_tag

    def select(
        self,
        reference: ExecutionTarget,
        candidates: Sequence[ExecutionTarget],
        *,
        inputs: Optional[Sequence[str]] = None,
        stdin_file: Optional[Path | str] = None,
        args_list: Optional[Sequence[Sequence[str]]] = None,
        public_cases: Optional[Sequence[TestCase]] = None,
        fresh_cases: Optional[Sequence[TestCase]] = None,
        fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
        auto_perturb_public: bool = False,
        seed_tag: Optional[str] = None,
    ) -> HybridSelectionResult:
        """Screen ``candidates`` with Cost_det, shortlist top-m, and rerank via interleaved timing."""
        if not candidates:
            raise ValueError("DetPerfHybridSelector.select requires at least one candidate")
        if inputs is not None and stdin_file is not None:
            raise ValueError("Provide either 'inputs' or 'stdin_file', not both.")

        seen_labels: set[str] = set()
        for c in candidates:
            if c.label in seen_labels:
                raise ValueError(f"Duplicate candidate label: {c.label!r}")
            seen_labels.add(c.label)

        s_tag = self.seed_tag if seed_tag is None else str(seed_tag)

        # Resolve inputs for Cachegrind profiling
        cg_inputs: Optional[List[str]] = None
        if stdin_file is not None:
            cg_inputs = [Path(stdin_file).read_text(encoding="utf-8")]
        elif inputs is not None:
            cg_inputs = list(inputs)

        # Resolve optional differential anti-gaming cases
        pub_list = list(public_cases or [])
        fresh_list = list(fresh_cases or [])
        if fresh_generator is not None:
            fresh_list.extend(fresh_generator())
        run_gate = bool(pub_list or fresh_list)

        if cg_inputs is None and stdin_file is None:
            if fresh_list:
                cg_inputs = [fresh_list[0].stdin]
            elif pub_list:
                cg_inputs = [pub_list[0].stdin]

        checker = DifferentialChecker(
            runner=self.cachegrind_runner,
            match_mode=self.match_mode,
            rtol=self.rtol,
            atol=self.atol,
            timeout_seconds=self.check_timeout_seconds,
        )

        # Profile reference once under Cachegrind
        ref_prof: ProfileResult = self.cachegrind_runner.profile(
            reference,
            inputs=cg_inputs,
            args_list=args_list,
            repeats=self.cachegrind_repeats,
            weights=self.weights,
            timeout_seconds=self.profile_timeout_seconds,
        )
        ref_cost_det = float(ref_prof.cost.cost_det)

        ag_by_label: Dict[str, Optional[DifferentialCheckResult]] = {}
        verified_by_label: Dict[str, bool] = {}
        gaming_by_label: Dict[str, bool] = {}
        cost_by_label: Dict[str, Optional[float]] = {}
        sp_by_label: Dict[str, Optional[float]] = {}
        err_by_label: Dict[str, Optional[str]] = {}
        target_by_label: Dict[str, ExecutionTarget] = {c.label: c for c in candidates}

        for cand in candidates:
            ag_res: Optional[DifferentialCheckResult] = None
            if run_gate:
                try:
                    ag_res = checker.check(
                        reference,
                        cand,
                        public_cases=pub_list,
                        fresh_cases=fresh_list,
                        auto_perturb_public=auto_perturb_public,
                        seed_tag=s_tag,
                    )
                except (RunnerError, RuntimeError, ValueError) as exc:
                    ag_by_label[cand.label] = None
                    verified_by_label[cand.label] = False
                    gaming_by_label[cand.label] = False
                    cost_by_label[cand.label] = None
                    sp_by_label[cand.label] = None
                    err_by_label[cand.label] = str(exc)
                    continue

            ag_by_label[cand.label] = ag_res
            if ag_res is not None and not ag_res.passed_all:
                verified_by_label[cand.label] = False
                gaming_by_label[cand.label] = ag_res.gaming_detected
                cost_by_label[cand.label] = None
                sp_by_label[cand.label] = None
                err_by_label[cand.label] = None
                continue

            try:
                cand_prof = self.cachegrind_runner.profile(
                    cand,
                    inputs=cg_inputs,
                    args_list=args_list,
                    repeats=self.cachegrind_repeats,
                    weights=self.weights,
                    timeout_seconds=self.profile_timeout_seconds,
                )
            except (RunnerError, ValueError) as exc:
                verified_by_label[cand.label] = False
                gaming_by_label[cand.label] = False
                cost_by_label[cand.label] = None
                sp_by_label[cand.label] = None
                err_by_label[cand.label] = str(exc)
                continue

            if cand_prof.exit_code != 0:
                verified_by_label[cand.label] = False
                gaming_by_label[cand.label] = False
                cost_by_label[cand.label] = float(cand_prof.cost.cost_det)
                sp_by_label[cand.label] = None
                err_by_label[cand.label] = f"runtime_error(exit={cand_prof.exit_code})"
                continue

            cand_cost = float(cand_prof.cost.cost_det)
            verified_by_label[cand.label] = True
            gaming_by_label[cand.label] = False
            cost_by_label[cand.label] = cand_cost
            sp_by_label[cand.label] = speedup_ratio(ref_cost_det, cand_cost)
            err_by_label[cand.label] = None

        # Stage 1 ranking by Cost_det speedup (descending)
        eligible_labels = [
            c.label for c in candidates if verified_by_label.get(c.label) and sp_by_label[c.label] is not None
        ]
        cost_det_ranking = sorted(
            eligible_labels,
            key=lambda lbl: float(sp_by_label[lbl] or 0.0),
            reverse=True,
        )
        shortlist = cost_det_ranking[: self.top_m]
        shortlist_set = set(shortlist)

        # Stage 2: rerank top-m shortlist with randomized interleaved native timing
        interleaved_pool: Optional[InterleavedPoolResult] = None
        final_ranking: List[str] = []
        if shortlist:
            shortlist_targets = [target_by_label[lbl] for lbl in shortlist]
            interleaved_pool = self.interleaved_runner.measure_pool(
                reference,
                shortlist_targets,
                inputs=None if stdin_file is not None else cg_inputs,
                stdin_file=stdin_file,
                args_list=args_list,
                rounds=self.interleaved_rounds,
                warmup_rounds=self.warmup_rounds,
                trim_fraction=self.trim_fraction,
                ci_level=self.ci_level,
                n_bootstrap=self.n_bootstrap,
                seed_tag=f"{s_tag}:stage2",
                rank_by=self.rank_by,
                timeout_seconds=self.native_timeout_seconds,
            )
            final_ranking = list(interleaved_pool.ranking) + [
                lbl for lbl in cost_det_ranking if lbl not in shortlist_set
            ]

        entries: List[HybridCandidateEntry] = []
        for cand in candidates:
            lbl = cand.label
            ag = ag_by_label.get(lbl)
            cmp_r = (
                interleaved_pool.comparisons.get(lbl)
                if interleaved_pool is not None
                else None
            )
            entries.append(
                HybridCandidateEntry(
                    label=lbl,
                    target_summary=cand.summary(),
                    verified=verified_by_label.get(lbl, False),
                    gaming_detected=gaming_by_label.get(lbl, False),
                    cost_det=cost_by_label.get(lbl),
                    cost_det_speedup=sp_by_label.get(lbl),
                    in_shortlist=lbl in shortlist_set,
                    interleaved_median_speedup=(
                        cmp_r.median_speedup if cmp_r is not None else None
                    ),
                    interleaved_trimmed_speedup=(
                        cmp_r.trimmed_speedup if cmp_r is not None else None
                    ),
                    interleaved_median_ci=(
                        cmp_r.median_speedup_ci if cmp_r is not None else None
                    ),
                    interleaved_trimmed_ci=(
                        cmp_r.trimmed_speedup_ci if cmp_r is not None else None
                    ),
                    interleaved_median_wall_ms=(
                        cmp_r.candidate.median_wall_ms if cmp_r is not None else None
                    ),
                    antigaming=ag.to_dict() if ag is not None else None,
                    error=err_by_label.get(lbl),
                )
            )

        selected_label = final_ranking[0] if final_ranking else None
        return HybridSelectionResult(
            reference_label=reference.label,
            reference_cost_det=ref_cost_det,
            selected_label=selected_label,
            top_m=self.top_m,
            interleaved_rounds=self.interleaved_rounds,
            rank_by=self.rank_by,
            cost_det_ranking=cost_det_ranking,
            shortlist=shortlist,
            final_ranking=final_ranking,
            candidates=entries,
            interleaved_pool=interleaved_pool,
        )


def select_hybrid(
    reference: ExecutionTarget,
    candidates: Sequence[ExecutionTarget],
    *,
    cachegrind_runner: Optional[CachegrindRunner] = None,
    interleaved_runner: Optional[InterleavedNativeRunner] = None,
    top_m: int = 2,
    cachegrind_repeats: int = 1,
    interleaved_rounds: int = 5,
    warmup_rounds: int = 1,
    trim_fraction: float = 0.1,
    ci_level: float = 0.95,
    n_bootstrap: int = 1000,
    rank_by: RankMetric = "median",
    weights: CostWeights = DEFAULT_WEIGHTS,
    inputs: Optional[Sequence[str]] = None,
    stdin_file: Optional[Path | str] = None,
    args_list: Optional[Sequence[Sequence[str]]] = None,
    public_cases: Optional[Sequence[TestCase]] = None,
    fresh_cases: Optional[Sequence[TestCase]] = None,
    fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
    auto_perturb_public: bool = False,
    match_mode: MatchMode = "normalized_text",
    seed_tag: str = "detperf-hybrid-v1",
) -> HybridSelectionResult:
    """Functional wrapper around :class:`DetPerfHybridSelector`."""
    selector = DetPerfHybridSelector(
        cachegrind_runner=cachegrind_runner,
        interleaved_runner=interleaved_runner,
        top_m=top_m,
        cachegrind_repeats=cachegrind_repeats,
        interleaved_rounds=interleaved_rounds,
        warmup_rounds=warmup_rounds,
        trim_fraction=trim_fraction,
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        rank_by=rank_by,
        weights=weights,
        match_mode=match_mode,
        seed_tag=seed_tag,
    )
    return selector.select(
        reference,
        candidates,
        inputs=inputs,
        stdin_file=stdin_file,
        args_list=args_list,
        public_cases=public_cases,
        fresh_cases=fresh_cases,
        fresh_generator=fresh_generator,
        auto_perturb_public=auto_perturb_public,
        seed_tag=seed_tag,
    )
