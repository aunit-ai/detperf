"""Local Cachegrind runner and core execution data models for DetPerf."""

from __future__ import annotations

import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from detperf.cost import (
    DEFAULT_WEIGHTS,
    CachegrindCounters,
    CostBreakdown,
    CostWeights,
    HotspotEntry,
    cv_pct,
    max_min_ratio,
    parse_cachegrind_file,
    parse_cg_annotate,
    speedup_ratio,
    sum_counters,
)

if TYPE_CHECKING:
    from detperf.antigaming import DifferentialCheckResult


class RunnerError(RuntimeError):
    """Raised when compilation, execution, or Cachegrind profiling fails."""


@dataclass(frozen=True)
class ExecutionTarget:
    """Describes an executable command or C/C++ source file to profile or verify."""

    label: str
    command: Optional[List[str]] = None
    source_path: Optional[Path] = None
    source_code: Optional[str] = None
    language: str = "cpp"
    compiler: Optional[str] = None
    compile_flags: List[str] = field(default_factory=lambda: ["-O2", "-g", "-std=c++17"])
    args: List[str] = field(default_factory=list)
    cwd: Optional[Path] = None
    env: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        defined = sum(
            x is not None for x in (self.command, self.source_path, self.source_code)
        )
        if defined != 1:
            raise ValueError(
                "ExecutionTarget requires exactly one of 'command', 'source_path', or 'source_code'"
            )

    @classmethod
    def from_command(
        cls,
        command: Sequence[str],
        *,
        label: Optional[str] = None,
        cwd: Optional[Path | str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> "ExecutionTarget":
        cmd = [str(c) for c in command]
        if not cmd:
            raise ValueError("command must not be empty")
        return cls(
            label=label or Path(cmd[0]).name,
            command=cmd,
            cwd=Path(cwd) if cwd is not None else None,
            env=dict(env or {}),
        )

    @classmethod
    def from_source(
        cls,
        source_path: Path | str,
        *,
        label: Optional[str] = None,
        args: Optional[Sequence[str]] = None,
        compiler: Optional[str] = None,
        compile_flags: Optional[Sequence[str]] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> "ExecutionTarget":
        path = Path(source_path)
        suffix = path.suffix.lower()
        language = "c" if suffix == ".c" else "cpp"
        default_flags = ["-O2", "-g"] if language == "c" else ["-O2", "-g", "-std=c++17"]
        return cls(
            label=label or path.stem,
            source_path=path,
            language=language,
            compiler=compiler,
            compile_flags=list(compile_flags) if compile_flags is not None else default_flags,
            args=[str(a) for a in (args or [])],
            env=dict(env or {}),
        )

    @classmethod
    def from_cpp_code(
        cls,
        source_code: str,
        *,
        label: str = "inline_cpp",
        args: Optional[Sequence[str]] = None,
        compiler: Optional[str] = None,
        compile_flags: Optional[Sequence[str]] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> "ExecutionTarget":
        return cls(
            label=label,
            source_code=source_code,
            language="cpp",
            compiler=compiler,
            compile_flags=list(compile_flags) if compile_flags is not None else ["-O2", "-g", "-std=c++17"],
            args=[str(a) for a in (args or [])],
            env=dict(env or {}),
        )

    def resolved_compiler(self) -> str:
        if self.compiler:
            return self.compiler
        return "gcc" if self.language == "c" else "g++"

    def summary(self) -> str:
        if self.command is not None:
            return " ".join(self.command)
        if self.source_path is not None:
            return str(self.source_path)
        return f"<inline {self.language}: {self.label}>"


@dataclass(frozen=True)
class PlainRunResult:
    """Result of executing a target directly (without Valgrind) for verification or wall-clock timing."""

    exit_code: int
    stdout: str
    stderr: str
    wall_ms: float
    timed_out: bool = False
    compile_error: Optional[str] = None


@dataclass(frozen=True)
class ProfileResult:
    """Deterministic Cachegrind profile result aggregated over repeats and inputs."""

    label: str
    backend: str
    target_summary: str
    repeats: int
    num_inputs: int
    counters: CachegrindCounters
    cost: CostBreakdown
    per_repeat_cost_det: List[float]
    per_repeat_ir: List[float]
    per_repeat_wall_ms: List[float]
    cost_det_cv_pct: float
    ir_cv_pct: float
    wall_cv_pct: float
    cost_det_max_min_ratio: float
    median_wall_ms: float
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    hotspots: List[HotspotEntry] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_deterministic(self) -> bool:
        """Return True when Cost_det exhibits exactly 0.00% variance across repeats."""
        return self.cost_det_cv_pct == 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "backend": self.backend,
            "target": self.target_summary,
            "repeats": self.repeats,
            "num_inputs": self.num_inputs,
            "exit_code": self.exit_code,
            "counters": self.counters.to_dict(),
            "cost": self.cost.to_dict(),
            "stability": {
                "cost_det_cv_pct": round(self.cost_det_cv_pct, 6),
                "ir_cv_pct": round(self.ir_cv_pct, 6),
                "wall_cv_pct": round(self.wall_cv_pct, 6),
                "cost_det_max_min_ratio": round(self.cost_det_max_min_ratio, 6),
                "is_deterministic": self.is_deterministic,
                "median_wall_ms": round(self.median_wall_ms, 3),
                "per_repeat_cost_det": self.per_repeat_cost_det,
                "per_repeat_ir": self.per_repeat_ir,
                "per_repeat_wall_ms": [round(x, 3) for x in self.per_repeat_wall_ms],
            },
            "hotspots": [h.to_dict() for h in self.hotspots],
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ComparisonResult:
    """Side-by-side comparison between a reference target and an optimized candidate."""

    reference: ProfileResult
    candidate: ProfileResult
    speedup_cost_det: float
    speedup_ir: float
    speedup_ir_d1: float
    speedup_ir_d1_ll: float
    speedup_wall: float
    counter_ratios: Dict[str, Optional[float]]
    antigaming: Optional["DifferentialCheckResult"] = None

    @property
    def verified(self) -> bool:
        if self.antigaming is None:
            return self.reference.exit_code == 0 and self.candidate.exit_code == 0
        return self.antigaming.passed_all

    @property
    def effective_speedup_cost_det(self) -> float:
        """Speedup clamped to 1.0x when verification fails (PIE / SWE-fficiency convention)."""
        return self.speedup_cost_det if self.verified else 1.0

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "verified": self.verified,
            "speedups": {
                "Cost_det": round(self.speedup_cost_det, 6),
                "effective_Cost_det": round(self.effective_speedup_cost_det, 6),
                "Ir": round(self.speedup_ir, 6),
                "Ir_D1": round(self.speedup_ir_d1, 6),
                "Ir_D1_LL": round(self.speedup_ir_d1_ll, 6),
                "cachegrind_wall": round(self.speedup_wall, 6),
            },
            "counter_ratios_ref_over_cand": {
                k: (round(v, 6) if v is not None else None)
                for k, v in self.counter_ratios.items()
            },
            "reference": self.reference.to_dict(),
            "candidate": self.candidate.to_dict(),
        }
        if self.antigaming is not None:
            payload["antigaming"] = self.antigaming.to_dict()
        return payload


class CachegrindRunner(ABC):
    """Abstract interface shared by local and E2B Cachegrind execution backends."""

    backend_name: str = "abstract"

    @abstractmethod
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
        """Profile ``target`` under Cachegrind and compute Cost_det."""

    @abstractmethod
    def run_plain(
        self,
        target: ExecutionTarget,
        *,
        stdin_text: str = "",
        extra_args: Optional[Sequence[str]] = None,
        timeout_seconds: float = 30.0,
    ) -> PlainRunResult:
        """Run ``target`` natively (without Valgrind) for verification or wall timing."""

    def close(self) -> None:
        """Release any backend resources (no-op for local backend)."""

    def __enter__(self) -> "CachegrindRunner":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _safe_ratio(num: float, den: float) -> Optional[float]:
    if den <= 0:
        return None
    return float(num) / float(den)


def compare_profiles(
    reference: ProfileResult,
    candidate: ProfileResult,
    *,
    antigaming: Optional["DifferentialCheckResult"] = None,
) -> ComparisonResult:
    """Build a ComparisonResult from two ProfileResult instances."""
    ref_c = reference.counters
    cand_c = candidate.counters
    return ComparisonResult(
        reference=reference,
        candidate=candidate,
        speedup_cost_det=speedup_ratio(reference.cost.cost_det, candidate.cost.cost_det),
        speedup_ir=speedup_ratio(reference.cost.ir, candidate.cost.ir),
        speedup_ir_d1=speedup_ratio(reference.cost.ir_d1, candidate.cost.ir_d1),
        speedup_ir_d1_ll=speedup_ratio(reference.cost.ir_d1_ll, candidate.cost.ir_d1_ll),
        speedup_wall=(
            speedup_ratio(reference.median_wall_ms, candidate.median_wall_ms)
            if candidate.median_wall_ms > 0
            else 1.0
        ),
        counter_ratios={
            "Ir": _safe_ratio(ref_c.Ir, cand_c.Ir),
            "D1_misses": _safe_ratio(ref_c.d1_misses, cand_c.d1_misses),
            "LL_misses": _safe_ratio(ref_c.ll_misses, cand_c.ll_misses),
            "Branch_mispreds": _safe_ratio(ref_c.branch_mispreds, cand_c.branch_mispreds),
        },
        antigaming=antigaming,
    )


def compare_targets(
    runner: CachegrindRunner,
    reference: ExecutionTarget,
    candidate: ExecutionTarget,
    *,
    inputs: Optional[Sequence[str]] = None,
    args_list: Optional[Sequence[Sequence[str]]] = None,
    repeats: int = 2,
    weights: CostWeights = DEFAULT_WEIGHTS,
    timeout_seconds: float = 120.0,
    collect_hotspots: bool = False,
    top_hotspots: int = 10,
    antigaming: Optional["DifferentialCheckResult"] = None,
) -> ComparisonResult:
    """Profile both reference and candidate targets and compute Cost_det speedups."""
    ref_prof = runner.profile(
        reference,
        inputs=inputs,
        args_list=args_list,
        repeats=repeats,
        weights=weights,
        timeout_seconds=timeout_seconds,
        collect_hotspots=collect_hotspots,
        top_hotspots=top_hotspots,
    )
    cand_prof = runner.profile(
        candidate,
        inputs=inputs,
        args_list=args_list,
        repeats=repeats,
        weights=weights,
        timeout_seconds=timeout_seconds,
        collect_hotspots=collect_hotspots,
        top_hotspots=top_hotspots,
    )
    return compare_profiles(ref_prof, cand_prof, antigaming=antigaming)


DEFAULT_CACHE_GEOMETRY_ARGS: tuple[str, ...] = (
    "--I1=32768,8,64",
    "--D1=32768,8,64",
    "--LL=8388608,16,64",
)


def _resolve_cache_geometry_args(extra_args: Sequence[str]) -> List[str]:
    """Pin virtual L1/LL cache geometry to eliminate host CPU cache-size differences."""
    args: List[str] = []
    for flag in DEFAULT_CACHE_GEOMETRY_ARGS:
        prefix = flag.split("=", 1)[0] + "="
        if not any(a.startswith(prefix) for a in extra_args):
            args.append(flag)
    return args


class LocalCachegrindRunner(CachegrindRunner):
    """Run deterministic Cachegrind Cost_det profiling on the local Linux host."""

    backend_name = "local"

    def __init__(
        self,
        *,
        valgrind_bin: str = "valgrind",
        cg_annotate_bin: str = "cg_annotate",
        disable_aslr: bool = True,
        extra_valgrind_args: Optional[Sequence[str]] = None,
    ) -> None:
        self.valgrind_bin = valgrind_bin
        self.cg_annotate_bin = cg_annotate_bin
        self.disable_aslr = disable_aslr
        self.extra_valgrind_args = list(extra_valgrind_args or [])
        self._setarch_prefix: Optional[List[str]] = None
        self._setarch_checked = False

    def _resolve_valgrind(self) -> str:
        resolved = shutil.which(self.valgrind_bin)
        if resolved:
            return resolved
        if Path(self.valgrind_bin).is_file():
            return self.valgrind_bin
        raise RunnerError(
            f"Valgrind binary '{self.valgrind_bin}' not found on local host. "
            "Install valgrind (e.g. `sudo apt-get install valgrind`) or use `--backend e2b`."
        )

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

    def _prepare_target(self, target: ExecutionTarget, workdir: Path) -> List[str]:
        if target.command is not None:
            return list(target.command) + list(target.args)

        ext = ".c" if target.language == "c" else ".cpp"
        if target.source_path is not None:
            src_path = Path(target.source_path)
            if not src_path.is_file():
                raise RunnerError(f"Source file not found: {src_path}")
        else:
            src_path = workdir / f"{target.label}{ext}"
            src_path.write_text(target.source_code or "", encoding="utf-8")

        bin_path = workdir / f"{target.label}_bin"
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

    def run_plain(
        self,
        target: ExecutionTarget,
        *,
        stdin_text: str = "",
        extra_args: Optional[Sequence[str]] = None,
        timeout_seconds: float = 30.0,
    ) -> PlainRunResult:
        with tempfile.TemporaryDirectory(prefix="detperf_local_") as tmp:
            workdir = Path(tmp)
            try:
                cmd = self._prepare_target(target, workdir)
            except RunnerError as exc:
                return PlainRunResult(
                    exit_code=1,
                    stdout="",
                    stderr=str(exc),
                    wall_ms=0.0,
                    compile_error=str(exc),
                )
            full_cmd = cmd + [str(a) for a in (extra_args or [])]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    full_cmd,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    cwd=str(target.cwd) if target.cwd else None,
                    env=self._build_env(target),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return PlainRunResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    wall_ms=elapsed_ms,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return PlainRunResult(
                    exit_code=124,
                    stdout=out,
                    stderr=err,
                    wall_ms=elapsed_ms,
                    timed_out=True,
                )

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
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        valgrind = self._resolve_valgrind()
        aslr_prefix = self._get_aslr_prefix()

        # Build list of (stdin_text, extra_args) cases
        if inputs is not None and args_list is not None:
            if len(inputs) != len(args_list):
                raise ValueError("inputs and args_list must have the same length when both are provided")
            cases = list(zip(inputs, [list(a) for a in args_list]))
        elif inputs is not None:
            cases = [(inp, []) for inp in inputs]
        elif args_list is not None:
            cases = [("", list(a)) for a in args_list]
        else:
            cases = [("", [])]

        with tempfile.TemporaryDirectory(prefix="detperf_cg_") as tmp:
            workdir = Path(tmp)
            base_cmd = self._prepare_target(target, workdir)
            env = self._build_env(target)

            repeat_counters: List[CachegrindCounters] = []
            repeat_costs: List[CostBreakdown] = []
            repeat_wall_ms: List[float] = []
            last_stdout = ""
            last_stderr = ""
            exit_code = 0
            hotspots: List[HotspotEntry] = []

            for rep in range(repeats):
                case_counters: List[CachegrindCounters] = []
                rep_wall = 0.0
                for idx, (stdin_text, extra_args) in enumerate(cases):
                    cg_out = workdir / f"cg_r{rep}_c{idx}.out"
                    cmd = [
                        *aslr_prefix,
                        valgrind,
                        "--tool=cachegrind",
                        "--cache-sim=yes",
                        "--branch-sim=yes",
                        *_resolve_cache_geometry_args(self.extra_valgrind_args),
                        *self.extra_valgrind_args,
                        f"--cachegrind-out-file={cg_out}",
                        *base_cmd,
                        *extra_args,
                    ]
                    t0 = time.perf_counter()
                    try:
                        proc = subprocess.run(
                            cmd,
                            input=stdin_text,
                            capture_output=True,
                            text=True,
                            timeout=timeout_seconds,
                            cwd=str(target.cwd) if target.cwd else None,
                            env=env,
                        )
                    except subprocess.TimeoutExpired as exc:
                        raise RunnerError(
                            f"Cachegrind timed out after {timeout_seconds}s for {target.label}"
                        ) from exc
                    rep_wall += (time.perf_counter() - t0) * 1000.0
                    if rep == 0:
                        last_stdout = proc.stdout
                        last_stderr = proc.stderr
                    if proc.returncode != 0 and exit_code == 0:
                        exit_code = proc.returncode
                    if not cg_out.is_file():
                        raise RunnerError(
                            f"Cachegrind did not produce output file for {target.label} "
                            f"(exit={proc.returncode}): {proc.stderr[:400]}"
                        )
                    case_counters.append(parse_cachegrind_file(cg_out))

                    if collect_hotspots and rep == 0 and idx == 0:
                        cg_ann = shutil.which(self.cg_annotate_bin)
                        if cg_ann:
                            ann = subprocess.run(
                                [cg_ann, "--auto=no", str(cg_out)],
                                capture_output=True,
                                text=True,
                                timeout=30,
                            )
                            if ann.returncode == 0:
                                hotspots = parse_cg_annotate(ann.stdout, top_k=top_hotspots)

                agg = sum_counters(case_counters)
                repeat_counters.append(agg)
                repeat_costs.append(agg.compute_cost(weights))
                repeat_wall_ms.append(rep_wall)

        cost_dets = [c.cost_det for c in repeat_costs]
        irs = [c.ir for c in repeat_costs]
        return ProfileResult(
            label=target.label,
            backend=self.backend_name,
            target_summary=target.summary(),
            repeats=repeats,
            num_inputs=len(cases),
            counters=repeat_counters[0],
            cost=repeat_costs[0],
            per_repeat_cost_det=cost_dets,
            per_repeat_ir=irs,
            per_repeat_wall_ms=repeat_wall_ms,
            cost_det_cv_pct=cv_pct(cost_dets),
            ir_cv_pct=cv_pct(irs),
            wall_cv_pct=cv_pct(repeat_wall_ms),
            cost_det_max_min_ratio=max_min_ratio(cost_dets),
            median_wall_ms=float(statistics.median(repeat_wall_ms)),
            exit_code=exit_code,
            stdout=last_stdout,
            stderr=last_stderr,
            hotspots=hotspots,
            metadata={
                "host_arch": platform.machine(),
                "aslr_disabled": bool(aslr_prefix),
                "valgrind_bin": valgrind,
            },
        )
