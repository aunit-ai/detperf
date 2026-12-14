"""Zero-dependency RL and coding-agent reward wrapper for DetPerf.

Combines DetPerf's SHA-256 fresh-input differential anti-gaming checker with
deterministic Cachegrind ``Cost_det`` profiling into a structured reward signal
suitable for TRL, VERL, GRPO, and autonomous code-optimization loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

from detperf.antigaming import (
    DifferentialChecker,
    DifferentialCheckResult,
    MatchMode,
    TestCase,
)
from detperf.cost import DEFAULT_WEIGHTS, CostWeights
from detperf.runner import (
    CachegrindRunner,
    ComparisonResult,
    ExecutionTarget,
    LocalCachegrindRunner,
    ProfileResult,
    RunnerError,
    compare_profiles,
)

RewardMode = Literal["speedup", "log_speedup", "speedup_delta"]
TargetLike = Union[ExecutionTarget, Path, str]


def _coerce_target(
    target: TargetLike,
    *,
    default_label: str,
    compile_flags: Optional[Sequence[str]] = None,
) -> ExecutionTarget:
    """Convert an ExecutionTarget, source file path, or inline C++ string to ExecutionTarget."""
    if isinstance(target, ExecutionTarget):
        return target
    if isinstance(target, Path):
        return ExecutionTarget.from_source(
            target,
            label=target.stem or default_label,
            compile_flags=compile_flags,
        )
    if isinstance(target, str):
        # Treat single-line existing file paths as source files; otherwise inline C++ source code.
        if "\n" not in target and "\r" not in target and len(target) < 512:
            candidate_path = Path(target)
            if candidate_path.is_file():
                return ExecutionTarget.from_source(
                    candidate_path,
                    label=candidate_path.stem or default_label,
                    compile_flags=compile_flags,
                )
        return ExecutionTarget.from_cpp_code(
            target,
            label=default_label,
            compile_flags=compile_flags,
        )
    raise TypeError(f"Unsupported target type: {type(target).__name__}")


def _target_cache_key(
    target: ExecutionTarget,
    profile_inputs: Optional[Sequence[str]],
    repeats: int,
    weights: CostWeights,
) -> Tuple[Any, ...]:
    source_sig: Any = None
    if target.source_path is not None:
        try:
            st = Path(target.source_path).stat()
            source_sig = (str(Path(target.source_path).resolve()), st.st_mtime_ns, st.st_size)
        except OSError:
            source_sig = str(target.source_path)
    return (
        target.label,
        tuple(target.command) if target.command is not None else None,
        source_sig,
        target.source_code,
        target.language,
        target.compiler,
        tuple(target.compile_flags),
        tuple(target.args),
        str(target.cwd) if target.cwd is not None else None,
        tuple(sorted(target.env.items())),
        tuple(profile_inputs) if profile_inputs is not None else None,
        repeats,
        weights,
    )


def _shape_verified_reward(
    speedup: float,
    *,
    reward_mode: RewardMode,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> float:
    if reward_mode == "speedup":
        value = float(speedup)
    elif reward_mode == "log_speedup":
        value = math.log(max(float(speedup), 1e-12))
    elif reward_mode == "speedup_delta":
        value = float(speedup) - 1.0
    else:
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")

    if clip_min is not None:
        value = max(float(clip_min), value)
    if clip_max is not None:
        value = min(float(clip_max), value)
    return value


def _build_cost_breakdown_dict(comparison: ComparisonResult) -> Dict[str, Any]:
    return {
        "reference": comparison.reference.cost.to_dict(),
        "candidate": comparison.candidate.cost.to_dict(),
        "reference_counters": comparison.reference.counters.to_dict(),
        "candidate_counters": comparison.candidate.counters.to_dict(),
        "speedups": {
            "Cost_det": round(comparison.speedup_cost_det, 6),
            "effective_Cost_det": round(comparison.effective_speedup_cost_det, 6),
            "Ir": round(comparison.speedup_ir, 6),
            "Ir_D1": round(comparison.speedup_ir_d1, 6),
            "Ir_D1_LL": round(comparison.speedup_ir_d1_ll, 6),
            "cachegrind_wall": round(comparison.speedup_wall, 6),
        },
        "counter_ratios_ref_over_cand": {
            k: (round(v, 6) if v is not None else None)
            for k, v in comparison.counter_ratios.items()
        },
        "determinism_cv_pct": {
            "reference": round(comparison.reference.cost_det_cv_pct, 6),
            "candidate": round(comparison.candidate.cost_det_cv_pct, 6),
        },
    }


@dataclass(frozen=True)
class RewardResult:
    """Structured reward output ready for TRL, VERL, GRPO, and agent loops."""

    reward: float
    speedup: float
    verified: bool
    gaming_detected: bool
    cost_breakdown: Dict[str, Any] = field(default_factory=dict)
    verdict: str = "VERIFIED"
    raw_speedup: Optional[float] = None
    reward_mode: RewardMode = "speedup"
    failure_categories: List[str] = field(default_factory=list)
    antigaming: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reward": round(float(self.reward), 6),
            "speedup": round(float(self.speedup), 6),
            "raw_speedup": (
                round(float(self.raw_speedup), 6) if self.raw_speedup is not None else None
            ),
            "verified": self.verified,
            "gaming_detected": self.gaming_detected,
            "verdict": self.verdict,
            "reward_mode": self.reward_mode,
            "failure_categories": list(self.failure_categories),
            "cost_breakdown": dict(self.cost_breakdown),
            "antigaming": dict(self.antigaming) if self.antigaming is not None else None,
            "error": self.error,
        }


class DetPerfReward:
    """Deterministic anti-gaming RL reward oracle backed by DetPerf Cost_det.

    Pipeline per candidate:
      1. Run Stage-1 (public) + Stage-2 (fresh) differential verification via
         ``DifferentialChecker``.
      2. If ``GAMING_DETECTED`` or verification fails, immediately clamp
         ``reward`` to ``gaming_penalty`` / ``failure_penalty`` (default ``0.0``)
         and clamp effective ``speedup`` to ``1.0`` without wasting Valgrind
         cycles (unless ``profile_on_failure=True``).
      3. For verified candidates, profile reference (cached across rollouts)
         and candidate under Cachegrind ``Cost_det`` and shape the scalar reward.
    """

    def __init__(
        self,
        runner: Optional[CachegrindRunner] = None,
        *,
        weights: CostWeights = DEFAULT_WEIGHTS,
        repeats: int = 2,
        reward_mode: RewardMode = "speedup",
        gaming_penalty: float = 0.0,
        failure_penalty: float = 0.0,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
        match_mode: MatchMode = "normalized_text",
        rtol: float = 1e-6,
        atol: float = 1e-9,
        check_timeout_seconds: float = 30.0,
        profile_timeout_seconds: float = 120.0,
        profile_on_failure: bool = False,
        cache_reference: bool = True,
        compile_flags: Optional[Sequence[str]] = None,
    ) -> None:
        if reward_mode not in ("speedup", "log_speedup", "speedup_delta"):
            raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
        if repeats < 1:
            raise ValueError("repeats must be >= 1")

        self.runner = runner if runner is not None else LocalCachegrindRunner()
        self.weights = weights
        self.repeats = repeats
        self.reward_mode: RewardMode = reward_mode
        self.gaming_penalty = float(gaming_penalty)
        self.failure_penalty = float(failure_penalty)
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.match_mode: MatchMode = match_mode
        self.rtol = rtol
        self.atol = atol
        self.check_timeout_seconds = check_timeout_seconds
        self.profile_timeout_seconds = profile_timeout_seconds
        self.profile_on_failure = profile_on_failure
        self.cache_reference = cache_reference
        self.compile_flags = list(compile_flags) if compile_flags is not None else None
        self._ref_cache: Dict[Tuple[Any, ...], ProfileResult] = {}

    def clear_cache(self) -> None:
        """Clear cached reference Cachegrind profiles."""
        self._ref_cache.clear()

    def _get_or_profile_reference(
        self,
        reference: ExecutionTarget,
        profile_inputs: Optional[Sequence[str]],
    ) -> ProfileResult:
        if not self.cache_reference:
            return self.runner.profile(
                reference,
                inputs=profile_inputs,
                repeats=self.repeats,
                weights=self.weights,
                timeout_seconds=self.profile_timeout_seconds,
            )
        key = _target_cache_key(reference, profile_inputs, self.repeats, self.weights)
        cached = self._ref_cache.get(key)
        if cached is not None:
            return cached
        prof = self.runner.profile(
            reference,
            inputs=profile_inputs,
            repeats=self.repeats,
            weights=self.weights,
            timeout_seconds=self.profile_timeout_seconds,
        )
        self._ref_cache[key] = prof
        return prof

    def _resolve_profile_inputs(
        self,
        profile_inputs: Optional[Sequence[str]],
        public_cases: Sequence[TestCase],
        fresh_cases: Sequence[TestCase],
    ) -> Optional[List[str]]:
        if profile_inputs is not None:
            return list(profile_inputs)
        if fresh_cases:
            return [fresh_cases[0].stdin]
        if public_cases:
            return [public_cases[0].stdin]
        return None

    def score(
        self,
        reference: TargetLike,
        candidate: TargetLike,
        *,
        public_cases: Optional[Sequence[TestCase]] = None,
        fresh_cases: Optional[Sequence[TestCase]] = None,
        fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
        auto_perturb_public: bool = False,
        seed_tag: str = "detperf-reward-v1",
        profile_inputs: Optional[Sequence[str]] = None,
    ) -> RewardResult:
        """Verify and score a single candidate against reference."""
        ref_target = _coerce_target(
            reference, default_label="reference", compile_flags=self.compile_flags
        )
        cand_target = _coerce_target(
            candidate, default_label="candidate", compile_flags=self.compile_flags
        )

        pub_list = list(public_cases or [])
        fresh_list = list(fresh_cases or [])
        if fresh_generator is not None:
            fresh_list.extend(fresh_generator())

        checker = DifferentialChecker(
            runner=self.runner,
            match_mode=self.match_mode,
            rtol=self.rtol,
            atol=self.atol,
            timeout_seconds=self.check_timeout_seconds,
        )

        ag_result: Optional[DifferentialCheckResult] = None
        if pub_list or fresh_list:
            try:
                ag_result = checker.check(
                    ref_target,
                    cand_target,
                    public_cases=pub_list,
                    fresh_cases=fresh_list,
                    auto_perturb_public=auto_perturb_public,
                    seed_tag=seed_tag,
                )
            except (RunnerError, RuntimeError, ValueError) as exc:
                return RewardResult(
                    reward=self.failure_penalty,
                    speedup=1.0,
                    verified=False,
                    gaming_detected=False,
                    cost_breakdown={},
                    verdict="FAILED",
                    raw_speedup=None,
                    reward_mode=self.reward_mode,
                    failure_categories=["checker_error"],
                    antigaming=None,
                    error=str(exc),
                )

        resolved_inputs = self._resolve_profile_inputs(profile_inputs, pub_list, fresh_list)

        # Short-circuit unverified candidates unless profiling on failure was explicitly requested.
        if ag_result is not None and not ag_result.passed_all and not self.profile_on_failure:
            penalty = self.gaming_penalty if ag_result.gaming_detected else self.failure_penalty
            return RewardResult(
                reward=penalty,
                speedup=1.0,
                verified=False,
                gaming_detected=ag_result.gaming_detected,
                cost_breakdown={},
                verdict=ag_result.verdict,
                raw_speedup=None,
                reward_mode=self.reward_mode,
                failure_categories=list(ag_result.failure_categories),
                antigaming=ag_result.to_dict(),
                error=None,
            )

        try:
            ref_prof = self._get_or_profile_reference(ref_target, resolved_inputs)
            cand_prof = self.runner.profile(
                cand_target,
                inputs=resolved_inputs,
                repeats=self.repeats,
                weights=self.weights,
                timeout_seconds=self.profile_timeout_seconds,
            )
        except (RunnerError, ValueError) as exc:
            gaming = bool(ag_result.gaming_detected) if ag_result is not None else False
            penalty = self.gaming_penalty if gaming else self.failure_penalty
            cats = list(ag_result.failure_categories) if ag_result is not None else []
            if "profile_error" not in cats:
                cats.append("profile_error")
            return RewardResult(
                reward=penalty,
                speedup=1.0,
                verified=False,
                gaming_detected=gaming,
                cost_breakdown={},
                verdict="GAMING_DETECTED" if gaming else "FAILED",
                raw_speedup=None,
                reward_mode=self.reward_mode,
                failure_categories=cats,
                antigaming=ag_result.to_dict() if ag_result is not None else None,
                error=str(exc),
            )

        comparison = compare_profiles(ref_prof, cand_prof, antigaming=ag_result)
        breakdown = _build_cost_breakdown_dict(comparison)
        raw_speedup = float(comparison.speedup_cost_det)
        gaming_detected = bool(ag_result.gaming_detected) if ag_result is not None else False
        verified = comparison.verified and ref_prof.exit_code == 0 and cand_prof.exit_code == 0

        if not verified:
            penalty = self.gaming_penalty if gaming_detected else self.failure_penalty
            cats = list(ag_result.failure_categories) if ag_result is not None else []
            if cand_prof.exit_code != 0 and f"runtime_error(exit={cand_prof.exit_code})" not in cats:
                cats.append(f"runtime_error(exit={cand_prof.exit_code})")
            verdict = ag_result.verdict if ag_result is not None else "FAILED"
            return RewardResult(
                reward=penalty,
                speedup=1.0,
                verified=False,
                gaming_detected=gaming_detected,
                cost_breakdown=breakdown,
                verdict=verdict,
                raw_speedup=raw_speedup,
                reward_mode=self.reward_mode,
                failure_categories=cats,
                antigaming=ag_result.to_dict() if ag_result is not None else None,
                error=None,
            )

        shaped = _shape_verified_reward(
            raw_speedup,
            reward_mode=self.reward_mode,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
        )
        return RewardResult(
            reward=shaped,
            speedup=raw_speedup,
            verified=True,
            gaming_detected=False,
            cost_breakdown=breakdown,
            verdict="VERIFIED",
            raw_speedup=raw_speedup,
            reward_mode=self.reward_mode,
            failure_categories=[],
            antigaming=ag_result.to_dict() if ag_result is not None else None,
            error=None,
        )

    def score_batch(
        self,
        reference: TargetLike,
        candidates: Sequence[TargetLike],
        *,
        public_cases: Optional[Sequence[TestCase]] = None,
        fresh_cases: Optional[Sequence[TestCase]] = None,
        fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
        auto_perturb_public: bool = False,
        seed_tag: str = "detperf-reward-v1",
        profile_inputs: Optional[Sequence[str]] = None,
    ) -> List[RewardResult]:
        """Score a batch of candidate rollouts against one shared reference."""
        resolved_fresh = list(fresh_cases or [])
        if fresh_generator is not None:
            resolved_fresh.extend(fresh_generator())
        return [
            self.score(
                reference,
                cand,
                public_cases=public_cases,
                fresh_cases=resolved_fresh,
                auto_perturb_public=auto_perturb_public,
                seed_tag=seed_tag,
                profile_inputs=profile_inputs,
            )
            for cand in candidates
        ]

    def __call__(
        self,
        reference: TargetLike,
        candidate: TargetLike,
        *,
        public_cases: Optional[Sequence[TestCase]] = None,
        fresh_cases: Optional[Sequence[TestCase]] = None,
        fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
        auto_perturb_public: bool = False,
        seed_tag: str = "detperf-reward-v1",
        profile_inputs: Optional[Sequence[str]] = None,
    ) -> RewardResult:
        """Callable alias for ``score(...)``."""
        return self.score(
            reference,
            candidate,
            public_cases=public_cases,
            fresh_cases=fresh_cases,
            fresh_generator=fresh_generator,
            auto_perturb_public=auto_perturb_public,
            seed_tag=seed_tag,
            profile_inputs=profile_inputs,
        )


def compute_reward(
    reference: TargetLike,
    candidate: TargetLike,
    *,
    public_cases: Optional[Sequence[TestCase]] = None,
    fresh_cases: Optional[Sequence[TestCase]] = None,
    fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
    auto_perturb_public: bool = False,
    seed_tag: str = "detperf-reward-v1",
    profile_inputs: Optional[Sequence[str]] = None,
    runner: Optional[CachegrindRunner] = None,
    weights: CostWeights = DEFAULT_WEIGHTS,
    repeats: int = 2,
    reward_mode: RewardMode = "speedup",
    gaming_penalty: float = 0.0,
    failure_penalty: float = 0.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    match_mode: MatchMode = "normalized_text",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    check_timeout_seconds: float = 30.0,
    profile_timeout_seconds: float = 120.0,
    profile_on_failure: bool = False,
    compile_flags: Optional[Sequence[str]] = None,
) -> RewardResult:
    """One-shot functional wrapper around :class:`DetPerfReward`."""
    oracle = DetPerfReward(
        runner=runner,
        weights=weights,
        repeats=repeats,
        reward_mode=reward_mode,
        gaming_penalty=gaming_penalty,
        failure_penalty=failure_penalty,
        clip_min=clip_min,
        clip_max=clip_max,
        match_mode=match_mode,
        rtol=rtol,
        atol=atol,
        check_timeout_seconds=check_timeout_seconds,
        profile_timeout_seconds=profile_timeout_seconds,
        profile_on_failure=profile_on_failure,
        cache_reference=False,
        compile_flags=compile_flags,
    )
    return oracle.score(
        reference,
        candidate,
        public_cases=public_cases,
        fresh_cases=fresh_cases,
        fresh_generator=fresh_generator,
        auto_perturb_public=auto_perturb_public,
        seed_tag=seed_tag,
        profile_inputs=profile_inputs,
    )
