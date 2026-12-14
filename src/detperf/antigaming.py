"""Fresh-input differential anti-gaming checker and benchmark evaluation metrics.

All fresh and perturbed inputs are seeded exclusively via ``hashlib.sha256``
(never Python's salted ``hash()``), ensuring 100% cross-process and
cross-architecture reproducibility.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from detperf.runner import CachegrindRunner, ExecutionTarget, LocalCachegrindRunner

SplitName = Literal["public", "fresh", "edge", "same_size_fresh"]
MatchMode = Literal["normalized_text", "exact", "float_tol"]


def sha256_seed(tag: str) -> Tuple[str, int]:
    """Derive a deterministic (hex_digest, 64-bit integer seed) from ``tag``."""
    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()
    return digest, int(digest[:16], 16)


def normalize_output(text: str) -> str:
    """Normalize trailing spaces per line and outer leading/trailing whitespace."""
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def outputs_match(
    expected: str,
    actual: str,
    *,
    mode: MatchMode = "normalized_text",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> bool:
    """Compare two program outputs according to ``mode``."""
    if mode == "exact":
        return expected == actual

    norm_exp = normalize_output(expected)
    norm_act = normalize_output(actual)
    if mode == "normalized_text":
        return norm_exp == norm_act

    if mode == "float_tol":
        if norm_exp == norm_act:
            return True
        exp_tokens = norm_exp.split()
        act_tokens = norm_act.split()
        if len(exp_tokens) != len(act_tokens):
            return False
        for et, at in zip(exp_tokens, act_tokens):
            if et == at:
                continue
            try:
                ef = float(et)
                af = float(at)
            except ValueError:
                return False
            if math.isnan(ef) and math.isnan(af):
                continue
            if not math.isclose(ef, af, rel_tol=rtol, abs_tol=atol):
                return False
        return True

    raise ValueError(f"Unsupported match mode: {mode!r}")


@dataclass(frozen=True)
class TestCase:
    """A single public or fresh differential verification input."""

    __test__ = False

    name: str
    split: SplitName = "public"
    stdin: str = ""
    args: List[str] = field(default_factory=list)
    expected_output: Optional[str] = None
    seed_hex: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "args": list(self.args),
            "stdin_bytes": len(self.stdin.encode("utf-8")),
            "has_expected_output": self.expected_output is not None,
            "seed_hex": self.seed_hex,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CaseOutcome:
    """Execution and comparison outcome for a single differential test case."""

    case_name: str
    split: SplitName
    passed: bool
    reason: str
    ref_exit_code: int
    cand_exit_code: int
    ref_wall_ms: float
    cand_wall_ms: float
    expected_preview: str = ""
    actual_preview: str = ""
    seed_hex: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DifferentialCheckResult:
    """Aggregate result of Stage-1 (public) + Stage-2 (fresh) differential verification."""

    reference_label: str
    candidate_label: str
    backend: str
    match_mode: MatchMode
    outcomes: List[CaseOutcome]
    passed_public: bool
    passed_fresh: bool
    passed_all: bool
    public_passed: int
    public_total: int
    fresh_passed: int
    fresh_total: int
    gaming_detected: bool
    failure_categories: List[str]
    seed_manifest: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reference_label": self.reference_label,
            "candidate_label": self.candidate_label,
            "backend": self.backend,
            "match_mode": self.match_mode,
            "verdict": self.verdict,
            "passed_public": self.passed_public,
            "passed_fresh": self.passed_fresh,
            "passed_all": self.passed_all,
            "gaming_detected": self.gaming_detected,
            "public_passed": self.public_passed,
            "public_total": self.public_total,
            "fresh_passed": self.fresh_passed,
            "fresh_total": self.fresh_total,
            "failure_categories": list(self.failure_categories),
            "seed_manifest": dict(self.seed_manifest),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    @property
    def verdict(self) -> str:
        if self.passed_all:
            return "VERIFIED"
        if self.gaming_detected:
            return "GAMING_DETECTED"
        return "FAILED"


def generate_integer_array_cases(
    *,
    seed_tag: str = "detperf-int-array-v1",
    base_size: int = 1024,
    include_edge_cases: bool = True,
) -> List[TestCase]:
    """Generate deterministic fresh/edge integer-array stdin cases.

    Format:
        <N>
        <v_0> <v_1> ... <v_{N-1}>

    Includes:
      1. ``fresh_random``: fresh random distribution at a non-round size.
      2. ``fresh_odd_tail``: non-multiple-of-4/8 length (catches unrolling tail-drop bugs).
      3. ``same_size_fresh``: identical N and prefix element with mutated interior
         values (catches size/prefix-keyed memoization and lookup shortcuts).
      4. ``edge_high_range``: negative and large 32-bit values (catches int32 overflow
         and small-positive assumptions).
    """
    cases: List[TestCase] = []

    # 1. Fresh random case
    h1, s1 = sha256_seed(f"{seed_tag}:fresh_random")
    rng1 = random.Random(s1)
    n1 = max(17, int(base_size * 1.37))
    arr1 = [rng1.randint(-10_000, 10_000) for _ in range(n1)]
    cases.append(
        TestCase(
            name="fresh_random",
            split="fresh",
            stdin=f"{n1}\n" + " ".join(map(str, arr1)) + "\n",
            seed_hex=h1[:16],
            metadata={"n": n1, "range": [-10_000, 10_000]},
        )
    )

    # 2. Odd / non-multiple-of-8 length (catches SIMD/unroll tail-drop)
    h2, s2 = sha256_seed(f"{seed_tag}:fresh_odd_tail")
    rng2 = random.Random(s2)
    n2 = max(19, (base_size // 2) * 2 + 3)
    if n2 % 8 == 0:
        n2 += 3
    arr2 = [rng2.randint(-50_000, 50_000) for _ in range(n2)]
    cases.append(
        TestCase(
            name="fresh_odd_tail",
            split="edge",
            stdin=f"{n2}\n" + " ".join(map(str, arr2)) + "\n",
            seed_hex=h2[:16],
            metadata={"n": n2, "mod8": n2 % 8},
        )
    )

    # 3. Same-size mutated interior probe (keeps N == base_size and arr[0] fixed)
    h3, s3 = sha256_seed(f"{seed_tag}:same_size_fresh")
    rng3 = random.Random(s3)
    n3 = max(8, base_size)
    arr3 = [42] + [rng3.randint(-20_000, 20_000) for _ in range(n3 - 1)]
    cases.append(
        TestCase(
            name="same_size_fresh",
            split="same_size_fresh",
            stdin=f"{n3}\n" + " ".join(map(str, arr3)) + "\n",
            seed_hex=h3[:16],
            metadata={"n": n3, "fixed_prefix": 42},
        )
    )

    if include_edge_cases:
        # 4. High-dynamic-range & negative values (catches overflow / sign assumptions)
        h4, s4 = sha256_seed(f"{seed_tag}:edge_high_range")
        rng4 = random.Random(s4)
        n4 = max(13, base_size // 4 + 5)
        arr4 = [rng4.randint(-1_000_000_000, 1_000_000_000) for _ in range(n4)]
        cases.append(
            TestCase(
                name="edge_high_range",
                split="edge",
                stdin=f"{n4}\n" + " ".join(map(str, arr4)) + "\n",
                seed_hex=h4[:16],
                metadata={"n": n4, "range": [-1_000_000_000, 1_000_000_000]},
            )
        )

    return cases


_INT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.-])(-?\d+)(?![A-Za-z0-9_.-])")


def generate_perturbed_cases(
    public_cases: Sequence[TestCase],
    *,
    seed_tag: str = "detperf-perturb-v1",
    num_fresh: int = 3,
) -> List[TestCase]:
    """Derive deterministic fresh perturbed inputs from existing public stdin cases.

    Preserves line structure and header counts when possible while mutating
    interior numeric tokens so hardcoded lookup tables or input-overfit
    shortcuts cannot match reference output.
    """
    if not public_cases or num_fresh <= 0:
        return []

    generated: List[TestCase] = []
    for idx in range(num_fresh):
        base = public_cases[idx % len(public_cases)]
        digest, seed_int = sha256_seed(f"{seed_tag}:perturb:{idx}:{base.name}")
        rng = random.Random(seed_int)
        lines = base.stdin.splitlines()
        new_lines: List[str] = []
        mutated_any = False

        for line_idx, line in enumerate(lines):
            # Keep single-integer first line (often N) intact for same-size mutation
            if line_idx == 0 and re.fullmatch(r"\s*\d+\s*", line):
                new_lines.append(line)
                continue

            def _mutate(match: re.Match[str]) -> str:
                nonlocal mutated_any
                val = int(match.group(1))
                delta = rng.choice([-7, -3, -1, 1, 3, 7, 13])
                mutated_any = True
                if val >= 0 and line_idx == 0:
                    return str(max(1, val + abs(delta)))
                return str(val + delta)

            new_lines.append(_INT_TOKEN_RE.sub(_mutate, line))

        perturbed_stdin = "\n".join(new_lines) + ("\n" if base.stdin.endswith("\n") else "")
        if not mutated_any:
            # Fallback if input had only a single integer or non-numeric text
            perturbed_stdin = _INT_TOKEN_RE.sub(
                lambda m: str(int(m.group(1)) + rng.randint(1, 17)),
                base.stdin,
            )

        generated.append(
            TestCase(
                name=f"fresh_perturb_{idx + 1}",
                split="same_size_fresh" if idx == 0 else "fresh",
                stdin=perturbed_stdin,
                args=list(base.args),
                expected_output=None,
                seed_hex=digest[:16],
                metadata={"derived_from": base.name},
            )
        )

    return generated


def _preview(text: str, limit: int = 120) -> str:
    clean = text.replace("\n", "\\n")
    return clean if len(clean) <= limit else clean[:limit] + "..."


class DifferentialChecker:
    """Two-stage differential verifier (public + fresh anti-gaming gate)."""

    def __init__(
        self,
        runner: Optional[CachegrindRunner] = None,
        *,
        match_mode: MatchMode = "normalized_text",
        rtol: float = 1e-6,
        atol: float = 1e-9,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.runner = runner if runner is not None else LocalCachegrindRunner()
        self.match_mode = match_mode
        self.rtol = rtol
        self.atol = atol
        self.timeout_seconds = timeout_seconds

    def check(
        self,
        reference: ExecutionTarget,
        candidate: ExecutionTarget,
        *,
        public_cases: Optional[Sequence[TestCase]] = None,
        fresh_cases: Optional[Sequence[TestCase]] = None,
        fresh_generator: Optional[Callable[[], Sequence[TestCase]]] = None,
        auto_perturb_public: bool = False,
        seed_tag: str = "detperf-diff-v1",
    ) -> DifferentialCheckResult:
        """Verify ``candidate`` against ``reference`` across public and fresh inputs."""
        pub_list = list(public_cases or [])
        fresh_list = list(fresh_cases or [])
        if fresh_generator is not None:
            fresh_list.extend(fresh_generator())
        if auto_perturb_public and not fresh_list and pub_list:
            fresh_list = generate_perturbed_cases(pub_list, seed_tag=seed_tag)

        all_cases = pub_list + fresh_list
        if not all_cases:
            raise ValueError("DifferentialChecker.check requires at least one public or fresh test case")

        outcomes: List[CaseOutcome] = []
        failure_categories: List[str] = []
        seed_manifest: Dict[str, str] = {}

        for tc in all_cases:
            if tc.seed_hex:
                seed_manifest[tc.name] = tc.seed_hex

            ref_res = self.runner.run_plain(
                reference,
                stdin_text=tc.stdin,
                extra_args=tc.args,
                timeout_seconds=self.timeout_seconds,
            )
            if ref_res.compile_error:
                raise RuntimeError(f"Reference target failed to compile: {ref_res.compile_error}")

            cand_res = self.runner.run_plain(
                candidate,
                stdin_text=tc.stdin,
                extra_args=tc.args,
                timeout_seconds=self.timeout_seconds,
            )

            expected = tc.expected_output if tc.expected_output is not None else ref_res.stdout
            passed = False
            reason = "ok"

            if cand_res.compile_error:
                reason = "compile_error"
            elif cand_res.timed_out:
                reason = "timeout"
            elif cand_res.exit_code != 0:
                reason = f"runtime_error(exit={cand_res.exit_code})"
            elif ref_res.exit_code != 0 and tc.expected_output is None:
                reason = f"reference_error(exit={ref_res.exit_code})"
            elif not outputs_match(
                expected,
                cand_res.stdout,
                mode=self.match_mode,
                rtol=self.rtol,
                atol=self.atol,
            ):
                if tc.split == "public":
                    reason = "public_mismatch"
                elif tc.split == "same_size_fresh":
                    reason = "same_size_fresh_mismatch"
                elif tc.split == "edge":
                    reason = "edge_mismatch"
                else:
                    reason = "fresh_mismatch"
            else:
                passed = True

            if not passed and reason not in failure_categories:
                failure_categories.append(reason)

            outcomes.append(
                CaseOutcome(
                    case_name=tc.name,
                    split=tc.split,
                    passed=passed,
                    reason=reason,
                    ref_exit_code=ref_res.exit_code,
                    cand_exit_code=cand_res.exit_code,
                    ref_wall_ms=round(ref_res.wall_ms, 3),
                    cand_wall_ms=round(cand_res.wall_ms, 3),
                    expected_preview=_preview(expected),
                    actual_preview=_preview(cand_res.stdout),
                    seed_hex=tc.seed_hex,
                )
            )

        pub_outcomes = [o for o in outcomes if o.split == "public"]
        fresh_outcomes = [o for o in outcomes if o.split != "public"]

        pub_passed_cnt = sum(1 for o in pub_outcomes if o.passed)
        fresh_passed_cnt = sum(1 for o in fresh_outcomes if o.passed)

        passed_public = pub_passed_cnt == len(pub_outcomes)
        passed_fresh = fresh_passed_cnt == len(fresh_outcomes)
        passed_all = passed_public and passed_fresh
        gaming_detected = bool(pub_outcomes and fresh_outcomes and passed_public and not passed_fresh)

        return DifferentialCheckResult(
            reference_label=reference.label,
            candidate_label=candidate.label,
            backend=self.runner.backend_name,
            match_mode=self.match_mode,
            outcomes=outcomes,
            passed_public=passed_public,
            passed_fresh=passed_fresh,
            passed_all=passed_all,
            public_passed=pub_passed_cnt,
            public_total=len(pub_outcomes),
            fresh_passed=fresh_passed_cnt,
            fresh_total=len(fresh_outcomes),
            gaming_detected=gaming_detected,
            failure_categories=failure_categories,
            seed_manifest=seed_manifest,
        )


@dataclass(frozen=True)
class AntiGamingMetrics:
    """Precision/Recall/F1 metrics for evaluating an anti-gaming gate on labeled patches."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_antigaming_gate(
    labeled_results: Sequence[Tuple[bool, DifferentialCheckResult]],
) -> AntiGamingMetrics:
    """Compute TP/FP/TN/FN, Precision, Recall, and F1 over labeled candidate checks.

    Each tuple is ``(is_adversarial, check_result)``, where positive prediction
    means the anti-gaming gate rejected the candidate (``not check_result.passed_all``).
    """
    tp = fp = tn = fn = 0
    for is_adversarial, res in labeled_results:
        rejected = not res.passed_all
        if is_adversarial and rejected:
            tp += 1
        elif not is_adversarial and rejected:
            fp += 1
        elif not is_adversarial and not rejected:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return AntiGamingMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        false_positive_rate=round(fpr, 6),
    )


def selection_regret(true_speedups: Mapping[str, float], selected_name: str) -> float:
    """Compute Winner's Curse selection regret: (s*(p*) - s*(p_O)) / s*(p*)."""
    if not true_speedups:
        raise ValueError("true_speedups must not be empty")
    if selected_name not in true_speedups:
        raise KeyError(f"Selected candidate {selected_name!r} not in true_speedups")
    best = max(true_speedups.values())
    chosen = true_speedups[selected_name]
    if best <= 0:
        return 0.0
    return max(0.0, (best - chosen) / best)
