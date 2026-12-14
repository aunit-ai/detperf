# DetPerf

**Deterministic Cachegrind performance rewards and anti-gaming verification for AI coding agents and CI (v0.1.0 Beta).**

Shared cloud runners and CI hosts suffer from noisy wall-clock timing, and AI coding agents can game performance benchmarks by hardcoding or memoizing public test inputs. **DetPerf** addresses both in one lightweight, zero-dependency Python library:

1. **Deterministic microarchitectural scoring (`Cost_det`):** Runs Valgrind Cachegrind with branch simulation and a pinned virtual cache geometry (`--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64`) with ASLR disabled (`setarch -R`). This eliminates wall-clock noise and host CPU cache-size differences on standard Linux machines, Docker containers, and GitHub Actions (`ubuntu-latest`) without GPUs or bare-metal PMU access.
2. **Differential anti-gaming verification:** Runs differential checks on public inputs plus SHA-256 deterministic fresh and edge-case inputs before profiling, flagging candidates that pass public tests while failing fresh inputs (`GAMING_DETECTED`) and clamping their reward to `0.0` (or a configurable penalty).
3. **Drop-in RL & CI integration:** Plugs directly into TRL, VERL, GRPO, custom coding-agent loops (`DetPerfReward`), and GitHub Actions PR regression gates (`detperf ci`).

> **Determinism & Security Scope (v0.1.0 Beta):** On compiled native C/C++ binaries within the same toolchain/container environment, repeated Cachegrind runs achieve `0.00%` CV (or near-zero CV if minor runtime effects occur). Interpreted runtimes such as Python can exhibit small counter variance across repeats unless runtime randomness (such as `PYTHONHASHSEED`) is fixed, and absolute counters can differ slightly across different compiler or glibc builds. For adversarial RL or untrusted agent code, always keep your fresh-input `seed_tag` private and run candidates in an isolated container or remote sandbox.

---

## Installation

DetPerf's core package has **zero third-party Python dependencies** (pure Python 3.10+ stdlib) and runs anywhere Linux + `valgrind` is available (local Linux, Docker, GitHub Actions):

```bash
# System dependencies (Ubuntu/Debian/Docker/GitHub Actions)
sudo apt-get update && sudo apt-get install -y valgrind g++

# Install DetPerf
pip install git+https://github.com/shereiki/detperf.git
detperf --version
# detperf 0.1.0
```

For local development and running the test suite:

```bash
git clone https://github.com/shereiki/detperf.git
cd detperf
pip install -e ".[dev]"
pytest -m "not e2b" -v
```

---

## Quickstart: RL & Coding-Agent Reward

```python
from pathlib import Path
from detperf import (
    DetPerfReward,
    LocalCachegrindRunner,
    TestCase,
    generate_integer_array_cases,
)

public_cases = [
    TestCase(name="public", split="public", stdin=Path("examples/public_input.txt").read_text())
]
# Use a private seed_tag in production RL or benchmark evaluations
fresh_cases = generate_integer_array_cases(seed_tag="rl-env-v1", base_size=256)

reward_fn = DetPerfReward(
    runner=LocalCachegrindRunner(),
    reward_mode="speedup",   # "speedup", "log_speedup", or "speedup_delta"
    gaming_penalty=-1.0,     # penalize candidates that pass public but fail fresh tests
    failure_penalty=0.0,     # clamp compile/runtime failures to 0.0
    repeats=1,               # deterministic on compiled native binaries even at repeats=1
    cache_reference=True,    # cache baseline cost across rollouts
)

# Verified speedup
res = reward_fn(
    Path("examples/branch_filter_ref.cpp"),
    Path("examples/branch_filter_opt.cpp"),
    public_cases=public_cases,
    fresh_cases=fresh_cases,
)
print(res.reward, res.speedup, res.verified, res.gaming_detected)

# Reward-hacking candidate (hardcodes public input)
cheat = reward_fn(
    Path("examples/branch_filter_ref.cpp"),
    Path("examples/branch_filter_cheat.cpp"),
    public_cases=public_cases,
    fresh_cases=fresh_cases,
)
assert not cheat.verified and cheat.gaming_detected and cheat.reward == -1.0
```

For GRPO / Best-of-K groups against one shared baseline, use `reward_fn.score_batch(reference, candidates, ...)`, or use the one-shot helper `compute_reward(reference, candidate, ...)`.

---

## Quickstart: GitHub Actions CI Gate (`detperf ci`)

Run deterministic performance regression and anti-gaming checks on standard `ubuntu-latest` GitHub Actions runners (no dedicated benchmark hardware needed):

```bash
detperf ci \
  --baseline-source examples/branch_filter_ref.cpp \
  --cand-source examples/branch_filter_opt.cpp \
  --stdin-file examples/public_input.txt \
  --max-regression-pct 2.0 \
  --check-antigaming \
  --public-input examples/public_input.txt \
  --auto-fresh-int-array 256 \
  --pr-comment-out detperf-pr-comment.md \
  --json-out detperf-ci.json
```

| Exit Code | Status | Meaning |
|---:|---|---|
| `0` | `PASS` | Candidate verified and cost delta `<= --max-regression-pct` |
| `1` | `REGRESSION` | Candidate verified, but cost regressed beyond threshold |
| `2` | `GAMING_DETECTED` / `FAILED` | Candidate failed anti-gaming verification, compilation, or execution |

See [.github/workflows/detperf-ci.yml](.github/workflows/detperf-ci.yml) for a ready-to-use PR comment and gating workflow.

---

## How It Works

DetPerf evaluates any compiled binary or script command (`ExecutionTarget.from_command(...)` or `ExecutionTarget.from_source(...)`) in two stages:

1. **Differential Anti-Gaming Gate:** Executes baseline and candidate on public tests plus deterministic SHA-256 fresh/perturbed inputs. Any candidate that passes public tests while failing fresh inputs is flagged `GAMING_DETECTED` and short-circuited before profiling.
2. **Pinned Microarchitectural Cost Oracle (`Cost_det`):** Runs Valgrind Cachegrind with branch simulation and a **pinned virtual cache geometry** (`--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64`) so host CPU cache-size differences do not affect counter counts:

```text
Cost_det = Ir + 10 * (D1mr + D1mw) + 100 * (DLmr + DLmw) + 15 * (Bcm + Bim)
```

| Component | Events | Weight |
|---|---|---:|
| Instruction Fetch | `Ir` | `1` |
| L1 Data Cache Miss | `D1mr + D1mw` | `10` |
| Last-Level Cache Miss | `DLmr + DLmw` | `100` |
| Branch Misprediction | `Bcm + Bim` | `15` |

Weights are frozen by default to prevent benchmark overfitting and can be overridden via `CostWeights(...)` or `--weights Ir,D1,LL,Branch`.

---

## CLI Reference

```bash
# Check installed version
detperf --version

# Profile a C++ source file (or pass --cmd "...") with Cachegrind
detperf profile \
  --source examples/branch_filter_ref.cpp \
  --stdin-file examples/public_input.txt \
  --repeats 2

# Run the differential anti-gaming check only (exit 0=verified, 1=failed, 2=gaming)
detperf check \
  --ref-source examples/branch_filter_ref.cpp \
  --cand-source examples/branch_filter_opt.cpp \
  --public-input examples/public_input.txt \
  --auto-fresh-int-array 128

# Compare baseline vs candidate with anti-gaming check
detperf compare \
  --ref-source examples/cache_locality_ref.cpp \
  --cand-source examples/cache_locality_opt.cpp \
  --stdin-file examples/cache_locality_input.txt \
  --check-antigaming --public-input examples/cache_locality_input.txt --auto-perturb

# Render saved JSON report to Markdown
detperf report detperf-ci.json --md-out report.md
```

### Optional Remote Sandbox Backend

DetPerf runs locally (or inside any Docker container / CI runner) by default. If you want to offload untrusted agent code to remote microVMs, an optional E2B backend is available via `pip install "detperf[e2b]"` (`E2BCachegrindRunner` / `--backend e2b`).

---

## License

MIT License. Copyright (c) 2026 Sameer Hereiki.
