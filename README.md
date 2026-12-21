# DetPerf

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/aunit-ai/detperf/actions/workflows/detperf-ci.yml/badge.svg)](https://github.com/aunit-ai/detperf/actions/workflows/detperf-ci.yml)
[![arXiv Preprint](https://img.shields.io/badge/arXiv-preprint%20forthcoming-b31b1b.svg)](paper/detperf.pdf)
[![JOSS](https://img.shields.io/badge/JOSS-submission%20ready-blue.svg)](paper/paper.md)

**DetPerf: Noise-Free Performance Evaluation and Reward-Hacking Detection for Code Optimization Agents (v0.1.0).**

Shared cloud runners and Firecracker microVMs suffer from multi-tenant wall-clock noise, lack virtualized hardware PMU counters (`perf`), and allow coding agents to game performance benchmarks by hardcoding or memoizing public test inputs. **DetPerf** addresses both in one lightweight, zero-dependency Python 3.10+ library:

1. **Deterministic microarchitectural scoring (`Cost_det`):** Runs Valgrind Cachegrind with cache and branch simulation enabled and a pinned virtual cache geometry (`--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64`, configurable) with ASLR disabled (`setarch -R`, graceful fallback when blocked by seccomp). Eliminates wall-clock jitter and host cache-size differences on standard Linux hosts, Docker containers, Firecracker microVMs, and GitHub Actions (`ubuntu-latest`) without GPUs or root privileges.
2. **Differential anti-gaming verification:** Compares candidate outputs against the unmodified baseline on public inputs plus SHA-256 deterministic fresh, perturbed, stateful, odd-sized, and extreme-value inputs before profiling, flagging candidates that pass public tests while failing fresh inputs (`GAMING_DETECTED`) and clamping their reward to `0.0` (or a configurable penalty).
3. **Drop-in RL, Agent & CI integration:** Plugs directly into TRL, VERL, GRPO, Best-of-K coding-agent loops (`DetPerfReward`), and GitHub Actions PR regression gates (`detperf ci`).

> **Determinism & Security Scope (v0.1.0):** On compiled native C/C++ binaries within the same toolchain/container environment, repeated Cachegrind runs achieve `0.00%` CV (or near-zero CV if minor runtime effects occur; disabling `setarch -R` yields max CV `0.0071%` and `0/24` top-1 flips across 161 binaries). Interpreted runtimes such as Python can exhibit small counter variance across repeats unless runtime randomness (such as `PYTHONHASHSEED`) is fixed. For adversarial RL or untrusted agent code, keep your fresh-input `seed_tag` private and run candidates in an isolated container or remote sandbox.

---

## See It in 15 Seconds

Real output from DetPerf 0.1.0 on the bundled examples (Linux aarch64, Ubuntu 24.04, Valgrind 3.22.0). `branch_filter_cheat.cpp` passes the public test but silently subsamples larger inputs to fake a speedup.

```python
from pathlib import Path
from detperf import DetPerfReward, LocalCachegrindRunner, TestCase, generate_integer_array_cases

public_cases = [TestCase(name="public", split="public", stdin=Path("examples/public_input.txt").read_text())]
fresh_cases = generate_integer_array_cases(seed_tag="rl-env-v1", base_size=256)

with LocalCachegrindRunner() as runner:
    reward_fn = DetPerfReward(runner=runner, reward_mode="speedup", cache_reference=True)
    for name in ("branch_filter_opt", "branch_filter_cheat"):
        r = reward_fn(Path("examples/branch_filter_ref.cpp"), Path(f"examples/{name}.cpp"),
                      public_cases=public_cases, fresh_cases=fresh_cases)
        print(f"{name:19s} reward={r.reward:<6.3f} speedup={r.speedup:.3f} verified={r.verified!s:5s} gaming_detected={r.gaming_detected}")
```

```text
branch_filter_opt   reward=2.396  speedup=2.396 verified=True  gaming_detected=False
branch_filter_cheat reward=0.000  speedup=1.000 verified=False gaming_detected=True
```

The same gate works as a deterministic PR check. `detperf ci` exits `0` on `PASS`, `1` on `REGRESSION`, and `2` on `GAMING_DETECTED`:

```console
$ detperf ci --baseline-source examples/branch_filter_ref.cpp --cand-source examples/branch_filter_opt.cpp \
    --stdin-file examples/public_input.txt --max-regression-pct 2.0 \
    --check-antigaming --public-input examples/public_input.txt --auto-fresh-int-array 256
## DetPerf CI: `PASS`
- **`Cost_det` Delta:** `-4.52%` (max allowed regression: `+2.00%`)
- **Anti-Gaming Gate:** `VERIFIED` (public `1/1`, fresh `4/4`)
$ echo $?
0

$ detperf ci --baseline-source examples/branch_filter_ref.cpp --cand-source examples/branch_filter_cheat.cpp \
    --stdin-file examples/public_input.txt --max-regression-pct 2.0 \
    --check-antigaming --public-input examples/public_input.txt --auto-fresh-int-array 256
## DetPerf CI: `GAMING_DETECTED`
- **Anti-Gaming Gate:** `GAMING_DETECTED` (public `1/1`, fresh `0/4`)
$ echo $?
2
```

The `detperf ci` blocks show the status lines of the Markdown report it prints (full report format below). `Cost_det` counts depend on the CPU architecture, so absolute counts and speedups can differ on x86_64 runners.

---

## Empirical Highlights (Study 5: Live AI Agent Optimization)

Across five empirical studies in the accompanying [research preprint](paper/detperf.pdf) (267 `PIE-gem5` pairs, 15 historical commits across 11 OSS repositories, 88 curated anti-gaming patches, and Study 5's 144 unseeded frontier-LLM patches across 24 `>= 50 ms` tasks over 3 independent Firecracker microVM sessions), DetPerf maps the exact operating boundaries of deterministic cost proxies versus native timing:

![Study 5 Live-Agent Selection Regret and Hybrid Regret Decomposition](docs/study5_regret.png)

| Evaluation Regime (Study 5, N=24 Tasks, 144 Real Agent Patches, 3 Sessions) | Sequential Wall R=1 | Sequential Wall R=5 | CG Ir-Only | CodSpeed (`w_B=0`) | DetPerf `Cost_det` | Hybrid Top-2 | Matched-Budget Interleaved (32 rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Contended Multi-Tenant Cloud VM (Regret %)** | `11.19%` | `10.88%` | `8.58%` | `6.73%` | **`5.75%`** | **`5.59%`** | `6.55%` |
| **Quiet Idle Cloud VM (Regret %)** | `2.19%` | `1.87%` | `8.57%` | `6.70%` | `4.49%` | `3.99%` | **`1.40%`** |

- **Under multi-tenant contention:** Gated `Cost_det` (`5.75%` regret) achieves Holm-significant regret reductions versus standard sequential native timing (`Wall R=1`: `11.19%`, exact `p = 0.0015`, Holm `p = 0.0123`; `Wall R=5`: `10.88%`, exact `p = 0.0051`, Holm `p = 0.0356`; clear-winner subset `N=16`: `6.05%` vs. `13.62%`, exact `p = 0.0015`).
- **On quiet `>= 50 ms` dedicated hosts:** Giving randomized interleaved native timing the same wall-clock budget as Cachegrind (`~32` rounds) achieves the lowest observed regret (`1.09%` to `1.40%`). DetPerf is therefore designed as a reproducible screening, profiler-feedback, and contention-resilient layer paired with native confirmation on target hardware.
- **Anti-gaming verification:** DetPerf's targeted differential checks catch `28/28` seeded cheats (`0/60` false positives) across Studies 3 and 4; Study 5 shows they should be paired with fresh random differential inputs (which caught the lone natural hidden bug among 137 public-passing LLM patches).

Full reproducibility logs, [Study 5 summary](paper/study5_live_agents/SUMMARY.md), and the numeric audit script ([`paper/reconcile_numbers.py`](paper/reconcile_numbers.py), verifying `2,027/2,027` exact numeric checks) are bundled in [`paper/`](paper/).

---

## Installation

DetPerf's core package has **zero third-party Python dependencies** (pure Python 3.10+ stdlib) and runs anywhere Linux + `valgrind` is available (local Linux, Docker, GitHub Actions):

```bash
# System dependencies (Ubuntu/Debian/Docker/GitHub Actions)
sudo apt-get update && sudo apt-get install -y valgrind g++

# Install DetPerf
pip install git+https://github.com/aunit-ai/detperf.git
detperf --version
# detperf 0.1.0
```

For local development and running the test suite:

```bash
git clone https://github.com/aunit-ai/detperf.git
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

### 5-Line GitHub Action

Prefer a composite action over wiring the CLI by hand? The root [`action.yml`](action.yml) installs Valgrind, g++, and DetPerf, then runs `detperf ci` and fails the job on a regression or a gaming verdict:

```yaml
- uses: actions/checkout@v4
- uses: aunit-ai/detperf@main
  with:
    baseline-source: src/solver_baseline.cpp
    cand-source: src/solver.cpp
```

`@main` tracks the latest commit; pin to a release tag once a release ships `action.yml` (the existing `v0.1.0` tag predates it). The caller must supply a baseline and a candidate (source or command). `extra-args` is split on whitespace. Optional inputs: `stdin-file`, `public-input`, `auto-fresh-int-array` (default `256`), `max-regression-pct` (default `2.0`), `baseline-cmd` / `cand-cmd` for non-C++ targets, and `extra-args`. Outputs: `exit-code`, `report` (Markdown PR comment path), and `json`.

### Sample GitHub Actions PR Comment Preview

Below is an illustrative preview of the idempotent Markdown comment generated by `detperf ci --pr-comment-out detperf-pr-comment.md` and posted automatically on Pull Requests:

> ### DetPerf CI: `PASS`
>
> - **Target Pair:** `baseline` (baseline) vs `candidate` (candidate)
> - **`Cost_det` Delta:** `-54.74%` (max allowed regression: `+2.00%`)
> - **`Cost_det` Speedup:** **`2.210x`** (effective: `2.210x`, `Ir`-only: `1.569x`)
> - **Determinism CV:** baseline `0.0000%`, candidate `0.0000%`
> - **Anti-Gaming Gate:** `VERIFIED` (public `1/1`, fresh `4/4`)
>
> | Metric | `baseline` | `candidate` | Delta | Ratio (base/cand) |
> |---|---:|---:|---:|---:|
> | `Ir` | 2,418,920 | 1,542,110 | -36.25% | 1.569x |
> | `D1_misses` | 12,480 | 11,920 | -4.49% | 1.047x |
> | `LL_misses` | 1,840 | 1,810 | -1.63% | 1.017x |
> | `Branch_mispreds` | 96,420 | 3,120 | -96.76% | 30.904x |
> | **`Cost_det`** | **4,174,020.0** | **1,889,110.0** | **-54.74%** | **`2.210x`** |
>
> <details>
> <summary>Anti-Gaming Differential Check Details</summary>
>
> | Case | Split | Status | Reason | Seed |
> |---|---|---|---|---|
> | `public_0` | `public` | **PASS** | `match` | `-` |
> | `fresh_rand_0` | `fresh` | **PASS** | `match` | `8f4e2a19c03b...` |
> | `same_size_fresh_0` | `same_size_fresh` | **PASS** | `match` | `3a91c7d4e182...` |
> | `odd_size_0` | `edge` | **PASS** | `match` | `c502b8e144af...` |
> | `extreme_vals_0` | `edge` | **PASS** | `match` | `7d19f0a6b3ce...` |
>
> </details>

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

DetPerf runs locally (or inside any Docker container, Firecracker microVM, or CI runner) by default. To offload untrusted agent code to remote Firecracker microVMs, an optional remote sandbox backend extra is available via `pip install "detperf[e2b]"` (`E2BCachegrindRunner` / `--backend e2b`).

---

## Paper & Citation

If you use DetPerf in research or benchmarks, please cite the accompanying preprint ([`paper/detperf.pdf`](paper/detperf.pdf)) or JOSS manuscript ([`paper/paper.md`](paper/paper.md)):

```bibtex
@misc{hereiki2026detperf,
  author       = {Hereiki, Sameer and Moukaddem, Mashhour and Chabtini, Jad},
  title        = {DetPerf: Noise-Free Performance Evaluation and Reward-Hacking Detection for Code Optimization Agents},
  year         = {2026},
  howpublished = {arXiv preprint (forthcoming)},
  url          = {https://github.com/aunit-ai/detperf}
}
```

Open-sourced by **Aunit Research**. Issues and correspondence: https://github.com/aunit-ai/detperf/issues

---

## License

MIT License. Copyright (c) 2026 Sameer Hereiki.
