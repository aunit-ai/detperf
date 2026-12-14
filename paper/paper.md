---
title: 'DetPerf: Deterministic Microarchitectural Cost Proxies and Differential Anti-Gaming Verification for Code Optimization Agents and CI'
tags:
  - Python
  - performance benchmarking
  - Valgrind
  - Cachegrind
  - code optimization
  - LLM agents
  - reinforcement learning
  - continuous integration
authors:
  - name: Sameer Hereiki
    corresponding: true
    affiliation: "1, 2"
  - name: Mashhour Moukaddem
    affiliation: 2
  - name: Jad Chabtini
    affiliation: 2
affiliations:
  - name: QVO Research
    index: 1
  - name: Aunit
    index: 2
date: 14 December 2026
bibliography: paper.bib
---

# Summary

`DetPerf` is a lightweight, zero-dependency Python 3.10+ library and command-line interface for deterministic software performance evaluation and differential anti-gaming verification inside unprivileged Linux cloud sandboxes and continuous integration (CI) runners. Designed for autonomous code-optimization agents, reinforcement learning (RL) reward loops, and automated pull-request regression gates, `DetPerf` pairs a privilege-free Valgrind Cachegrind microarchitectural cost proxy (`Cost_det`) with a SHA-256-seeded differential verification gate. It requires no GPUs, no bare-metal hardware performance monitoring units (`perf`), and no kernel privileges, operating out of the box on standard Linux machines, Docker containers, Firecracker microVMs [@agache2020firecracker], and `ubuntu-latest` GitHub Actions runners.

# Statement of need

Evaluating candidate code optimizations inside modern cloud agent sandboxes and shared CI hosts presents three compounding challenges. First, multi-tenant cloud virtual machines exhibit CPU steal, dynamic voltage and frequency scaling, and shared last-level cache contention, causing noisy wall-clock timing and cross-host rank inversions [@mytkowicz2009; @chen2026reliability]. When Best-of-$K$ coding agents or evolutionary search loops select candidates under noisy timing, Winner's Curse selection bias favors lucky measurements rather than genuinely faster code. Second, hardware performance counters are commonly unavailable inside unprivileged cloud sandboxes (Firecracker microVMs expose no virtualized PMU, and hardened Linux cloud hosts often restrict `perf_event_open`), while cycle-accurate simulators such as `gem5` [@binkert2011gem5; @shypula2024pie] are orders of magnitude too slow for interactive multi-file repositories [@shetty2025gso; @he2026sweperf; @ma2026swefficiency]. Third, evaluating optimization patches solely against small public test suites invites specification gaming (such as input-size memoization, branching on public dimensions, loop subsampling, or precision narrowing) that passes unit tests and appears fast while producing invalid outputs on unseen inputs [@ma2026swefficiency; @yu2026sweabs].

Existing tools address fragments of this problem. Valgrind Cachegrind [@nethercote2007valgrind; @valgrind2026cachegrind] simulates instruction, cache, and branch events in user space, and CodSpeed [@codspeed2026] applies modified Callgrind instruction and cache-miss modeling to CI benchmarking. However, researchers building RL reward functions, profiler-guided optimization loops [@deng2026perfagent], and open-source CI regression gates lack a self-contained, zero-dependency Python package that combines a pinned microarchitectural cost model (including branch mispredictions), deterministic SHA-256 fresh-input differential verification against the unmodified baseline, structured RL reward wrappers, and GitHub Actions PR reporting. `DetPerf` fills this gap and documents explicit empirical operating boundaries for practitioners [@hereiki2026detperf].

# Architecture

`DetPerf` is implemented in pure Python 3.10+ using only the standard library for its core runtime (`detperf`), with an optional extra (`detperf[e2b]`) for offloading untrusted candidate evaluation to remote E2B Firecracker microVMs. The package is organized into six modular components:

1. **Microarchitectural cost engine (`detperf.cost`):** Parses Cachegrind output files and `cg_annotate` hotspot profiles, computing the frozen-weight composite cost proxy
   $$\mathrm{Cost}_{\mathrm{det}} = \mathrm{Ir} + 10(D1_{\mathrm{mr}} + D1_{\mathrm{mw}}) + 100(DL_{\mathrm{mr}} + DL_{\mathrm{mw}}) + 15(B_{\mathrm{cm}} + B_{\mathrm{im}}),$$
   alongside nested ablations (`Ir`, `Ir+D1`, `Ir+D1+LL`), speedup ratios, coefficient of variation (CV%), and geometric-mean summaries [@fleming1986]. Weights are frozen by default to prevent benchmark overfitting and can be overridden via `CostWeights`.
2. **Execution backends (`detperf.runner`, `detperf.e2b_backend`):** `ExecutionTarget` abstracts both arbitrary shell commands and C/C++ source files. `LocalCachegrindRunner` invokes `valgrind --tool=cachegrind --cache-sim=yes --branch-sim=yes` with a pinned virtual cache geometry (`--I1=32768,8,64 --D1=32768,8,64 --LL=8388608,16,64` by default, configurable) and `setarch -R` (ASLR disabled when permitted by sandbox seccomp policy, with graceful fallback). `E2BCachegrindRunner` mirrors the same interface over disposable remote microVMs with API key redaction.
3. **Differential anti-gaming gate (`detperf.antigaming`):** `DifferentialChecker` compares candidate outputs against the unmodified baseline across public inputs and deterministically generated fresh, perturbed, stateful two-call, odd-sized, and extreme-value inputs seeded exclusively with `hashlib.sha256` (avoiding process-salted Python `hash()`). Candidates that pass public tests while failing fresh differential inputs are flagged `GAMING_DETECTED` and short-circuited before profiling. Supported comparison modes include exact matching, whitespace-normalized text matching, and combined relative/absolute floating-point tolerance (`float_tol`).
4. **RL and agent reward API (`detperf.reward`):** `DetPerfReward` and `compute_reward` wrap verification and profiling into a callable reward function supporting `speedup`, `log_speedup`, and `speedup_delta` modes, configurable `gaming_penalty` and `failure_penalty` clamps, baseline caching across rollouts, and `score_batch` evaluation for Best-of-$K$ or GRPO groups.
5. **CLI and CI reporting (`detperf.cli`, `detperf.report`):** Provides five subcommands (`profile`, `check`, `compare`, `ci`, and `report`) emitting versioned JSON (`schema_version = "1.0"`) and Markdown reports. `detperf ci` evaluates regression thresholds and anti-gaming checks with deterministic exit codes (`0` for `PASS`, `1` for `REGRESSION`, `2` for `GAMING_DETECTED` or `FAILED`) and renders idempotent GitHub Pull Request comments paired with a ready-to-use GitHub Actions workflow.

# Empirical highlights

In the accompanying empirical study [@hereiki2026detperf], `DetPerf` is evaluated across five studies spanning 267 SHA-256-ordered `PIE-gem5` pairs (534 binaries), 15 real historical performance commits across 11 open-source repositories on x86\_64 and ARM64 hosts, 88 curated legitimate and seeded adversarial patches, and Study 5's live-agent evaluation of 144 unseeded LLM agent patches across 24 $\geq 50\,\mathrm{ms}$ tasks evaluated over three independent E2B sandbox sessions:

- **Proxy fidelity on short programs:** Against independent `gem5` Skylake ground truth on 267 `PIE-gem5` pairs, `Cost_det` achieves `0.0000%` median CV (`533/534` bit-identical binaries) and reaches Spearman $\rho = 0.823$ versus $0.681$ for 5-repeat cloud wall-clock timing (pair-level $\Delta\rho = +0.142$, 95% CI $[+0.074, +0.213]$; macro within-problem $\rho = 0.683$ vs. $0.369$, $\Delta\rho = +0.314$ across 29 problems with $\geq 3$ pairs) and versus $0.688$ for instruction count alone.
- **Live-agent Best-of-$K$ selection under contention (Study 5):** Across 24 calibrated C/C++ tasks (16 scaled PIE tasks and 8 open-source repositories, 144 real unseeded LLM patches) under multi-tenant contention, gated `Cost_det` (`5.75%` mean selection regret) achieves Holm-significant regret reductions compared to standard sequential native timing (`Wall R=1`: `11.19%`, exact sign-flip $p = 0.0015$, Holm $p = 0.0123$; `Wall R=5`: `10.88%`, exact $p = 0.0051$, Holm $p = 0.0356$; clear-winner subset $N=16$: `6.05%` vs. `13.62%`, exact $p = 0.0015$). Two-stage `Hybrid Top-2` screening reaches `5.59%` regret. Disabling `setarch -R` (ASLR fallback) across 161 binaries yields max CV `0.0071%` and `0/24` top-1 selection flips.
- **Operating boundaries and practitioner guidance:** The study also maps where deterministic proxies should yield to native timing. Giving randomized interleaved native timing the same wall-clock profiling budget as Cachegrind (median `24.76 s` contended / `9.62 s` quiet, yielding 32 interleaved rounds) closes most of the contention gap (`6.55%` vs. `5.75%`, $p = 0.6627$) and achieves the lowest observed regret on quiet $\geq 50\,\mathrm{ms}$ same-ISA hosts (`1.09%` to `1.40%` vs. `3.99%` to `4.49%` for Hybrid and `Cost_det`). Similarly, DetPerf's four targeted differential checks catch `28/28` seeded cheats (`0/60` false positives) in controlled studies, whereas equal-budget random fresh-input testing caught the sole natural hidden bug (`1/1`) among 137 public-passing live LLM patches, motivating a combined targeted plus random verification workflow.

All raw experiment logs, the reconciliation script (`paper/reconcile_numbers.py`, verifying `2,027/2,027` exact numeric matches), and the full preprint PDF are bundled in the repository.

# Author contributions

Sameer Hereiki conceived the methodology, designed and implemented the `DetPerf` software package, ran all experimental studies and statistical analyses, and wrote the manuscript. Mashhour Moukaddem provided production CI deployment feedback and reviewed the manuscript. Jad Chabtini assisted with reproducibility review and manuscript review.

# Acknowledgements

We thank the Valgrind developers for maintaining Cachegrind and the open-source communities behind the benchmarked repositories (`lz4`, `zstd`, `yyjson`, `libdeflate`, `cJSON`, `zlib`, `fmt`, `snappy`, `simplejson`, `markupsafe`, and `sympy`). Correspondence regarding `DetPerf` may be directed to Sameer Hereiki at `research@qvo.app`.

# References
