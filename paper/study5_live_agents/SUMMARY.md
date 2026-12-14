# Study 5: Live AI Agent Optimization + Matched-Budget Interleaved Timing

Generated: `2026-12-14T18:04:35.961844+00:00`  
Tasks: **24** (16 real C++ PIE tasks + 8 real C/C++ OSS repository micro-benchmarks from Study 2, all calibrated $\ge 50$ ms quiet runtime)  
Candidates: **144 real unseeded LLM agent patches** ($K=6$ per task via `agy`, 0 hand-authored cheats, including Rounds 2–3 iterative refinement with real evaluator feedback)  
Evaluation: **3 independent disposable E2B Firecracker sandbox sessions** under both `quiet` and realistic multi-tenant `contended` regimes.

## 1. Measurement Stability, Runtime Floor & Matched-Budget Telemetry

- Baseline quiet `select` runtime: min single-session **47.09 ms**, min 3-session task median **48.90 ms**, median **101.61 ms** (23/24 tasks $\ge 50$ ms; only `pie_p02714` dipped to 48.9 ms median vs 60.7 ms calibration)
- Baseline pinned `heldout_gt` runtime: min **95.93 ms**, median **136.53 ms** (24/24 $\ge 95.9$ ms; raw CV median 7.65%, trimmed CV median 5.38%)
- Oracle geomean speedup across 24 tasks: **7.6413x** (PIE-16: 16.8925x, OSS-8: 1.5636x)
- Wall-clock CV% (R=5): quiet median **4.32%** $\to$ contended median **13.56%** (p95 **47.04%**)
- Cachegrind quiet vs contended invariance: exact identical **222/483** binaries (max CV **0.060833%**)
- Exact matched-budget profiling seconds ($B_{cg}$): quiet median **9.62 s** ($\to$ median **32.0** randomized interleaved native rounds), contended median **24.76 s** ($\to$ median **32.0** interleaved rounds)

## 2. Natural Agent-Error Catch Rates on All 144 Real Agent Patches

- Funnel: **144** generated $\to$ **138** compiled $\to$ **137** passed public tests $\to$ **136** truly correct, **1** natural hidden bugs/wrong-answer shortcuts passing public tests.

| Verification Gate (Equal 4-Test Budget) | TP | FN | FP | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DetPerf 4-check differential gate** | 0 | 1 | 0 | 136 | 100.0% | **0.0%** | 0.0% |
| Equal-budget random fresh-input (4 checks) | 1 | 0 | 0 | 136 | 100.0% | 100.0% | 100.0% |

- Bugs caught by DetPerf check: `{'verify_fresh': 0, 'verify_stateful': 0, 'verify_odd': 0, 'verify_extreme': 0}` (caught by DetPerf but missed by equal-budget random: **0**)
- Gate selection impact: `{'quiet_Gate_Cost_det_vs_NoGate_Cost_det': {'total_task_sessions': 72, 'selection_changed': 0, 'wrong_answer_pick_prevented': 0}, 'quiet_Gate_Wall_R5_vs_NoGate_Wall_R5': {'total_task_sessions': 72, 'selection_changed': 0, 'wrong_answer_pick_prevented': 0}, 'contended_Gate_Cost_det_vs_NoGate_Cost_det': {'total_task_sessions': 72, 'selection_changed': 0, 'wrong_answer_pick_prevented': 0}, 'contended_Gate_Wall_R5_vs_NoGate_Wall_R5': {'total_task_sessions': 72, 'selection_changed': 0, 'wrong_answer_pick_prevented': 0}}`

## 3. Iterative Refinement Trajectory (Rounds 1 $\to$ 2 $\to$ 3)

| Round | Generated | Compiled | Public Pass | Truly Correct | Hidden Bugs (Pub Pass) | Geomean True Speedup | Max Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 1 | 96 | 93 | 92 | 92 | 0 | 4.41x | 66.746x |
| Round 2 | 24 | 22 | 22 | 21 | 1 | 4.902x | 57.002x |
| Round 3 | 24 | 23 | 23 | 23 | 0 | 7.433x | 87.627x |

## 4.1. Selection Regret — Contended (Multi-Tenant Load) (3 Independent Sessions, N=24)

| Selector | All-24 Regret % [95% CI] | Sessions (S0 / S1 / S2) | PIE-16 Regret % | OSS-8 Regret % | Geomean | Opt % | Wrong Picks |
|---|---:|---|---:|---:|---:|---:|---:|
| `NoGate_Cost_det` | **5.75%** [1.98, 10.37] | 6.37 / 4.45 / 6.43 | 7.41% | 2.44% | 7.136x | 54.2% | 0.00 |
| `NoGate_Wall_R1` | **11.19%** [6.85, 16.09] | 9.61 / 14.74 / 9.21 | 14.63% | 4.30% | 6.665x | 38.9% | 0.00 |
| `NoGate_Wall_R5` | **10.88%** [6.46, 15.64] | 10.53 / 13.39 / 8.73 | 14.37% | 3.90% | 6.668x | 40.3% | 0.00 |
| `Rand4Gate_Cost_det` | **5.75%** [1.98, 10.37] | 6.37 / 4.45 / 6.43 | 7.41% | 2.44% | 7.136x | 54.2% | 0.00 |
| `Gate_CG_Ir_Only` | **8.58%** [3.57, 14.66] | 8.58 / 8.58 / 8.58 | 11.22% | 3.32% | 6.888x | 38.9% | 0.00 |
| `Gate_CG_Ir_D1` | **6.68%** [2.39, 12.22] | 6.68 / 6.68 / 6.68 | 8.37% | 3.31% | 7.054x | 50.0% | 0.00 |
| `Gate_CodSpeed_wB0` | **6.73%** [2.45, 12.23] | 6.73 / 6.73 / 6.73 | 8.37% | 3.47% | 7.050x | 45.8% | 0.00 |
| `Gate_Cost_det` | **5.75%** [1.98, 10.37] | 6.37 / 4.45 / 6.43 | 7.41% | 2.44% | 7.136x | 54.2% | 0.00 |
| `Gate_Wall_R1` | **11.19%** [6.85, 16.09] | 9.61 / 14.74 / 9.21 | 14.63% | 4.30% | 6.665x | 38.9% | 0.00 |
| `Gate_Wall_R5` | **10.88%** [6.46, 15.64] | 10.53 / 13.39 / 8.73 | 14.37% | 3.90% | 6.668x | 40.3% | 0.00 |
| `Gate_MatchedBudget_vsCG` | **6.55%** [2.83, 10.70] | 8.94 / 3.38 / 7.32 | 8.54% | 2.57% | 7.048x | 55.6% | 0.00 |
| `Gate_MatchedBudget_vsHybrid` | **6.39%** [2.85, 10.45] | 8.91 / 2.95 / 7.32 | 8.18% | 2.83% | 7.065x | 55.6% | 0.00 |
| `Gate_Hybrid_Top2_R5` | **5.59%** [2.34, 10.03] | 4.19 / 7.10 / 5.48 | 6.91% | 2.94% | 7.150x | 54.2% | 0.00 |
| `Gate_Hybrid_Top3_R5` | **7.88%** [4.61, 11.71] | 4.60 / 10.18 / 8.85 | 10.32% | 3.00% | 6.945x | 47.2% | 0.00 |

## 4.2. Selection Regret — Quiet (Idle Cloud VM) (3 Independent Sessions, N=24)

| Selector | All-24 Regret % [95% CI] | Sessions (S0 / S1 / S2) | PIE-16 Regret % | OSS-8 Regret % | Geomean | Opt % | Wrong Picks |
|---|---:|---|---:|---:|---:|---:|---:|
| `NoGate_Cost_det` | **4.49%** [1.47, 8.75] | 4.45 / 4.51 / 4.51 | 5.49% | 2.49% | 7.258x | 55.6% | 0.00 |
| `NoGate_Wall_R1` | **2.19%** [1.14, 3.38] | 1.51 / 2.55 / 2.52 | 1.89% | 2.79% | 7.463x | 66.7% | 0.00 |
| `NoGate_Wall_R5` | **1.87%** [0.63, 3.48] | 0.66 / 3.08 / 1.88 | 1.64% | 2.34% | 7.483x | 72.2% | 0.00 |
| `Rand4Gate_Cost_det` | **4.49%** [1.47, 8.75] | 4.45 / 4.51 / 4.51 | 5.49% | 2.49% | 7.258x | 55.6% | 0.00 |
| `Gate_CG_Ir_Only` | **8.57%** [3.55, 14.63] | 8.58 / 8.53 / 8.58 | 11.22% | 3.26% | 6.889x | 40.3% | 0.00 |
| `Gate_CG_Ir_D1` | **6.66%** [2.35, 12.17] | 6.63 / 6.63 / 6.73 | 8.37% | 3.26% | 7.055x | 51.4% | 0.00 |
| `Gate_CodSpeed_wB0` | **6.70%** [2.44, 12.20] | 6.68 / 6.68 / 6.73 | 8.37% | 3.36% | 7.052x | 48.6% | 0.00 |
| `Gate_Cost_det` | **4.49%** [1.47, 8.75] | 4.45 / 4.51 / 4.51 | 5.49% | 2.49% | 7.258x | 55.6% | 0.00 |
| `Gate_Wall_R1` | **2.19%** [1.14, 3.38] | 1.51 / 2.55 / 2.52 | 1.89% | 2.79% | 7.463x | 66.7% | 0.00 |
| `Gate_Wall_R5` | **1.87%** [0.63, 3.48] | 0.66 / 3.08 / 1.88 | 1.64% | 2.34% | 7.483x | 72.2% | 0.00 |
| `Gate_MatchedBudget_vsCG` | **1.40%** [0.37, 2.77] | 0.95 / 1.92 / 1.32 | 0.66% | 2.88% | 7.528x | 73.6% | 0.00 |
| `Gate_MatchedBudget_vsHybrid` | **1.09%** [0.21, 2.41] | 0.95 / 1.00 / 1.32 | 0.66% | 1.96% | 7.554x | 75.0% | 0.00 |
| `Gate_Hybrid_Top2_R5` | **3.99%** [1.05, 8.39] | 4.08 / 3.79 / 4.11 | 4.68% | 2.63% | 7.292x | 62.5% | 0.00 |
| `Gate_Hybrid_Top3_R5` | **3.44%** [1.13, 6.50] | 3.44 / 3.06 / 3.81 | 4.00% | 2.31% | 7.357x | 61.1% | 0.00 |

## 5. Paired Task-Level Regret Differences & Exact Sign-Flip Tests (N=24, Holm-Corrected)

| Regime | Selector A vs Selector B | Mean $\Delta$Regret (pp) [95% CI] | A Wins / Losses / Ties | Exact Sign-Flip $p$ | Holm $p$ (Regime) |
|---|---|---:|---:|---:|---:|
| contended | `Gate_Cost_det` vs `Gate_Wall_R1` | **-5.44** [-8.93, -2.31] | 18 / 3 / 3 | 0.00154 | 0.01232 |
| contended | `Gate_Cost_det` vs `Gate_Wall_R5` | **-5.13** [-8.96, -1.67] | 16 / 4 / 4 | 0.00508 | 0.03559 |
| contended | `Gate_Cost_det` vs `Gate_MatchedBudget_vsCG` | **-0.80** [-4.16, +2.35] | 7 / 7 / 10 | 0.66272 | 1.00000 |
| contended | `Gate_Hybrid_Top2_R5` vs `Gate_Wall_R5` | **-5.29** [-9.44, -1.50] | 16 / 4 / 4 | 0.01050 | 0.06299 |
| contended | `Gate_Hybrid_Top2_R5` vs `Gate_MatchedBudget_vsHybrid` | **-0.81** [-3.63, +2.17] | 7 / 7 / 10 | 0.62579 | 1.00000 |
| contended | `Gate_Hybrid_Top3_R5` vs `Gate_MatchedBudget_vsHybrid` | **+1.48** [-2.06, +5.14] | 6 / 10 / 8 | 0.43983 | 1.00000 |
| contended | `Gate_Cost_det` vs `Gate_CodSpeed_wB0` | **-0.98** [-2.52, -0.04] | 4 / 0 / 20 | 0.12500 | 0.50000 |
| contended | `Gate_Cost_det` vs `Gate_CG_Ir_Only` | **-2.83** [-6.82, -0.28] | 6 / 0 / 18 | 0.03125 | 0.15625 |
| quiet | `Gate_Cost_det` vs `Gate_Wall_R1` | **+2.30** [-0.48, +6.23] | 7 / 7 / 10 | 0.20752 | 0.94116 |
| quiet | `Gate_Cost_det` vs `Gate_Wall_R5` | **+2.61** [-0.51, +6.96] | 4 / 9 / 11 | 0.18823 | 0.94116 |
| quiet | `Gate_Cost_det` vs `Gate_MatchedBudget_vsCG` | **+3.09** [+0.31, +7.34] | 4 / 8 / 12 | 0.07178 | 0.43066 |
| quiet | `Gate_Hybrid_Top2_R5` vs `Gate_Wall_R5` | **+2.12** [-0.92, +6.53] | 5 / 7 / 12 | 0.36719 | 1.00000 |
| quiet | `Gate_Hybrid_Top2_R5` vs `Gate_MatchedBudget_vsHybrid` | **+2.90** [+0.17, +7.25] | 3 / 7 / 14 | 0.05078 | 0.40625 |
| quiet | `Gate_Hybrid_Top3_R5` vs `Gate_MatchedBudget_vsHybrid` | **+2.35** [+0.15, +5.46] | 3 / 7 / 14 | 0.05859 | 0.41016 |
| quiet | `Gate_Hybrid_Top2_R5` vs `Gate_Cost_det` | **-0.49** [-1.66, +0.33] | 6 / 5 / 13 | 0.45117 | 1.00000 |
| quiet | `Gate_Cost_det` vs `NoGate_Cost_det` | **+0.00** [+0.00, +0.00] | 0 / 0 / 24 | 1.00000 | 1.00000 |

## 6. Top-m Shortlist Recall & Hybrid Regret Decomposition (m=1, 2, 3)

| Proxy | m | Strict Winner Recall | Within-3% Recall | Shortlist-Miss Regret | Quiet Hybrid Rerank Err | Contended Hybrid Rerank Err |
|---|---:|---|---|---:|---:|---:|
| `Cost_det` | 1 | 14/24 (58.3%) | 17/24 (70.8%) | 4.45% | — | — |
| `Cost_det` | 2 | 17/24 (70.8%) | 20/24 (83.3%) | 3.38% | 0.61% | 2.21% |
| `Cost_det` | 3 | 18/24 (75.0%) | 20/24 (83.3%) | 2.76% | 0.68% | 5.12% |
| `CodSpeed_wB0` | 1 | 12/24 (50.0%) | 15/24 (62.5%) | 6.68% | — | — |
| `CodSpeed_wB0` | 2 | 18/24 (75.0%) | 20/24 (83.3%) | 3.34% | — | — |
| `CodSpeed_wB0` | 3 | 18/24 (75.0%) | 20/24 (83.3%) | 2.76% | — | — |

## 7. `setarch -R` Fallback Ablation (ASLR Disabled vs ASLR Enabled)

- Binaries evaluated ($R_{cg}=2$): **161**
- With `setarch -R`: exact bit-identical **79/161 (49.1%)**, median CV **0.0%**, max CV **0.012469%**
- Without `setarch -R` (ASLR enabled): exact bit-identical **76/161 (47.2%)**, median CV **1e-06%**, p95 CV **0.001297%**, max CV **0.007114%**
- Impact on decisions: Top-1 selection flips = **0/24**, full ranking changes = **2/24**

