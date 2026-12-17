# MountainCar audit: a faster average can hide more missed deadlines

Native CARL 1.1.1 wraps Gymnasium 0.29.1. Across 100 matched starts, four physics groups, and two available second actions, all 3,200 native terminal results and first public velocities matched the scalar comparison exactly. Both selectors take the same first step and use the same simple feedback after the second step. Only one may use a noisy, binned first velocity to pick that second move. All rules are created from the four development contexts. No learned world model was trained, and the data are exact enumerated scenario weights, not independent samples.

| Evaluation at 200 steps | Blind mean | Sensor mean | Blind completion | Sensor completion |
| --- | ---: | ---: | ---: | ---: |
| Development | 116.93750 | 112.89275 | 100.00% | 100.00% |
| Inner shift | 118.79250 | 119.25350 | 99.75% | 99.75% |
| Joint shift | 124.53500 | 124.01313 | 99.50% | 99.50% |
| Outer shift | 121.88250 | 120.10988 | 95.75% | 93.59% |
| Weak-motor case within outer | 168.35000 | 173.35400 | 83.00% | 74.35% |

No paired completion gains under the outer shift; 2.1625 percentage points of losses, all in the weakest motor context. Every completion loss came from a reading that was already in the development lookup table, and each of those readings matched only one development context. This explains why an unseen-bin fallback misses these losses. It does not establish that one-support readings are inherently bad or give a validated rejection rule.

The frozen policy was not re-fit with a more generous deadline. By 400 steps all outer scenarios finish for both policies; the weak case then averages 174.6885 vs 169.5200 steps (sensor vs blind), while the outer pooled means are 120.4435 vs 122.1750. Thus the original finding is a strict-budget completion tradeoff, not permanent failures. The 400-step native branch check validates all 800 candidate branches for the outer group. Do not claim a new robust method.

## What CARL actually passes

Stock CARL puts configured physics in the observation by default and supplies context ID in both reset and step metadata even with an empty context-feature list. The default schedule cycles through context order. The explicit audit hides context features, uses a separate seeded private IID chooser in the order-control fixture (with replacement), and never passes metadata, counters, RNG, or the environment to the test selector. A repeated seed does not align ordinary Gymnasium and CARL reset positions: the former returned -0.49763566 and CARL -0.40990725 for seed 1 because CARL sampled again after the wrapped reset. Fix exact starts and the goal before counting differences. The float32 public observation is distinct from internal precision. Explicitly setting context is evaluator-only.

## Reproduce on CPU (Python 3.12)

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --no-deps -r requirements.txt
export SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
python native_audit.py > rerun.json
cmp rerun.json native_audit.json
python cap_sensitivity.py > rerun_caps.json
python exact_long_cap.py
python support_diagnostic.py
```

This minimal setup covers just classic-control MountainCar, not optional CARL environments. Optional import warnings do not affect this audit. The exact ablation tables, hashes and CPU code are provided. CARL's package metadata lists Apache License 2.0; Gymnasium is MIT (upstream); distributions are not included.

## Why the next test should change

- [CARL/TMLR](https://arxiv.org/abs/2202.04500) already separates visible and hidden dynamics contexts; our addition here is an evaluation control, not a benchmark invention.
- [Smirnov et al.](https://arxiv.org/abs/2610.06651v2) measure how much hidden context adds to next-step prediction on the agent's visitation distribution. A useful next test is whether **matched action ranking** improves and whether the better action actually changes under the task's budget. Prediction headroom alone cannot establish those outcomes. This distinction is a hypothesis, not a priority claim.
- [Xie et al.](https://proceedings.mlr.press/v162/xie22c.html) already combine identification and robustness to residual uncertainty. Robust fallback is a necessary comparator, not a novelty claim.
- Next decision: use a learned planner with a pinned, safe-to-load artifact, measure action headroom against simple feedback on unseen dynamics and budget settings before training a gate. Retain separate steps and completion, paired first actions, matched noise/randomness, and a positive control with true physics. Refit neither threshold nor objective on this outer group; treat it as development evidence now.
