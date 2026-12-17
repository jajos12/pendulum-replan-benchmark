# Does planning for the next observation help?
 
A reproducible, CPU-only pendulum benchmark that separates **the benefit of replanning** from **the benefit of anticipating that replan when choosing the first action**. The two replanning methods get exactly one observation of the same type and precision. The comparison does not test learned models or show that any controller is safe on hardware.

## New: scaled study

The [scaled study](SCALE_REPORT.md) compares the three policies over 4,096 starts and 196,608 matched cases, varying horizon, observation noise, and friction mismatch. At its primary setting, the anticipatory policy won in 177 nominal starts against a fixed plan but only one against the matched replanning baseline. The small original study is retained below.

## Related study: MountainCar/CARL

The [MountainCar/CARL checkpoint](studies/mountaincar-carl/README.md) is a separate CPU-only experiment. Under one tested dynamics shift, using the velocity reading shortened the average capped episode but reduced the fraction finishing within 200 steps. It includes the native simulator audit, code, and reproducible results.

## Result

At the primary sensor resolution (**0.25 rad/s**, 1,024 paired starts):

| True dynamics | Wins over ordinary replanning | Losses | Ties | Mean cost gain |
|---|---:|---:|---:|---:|
| Nominal worst case | 2 | 0 | 1,022 | +0.00000457 |
| Mixed friction, not modeled by either planner | 0 | 2 | 1,022 | −0.00000454 |

A positive gain means lower cost for the controller that anticipates replanning. In the same nominal run it beat the **weaker fixed-plan baseline** in **29** starts, but ordinary replanning in **2**. Both mean changes are tiny on an average objective near 4.8–4.9. Finer sensing (0.05 rad/s) gave 5 nominal wins but 2 wins and 3 losses under mixed friction; coarse sensing (1.00 rad/s) tied everywhere for the primary comparison. These are descriptive results for this configured simulator and action bank, not significance or generalization claims.

![Paired outcome counts at three sensor resolutions](results/paired-outcomes.svg)

## Reproduce

Python 3.10+, standard library only. The reference run used Python 3.12.16.

```sh
python3 -m unittest -v
python3 benchmark.py --split eval --output rerun
python3 check_results.py results/summary.json rerun/summary.json
python3 plot_results.py rerun/summary.json rerun/paired-outcomes.svg
```

The run regenerates a raw `trials.csv` (seed, initial state, regime, observation width, method, first torque, realized cost, oracle regret and whether an unseen sensor bin triggered fallback). A quick smoke run is `python3 benchmark.py --split dev --output dev-results`. GitHub Actions is configured to rerun the archived summary whenever the repo is pushed.

## How it works

1. **Fixed hedge:** Pick a conservative three-torque sequence and run it unchanged.
2. **Hedge then replan:** Take the first torque from that same sequence, observe a velocity bin, and choose the best tail for the models consistent with the bin.
3. **Anticipate then replan:** When choosing the first torque, already account for the different tails that would be available after observing. The second-stage rule is identical to method 2.

At nominal start **seed 307, zero-based index 228**, ordinary replanning starts at torque −1; both models predict the same velocity bin. The anticipatory planner starts at −2 and uses different tails for the two predicted bins. That lowers nominal worst-case cost from **0.02285 to 0.02073**, while increasing realized cost for the mixed-friction truth from **0.01942 to 0.02048** at that same start. The observation does not magically make a misspecified model bank correct.

See [the protocol](PROTOCOL.md) for the physics, objective, tie rules, sampling, baselines and limitations. [Recorded summary](results/summary.json) includes counts, means, seed-level differences and unseen-bin rates.

## Scope

This is a new controlled benchmark, not a reproduction of the earlier exploratory run. The planners use two hand-specified dynamics laws and a fixed three-step objective. The study does not match wall-clock budgets, learn a predictor, estimate performance on real hardware, or establish that the approach is novel. Its purpose is to isolate an easy-to-miss baseline effect. Branching on future observations is standard in partially observable planning; see [Kaelbling, Littman & Cassandra (1998)](https://www.sciencedirect.com/science/article/pii/S000437029800023X). A next study could hold the protocol fixed while varying horizon and using a separately fitted, probabilistic model bank with observation noise.
