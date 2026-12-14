# Scaled study: how much does anticipating the next observation buy?

**Answer.** In this simulator, ordinary replanning captured nearly all the benefit at the primary setting. A longer horizon with fine, clean sensing created more opportunities to change the first move, but the extra planning step was not consistently beneficial once the simulator used a friction law outside the planner's model bank.

## Design in brief

4,096 paired initial states, eight fixed seeds, three horizons, two sensor resolutions, two noise rates, and four friction regimes: **196,608 matched start × truth × setting cases**. This is 4,096 independent start draws, not 196,608 independent observations. Both replanners see one velocity-bin observation after their first torque and use the same posterior update, search bank and fallback rule. The only policy difference is whether that future update influences the first torque. Noise is marginalized exactly, not estimated from one sample per action. In the nominal column the two modeled truths receive equal weight.

## Primary result

Horizon 5, 0.40 rad/s bins, 30% probability of a one-bin error. Lower objective is better; positive gain favors anticipating the replan. Brackets are descriptive paired bootstrap intervals across starts, stratified by seed.

| True dynamics | Wins vs. fixed plan | Wins / losses vs. ordinary replan | Mean gain vs. ordinary (95% interval) |
|---|---:|---:|---:|
| Nominal mixture | 177 | 1 / 0 | +2.68e−7 [0, 8.04e−7] |
| Mixed friction | 95 | 1 / 0 | +3.52e−6 [0, 1.06e−5] |
| Stronger mixed friction | 119 | 1 / 0 | +2.06e−5 [0, 6.18e−5] |

The only changed first action was **seed 101, zero-based start 79**. It went from 0 to +2 torque. That helped the modeled viscous case and hurt the modeled dry case; it helped slightly on average over the two. The three primary rows' wins are all from that **same starting state**. The two off-model rows are not independent confirmations. Mean objective values are about 5.1; this is not evidence of a practically useful average gain.

## Sensitivity and failure cases

![Paired wins and losses across all tested settings](results/scale/paired.svg)

At horizon 7 with fine bins (0.10 rad/s) and no measurement noise, the anticipatory planner improved on ordinary replanning in **55/4,096** nominal starts. In the same setting, ordinary mixed friction yielded **22 wins and 33 losses**, with negative mean gain (−8.15e−5). Stronger mixed friction had **30 wins and 25 losses**, but also negative mean gain (−1.39e−5): win frequency and size of the gains are different. At shorter horizons some settings tied at every start. These are descriptive sensitivity results, not alternative primary endpoints.

## What this establishes

- Comparing only to a fixed schedule substantially overstates the added value of planning ahead for information in this setup.
- In-model mean gains are structurally possible by optimizing over first actions with the same replan rule. Off-model costs can increase even when more nominal starts improve.
- This is an exact finite-horizon synthetic test of decision-making, not a trained world model, actuator benchmark, or claim about robust control on hardware.

## Reproduce

```sh
python3 -m pip install -r requirements-scale.txt
python3 -m unittest -v
python3 scale_study.py --output scaled-rerun
python3 check_results.py results/scale/summary.json scaled-rerun/summary.json
python3 plot_scale.py scaled-rerun/summary.json scaled-rerun/paired.svg
```

The full evaluation took about 10 seconds on the reference Python 3.12.16 / NumPy 2.3.5 CPU environment; runtime varies by machine. The run regenerates per-start primary outcomes and all aggregate cells. See [protocol](SCALE_PROTOCOL.md), [JSON summary](results/scale/summary.json) and [CSV](results/scale/cells.csv). The scaled study changes v1's minimax scoring to an equal-prior expected-cost objective; the two studies should not be pooled.
