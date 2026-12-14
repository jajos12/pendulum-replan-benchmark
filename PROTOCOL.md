# Experiment protocol

## Question and estimand

How much does choosing the first torque while anticipating one future observation add over simply taking the robust open-loop first torque and replanning after that same observation? The primary paired difference is the realized cost of hedge-then-replan minus observation-aware planning (positive favors the latter). For the in-support result, take the worst cost across the two true regimes **for each method and start** before subtracting; do not treat two regimes or three sensor resolutions as independent replicates.

## Environment and information budget

This is a standalone synthetic pendulum, not Gymnasium and not a learned model. Start state is fully known. The hidden friction law is either viscous or smooth dry friction. Fixed dynamics: dt=0.12, acceleration = 3 sin(theta) + 1.5 torque - drag, velocity clipped to ±8, semi-implicit Euler, angle wrapped to [-pi, pi). Each run has three torques from {-2,-1,0,1,2}. Running cost = dt * (theta² + 0.10 velocity² + 0.015 torque²); terminal cost = theta² + 0.15 velocity². The planner never sees the true regime. After its first torque it can use only the rounded next-velocity bin, not the exact state or the friction label; there are no further observations in the horizon. Candidate schedules are exhaustively enumerated; lexicographic tie breaks. All methods share the same cost and action bank.

1. **Fixed hedge:** choose one sequence minimizing worst predicted cost across both regimes. No observation.
2. **Hedge then replan:** take that sequence's first torque; use the observation bin to choose the tail minimizing worst predicted cost among nominal models matching the bin.
3. **Anticipate then replan:** for each possible first torque, price in its best tail *for each possible observation bin* and minimize worst predicted cost. Use the same tail rule and measurement as method 2.

An observation bin never predicted by the nominal models triggers the same fallback rule for either replan method: choose the robust tail conditioned only on the selected first torque. There is no privileged off-model state correction. The oracle knows the true regime but uses the same discrete actions and horizon; report regret relative to that oracle descriptively.

## Sampling and reporting

- Development seed 7 is a smoke run; evaluation seeds 101, 211, 307 and 401 each produce 256 independent starts (uniform angle in [-pi,pi], velocity in [-4,4]). Starts are reused over methods, regimes and measurement widths.
- Primary resolution is 0.25 rad/s. Finer 0.05 and coarser 1.0 rad/s are sensitivity checks, not alternative primary endpoints.
- Nominal-regime evaluation asks whether anticipatory planning changed the decision **inside** the planner's assumed model class. It should never worsen nominal worst-case cost versus the same replanning rule with a fixed first move; this is a consequence of optimization over a superset, not independent evidence of generalization.
- Mixed friction is held out **of the planner's model bank**, not a real dataset or independently selected test environment. Report its gains, losses, ties and unseen-bin fallback frequency even if the result is negative. Seed means are descriptive checks, not significance tests.
- An uninformative observation control puts all possible outcomes into one bin and checks that methods 1 and 3 agree on the first action.
- This protocol and implementation define a new benchmark. Neither this run nor its sample counts reproduce the earlier exploratory experiment; no claims about real devices, general world-model calibration, or policy training follow.
