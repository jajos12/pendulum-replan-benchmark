import math
import unittest

from benchmark import NOMINAL, plan, run, score, step, summarize


class BenchmarkTest(unittest.TestCase):
    def test_equilibrium_and_bounds(self):
        self.assertEqual(step((0., 0.), 0., "dry"), (0., 0.))
        a, v = step((math.pi, 99.), 2., "mixed")
        self.assertTrue(-math.pi <= a < math.pi)
        self.assertEqual(v, 8.)

    def test_uninformative_observation_solves_same_problem(self):
        for state in [(.5, 2.), (1.9, -2.), (-2.7, .7), (0., 0.)]:
            fixed, adaptive = plan(state, 100.)
            self.assertEqual(fixed[0], adaptive[0])
            self.assertAlmostEqual(fixed[3], adaptive[4])

    def test_true_cost_matches_planned_max_on_nominal_support(self):
        x, width = (1.2, -2.), .05
        fixed, adaptive = plan(x, width)
        self.assertAlmostEqual(fixed[3], max(score(x, fixed, t, width, False)[0] for t in NOMINAL))
        self.assertAlmostEqual(adaptive[4], max(score(x, adaptive, t, width, True)[0] for t in NOMINAL))
        self.assertLessEqual(adaptive[4], fixed[3] + 1e-10)

    def test_matched_comparison_and_determinism(self):
        rows = list(run((211,), 5, (.05, .25)))
        self.assertEqual(rows, list(run((211,), 5, (.05, .25))))
        for i in range(0, len(rows), 3):
            a, b, c = rows[i:i+3]
            self.assertEqual(a["first_torque"], b["first_torque"])
            self.assertEqual(a["true_regime"], c["true_regime"])
            self.assertEqual(a["theta"], c["theta"])
            self.assertGreaterEqual(c["regret"], 0.)
        for item in summarize(rows):
            self.assertEqual(item["starts"], 5)
            self.assertEqual(sum(item["paired_" + k] for k in ("wins","losses","ties")), 5)
            if item["condition"] == "in_support":
                self.assertEqual(item["paired_losses"], 0)
                self.assertEqual(item["unseen_bin_fraction"]["anticipate_replan"], 0.)


if __name__ == "__main__":
    unittest.main()
