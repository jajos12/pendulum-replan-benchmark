import itertools
import unittest

import numpy as np

import benchmark
from scale_study import A, choose, noise_weights, tables


class ScaledStudyTest(unittest.TestCase):
    def test_vectorized_cost_matches_scalar_reference(self):
        x = (.77,-1.18)
        h, costs, _ = next(tables(x))
        for m, model in enumerate(("viscous","dry","mixed")):
            for j,a in enumerate(A):
                for k,tail in enumerate(itertools.product(A,repeat=h-1)):
                    expected = benchmark.running(x,a) + benchmark.tail_cost(
                        benchmark.step(x,a,model),tail,model)
                    self.assertAlmostEqual(costs[m,j,k],expected,places=12)

    def test_uninformative_measurement_and_positive_control(self):
        # Action 0 costs 2 in each truth; action 1 is only good if the tail
        # switches with the observation; action 2 always costs 10.
        cost = np.array([[[2,2],[0,6],[10,10]],
                         [[2,2],[6,0],[10,10]],
                         [[2,2],[6,0],[10,10]],
                         [[2,2],[6,0],[10,10]]],dtype=float)
        blank = np.zeros((4,3),dtype=int)
        for p in (0.,.30):
            a,b,v,u = choose(cost,blank,p)
            self.assertEqual((a,b),(0,0))
            np.testing.assert_allclose(v,2)
            np.testing.assert_allclose(u,0)
        informative = blank.copy()
        informative[1,1] = 4
        informative[2,1] = 9
        informative[3,1] = 0
        a,b,v,u = choose(cost,informative,.30)
        self.assertEqual((a,b),(0,1))
        np.testing.assert_allclose(v[:,2],[0,0,6,6],atol=1e-12)
        np.testing.assert_allclose(u[:,1],[0,0,1,0],atol=1e-12)

    def test_noise_probability_is_normalized(self):
        for p in (0,.30):
            self.assertAlmostEqual(sum(w for _,w in noise_weights(p)),1)


if __name__ == "__main__":
    unittest.main()
