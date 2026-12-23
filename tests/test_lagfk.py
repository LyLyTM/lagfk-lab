import unittest
from fractions import Fraction as F

from lagfk.core import Model, three_state, two_state


class TestExactIdentities(unittest.TestCase):
    def test_product_weighted_unbiased_and_bias_covariance_identity(self):
        mod = two_state()
        for N in (2, 3, 4):
            for L in (1, 2, 3, 4):
                for m in range(L + 1):
                    r = mod.run(N, L, m)
                    self.assertEqual(r["e_pfw"], r["gamma_f"])
                    self.assertEqual(r["e_p"], r["gamma_1"])
                    self.assertEqual(r["bias_lag_oracle"], 0)
                    self.assertEqual(r["bias_fw"], -r["cov_p_fw"] / r["gamma_1"])

    def test_three_state_identity(self):
        r = three_state().run(3, 3, 1)
        self.assertEqual(r["e_pfw"], r["gamma_f"])
        self.assertEqual(r["bias_lag_oracle"], 0)

    def test_float_matches_exact(self):
        mod = two_state()
        for N, L, m in [(4, 4, 0), (5, 3, 2), (6, 5, 5)]:
            exact = mod.run(N, L, m)
            fl = mod.run_float(N, L, m)
            self.assertAlmostEqual(fl["bias_fw"], float(exact["bias_fw"]), places=12)
            self.assertAlmostEqual(
                fl["var_lag_oracle"], float(exact["var_lag_oracle"]), places=10
            )
            self.assertAlmostEqual(
                fl["bias_lag_indep"], float(exact["bias_lag_indep"]), places=10
            )


class TestDegenerateCases(unittest.TestCase):
    def test_constant_f_forward_walking_perfect_lagged_noisy(self):
        r = two_state(f=(F(2), F(2))).run(4, 5, 0)
        self.assertEqual(r["bias_fw"], 0)
        self.assertEqual(r["var_fw"], 0)
        self.assertGreater(r["var_lag_oracle"], 0)

    def test_constant_G_all_estimators_coincide(self):
        r = two_state(g_ratio=F(1)).run(4, 5, 0)
        self.assertEqual(r["bias_fw"], 0)
        self.assertEqual(r["bias_lag_indep"], 0)
        self.assertEqual(r["var_lag_oracle"], r["var_fw"])

    def test_zero_length_window(self):
        r = two_state().run(6, 0, 0)
        self.assertEqual(r["theta"], F(1, 2))
        self.assertEqual(r["bias_fw"], 0)
        self.assertEqual(r["var_fw"], F(1, 24))


class TestQualitativeFindings(unittest.TestCase):
    def test_fw_bias_negative_and_saturates_in_L(self):
        mod = two_state()
        biases = [mod.run_float(8, L, 0)["bias_fw"] for L in (1, 2, 3, 6, 12)]
        self.assertTrue(all(b < 0 for b in biases))
        # saturated: L=3 already within 1% of L=12 value
        self.assertLess(abs(biases[2] - biases[4]), 0.01 * abs(biases[4]))

    def test_lagged_oracle_variance_grows_with_L_and_beats_nothing(self):
        mod = two_state()
        rows = [mod.run_float(8, L, 0) for L in (1, 3, 6, 12)]
        vars_ = [r["var_lag_oracle"] for r in rows]
        self.assertEqual(vars_, sorted(vars_))
        for r in rows:
            self.assertGreater(r["mse_lag_oracle"], r["mse_fw"])

    def test_independent_denominator_bias_positive_and_large(self):
        r = two_state().run_float(8, 6, 0)
        self.assertGreater(r["bias_lag_indep"], 10 * abs(r["bias_fw"]))

    def test_sign_flip_symmetry(self):
        a = two_state().run_float(8, 6, 0)
        b = two_state(f=(F(1), F(0))).run_float(8, 6, 0)
        self.assertAlmostEqual(a["bias_fw"], -b["bias_fw"], places=12)
        self.assertAlmostEqual(a["theta"] + b["theta"], 1.0, places=12)

    def test_N_scaling(self):
        mod = two_state()
        vals = [(N, mod.run_float(N, 6, 0)) for N in (4, 8, 16)]
        n_bias = [N * r["bias_fw"] for N, r in vals]
        # N*bias approaches a constant from below in magnitude
        self.assertLess(abs(n_bias[2]), abs(n_bias[0]))
        self.assertGreater(abs(n_bias[2]), 0.15)

    def test_ess_profile_bounds_and_stabilises(self):
        ess = two_state().ess_profile(8, 8)
        self.assertTrue(all(F(1) <= e <= 8 for e in ess))
        self.assertLess(abs(float(ess[-1] - ess[-2])), 0.01)


class TestTimeAverage(unittest.TestCase):
    def test_single_window_ratio_equals_fw(self):
        r = two_state().time_average(2, 3, 0, 1)
        self.assertEqual(r["bias_ratio"], r["bias_mean_fw"])
        self.assertEqual(r["var_ratio"], r["var_mean_fw"])

    def test_ratio_bias_decays_mean_fw_bias_constant(self):
        mod = two_state()
        rows = [mod.time_average(2, 3, 0, n) for n in (1, 2, 3)]
        self.assertEqual(len({r["bias_mean_fw"] for r in rows}), 1)
        ratio_bias = [abs(r["bias_ratio"]) for r in rows]
        self.assertEqual(ratio_bias, sorted(ratio_bias, reverse=True))

    def test_window_outcomes_probabilities_sum_to_one(self):
        outcomes = two_state().window_outcomes(3, 3, 0)
        self.assertEqual(sum(outcomes.values()), 1)


class TestModelValidation(unittest.TestCase):
    def test_bad_potential_rejected(self):
        with self.assertRaises(AssertionError):
            Model([F(1, 2)] * 2, [[F(1, 2)] * 2] * 2, [F(1), F(0)], [F(0), F(1)])


if __name__ == "__main__":
    unittest.main()
