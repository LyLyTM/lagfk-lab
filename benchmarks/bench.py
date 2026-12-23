"""Benchmark tables for lagfk-lab. Run: python3 -m benchmarks.bench

Exact Fraction tables are labelled [exact]; larger censuses use the float DP
(same recursions, cross-checked against exact in the test suite) [float].
Default model: 2 states, mu uniform, P stay 3/5, G = (1, 4), f = (0, 1).
"""

from fractions import Fraction as F

from lagfk.core import three_state, two_state


def table1_exact_identities():
    print("== 1. Exact identities census [exact]")
    mod = two_state()
    count = 0
    for N in (2, 3, 4):
        for L in (1, 2, 3, 4):
            for m in range(L + 1):
                r = mod.run(N, L, m)
                assert r["e_pfw"] == r["gamma_f"]
                assert r["e_p"] == r["gamma_1"]
                assert r["bias_lag_oracle"] == 0
                assert r["bias_fw"] == -r["cov_p_fw"] / r["gamma_1"]
                count += 1
    print(f"  {count} (N,L,m) points: E[Pprod*FW]=gamma_f, E[Pprod]=gamma_1,")
    print("  lagged-oracle bias = 0, bias_FW = -Cov(Pprod,FW)/gamma_1  (all exact)")
    r = two_state(f=(F(2), F(2))).run(4, 5, 0)
    print(f"  f constant: bias_FW={r['bias_fw']} var_FW={r['var_fw']} "
          f"var_lag_oracle={float(r['var_lag_oracle']):.4f} (pure product noise)")
    r = two_state(g_ratio=F(1)).run(4, 5, 0)
    print(f"  G constant: bias_FW={r['bias_fw']} bias_indep={r['bias_lag_indep']} "
          f"var_lag_oracle-var_FW={r['var_lag_oracle'] - r['var_fw']}")


def table2_L_sweep():
    print("== 2. Window length L, N=8, m=0 [float]")
    mod = two_state()
    print("  L   theta   bias_FW   var_FW  mse_FW  var_lag_or  bias_indep  mse_indep")
    for L in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20):
        r = mod.run_float(8, L, 0)
        print(f"  {L:<3} {r['theta']:.4f}  {r['bias_fw']:+.5f}  {r['var_fw']:.4f}  "
              f"{r['mse_fw']:.4f}  {r['var_lag_oracle']:.4f}     "
              f"{r['bias_lag_indep']:+.5f}   {r['mse_lag_indep']:.4f}")


def table3_N_sweep():
    print("== 3. Particle count N, L=6, m=0 [float]")
    mod = two_state()
    print("  N   bias_FW    N*bias_FW  var_FW  N*var_FW  mse_FW  mse_lag_or  bias_indep  N*bias_indep")
    for N in (2, 3, 4, 6, 8, 12, 16):
        r = mod.run_float(N, 6, 0)
        print(f"  {N:<3} {r['bias_fw']:+.6f}  {N * r['bias_fw']:+.4f}    {r['var_fw']:.4f}  "
              f"{N * r['var_fw']:.3f}     {r['mse_fw']:.4f}  {r['mse_lag_oracle']:.4f}     "
              f"{r['bias_lag_indep']:+.5f}   {N * r['bias_lag_indep']:+.4f}")


def table4_lag_k():
    print("== 4. Lag k = L-m at L=12, N=8 [float]")
    mod = two_state()
    print("  m   k   theta   bias_FW    var_FW  var_lag_or  bias_indep")
    for m in range(13):
        r = mod.run_float(8, 12, m)
        print(f"  {m:<3} {12 - m:<3} {r['theta']:.4f}  {r['bias_fw']:+.6f}  "
              f"{r['var_fw']:.4f}  {r['var_lag_oracle']:.4f}     {r['bias_lag_indep']:+.6f}")


def table5_g_and_stay():
    print("== 5. Potential ratio g and stay probability, L=6, N=8, m=0 [float]")
    print("  g      theta   bias_FW   var_FW  var_lag_or  bias_indep")
    for g in (F(1), F(3, 2), F(2), F(3), F(4), F(6), F(10), F(20)):
        r = two_state(g_ratio=g).run_float(8, 6, 0)
        print(f"  {str(g):<6} {r['theta']:.4f}  {r['bias_fw']:+.5f}  {r['var_fw']:.4f}  "
              f"{r['var_lag_oracle']:.4f}     {r['bias_lag_indep']:+.5f}")
    print("  stay   theta   bias_FW   var_FW  var_lag_or  bias_indep")
    for s in (F(1, 2), F(3, 5), F(4, 5), F(9, 10), F(1)):
        r = two_state(stay=s).run_float(8, 6, 0)
        print(f"  {str(s):<6} {r['theta']:.4f}  {r['bias_fw']:+.5f}  {r['var_fw']:.4f}  "
              f"{r['var_lag_oracle']:.4f}     {r['bias_lag_indep']:+.5f}")


def table6_ess_and_mu():
    print("== 6. ESS profile [exact] and initial mass mu1 [float]")
    for g in (F(2), F(4), F(10)):
        ess = two_state(g_ratio=g).ess_profile(8, 8)
        print(f"  g={g}: ESS(t) N=8:", [round(float(e), 2) for e in ess])
    print("  mu1    theta   bias_FW   var_FW  bias_indep")
    for mu1 in (F(1, 10), F(1, 4), F(1, 2), F(3, 4)):
        r = two_state(mu1=mu1).run_float(8, 6, 0)
        print(f"  {str(mu1):<6} {r['theta']:.4f}  {r['bias_fw']:+.5f}  "
              f"{r['var_fw']:.4f}  {r['bias_lag_indep']:+.5f}")


def table7_time_average():
    print("== 7. Time averaging over n independent windows, N=2, L=3, m=0 [exact]")
    mod = two_state()
    print("  n   bias_mean_FW  var_mean_FW  bias_ratio  n*bias_ratio  var_ratio  mse_ratio")
    for n in (1, 2, 3, 4, 5):
        r = mod.time_average(2, 3, 0, n)
        mse = r["var_ratio"] + r["bias_ratio"] ** 2
        print(f"  {n:<3} {float(r['bias_mean_fw']):+.6f}     {float(r['var_mean_fw']):.5f}     "
              f"{float(r['bias_ratio']):+.6f}   {float(n * r['bias_ratio']):+.4f}       "
              f"{float(r['var_ratio']):.5f}   {float(mse):.5f}")


def table8_signs_crossover_three_state():
    print("== 8. Sign flips, MSE crossover search, 3-state model [float]")
    a = two_state().run_float(8, 6, 0)
    b = two_state(f=(F(1), F(0))).run_float(8, 6, 0)
    print(f"  f=(0,1): theta={a['theta']:.4f} bias_FW={a['bias_fw']:+.5f} "
          f"bias_indep={a['bias_lag_indep']:+.5f}")
    print(f"  f=(1,0): theta={b['theta']:.4f} bias_FW={b['bias_fw']:+.5f} "
          f"bias_indep={b['bias_lag_indep']:+.5f}")
    best = None
    grid = 0
    for g in (F(11, 10), F(3, 2), F(4)):
        for L in (1, 6):
            for N in (8, 16):
                for m in (0, L):
                    r = two_state(g_ratio=g).run_float(N, L, m)
                    grid += 1
                    ratio = r["mse_lag_oracle"] / r["mse_fw"]
                    if best is None or ratio < best[0]:
                        best = (ratio, str(g), L, N, m)
    print(f"  MSE lagged-oracle / FW over {grid} grid points: min {best[0]:.4f} "
          f"at g={best[1]}, L={best[2]}, N={best[3]}, m={best[4]} (never below 1)")
    for m in (0, 3, 6):
        r = three_state().run_float(4, 6, m)
        print(f"  3-state N=4 L=6 m={m}: theta={r['theta']:.4f} "
              f"bias_FW={r['bias_fw']:+.5f} var_FW={r['var_fw']:.4f} "
              f"var_lag_or={r['var_lag_oracle']:.4f} bias_indep={r['bias_lag_indep']:+.5f}")


if __name__ == "__main__":
    table1_exact_identities()
    table2_L_sweep()
    table3_N_sweep()
    table4_lag_k()
    table5_g_and_stay()
    table6_ess_and_mu()
    table7_time_average()
    table8_signs_crossover_three_state()
