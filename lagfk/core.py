"""Exact finite-particle Feynman-Kac estimators: forward walking vs lagged.

Self-contained toy model (defined here, not the paper's): a finite-state
Markov chain X_t with rational transition matrix P and positive rational
potential G.  A window of length L selects/resamples N walkers with weights
G(X_t) and mutates them through P at each step t = 0..L-1.  The functional
f is evaluated on the ancestor state X_m at marking time m (0 <= m <= L);
k = L - m is the lag between the functional and the end of the window.

Target: theta = E[f(X_m) prod_{t<L} G(X_t)] / E[prod_{t<L} G(X_t)].

Estimators, all computed exactly (Fraction) by dynamic programming over
exchangeable particle configurations (counts over (current, ancestor) types),
carrying joint moments of the accumulated product of empirical normalising
constants Pprod = prod_t Zbar_t alongside the configuration distribution:

- forward walking: FW = mean_i f(ancestor_i)          (ratio estimator)
- lagged, oracle denominator: Pprod * FW / gamma_1    (product-weighted)
- lagged, independent denominator: (Pprod * FW) / Pprod' with Pprod' from an
  independent copy of the same particle system.
- time-averaged lagged: ratio of sums of (Pprod * FW) over n independent
  windows divided by the sum of Pprod (exact convolution, small sizes).

Only the abstract of arXiv:2612.36287 was read; nothing here reproduces the
authors' Lyapunov estimates, h-process theory, or numerics.
"""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import factorial

F = Fraction


@lru_cache(maxsize=None)
def compositions(n, k):
    """All k-tuples of nonnegative integers summing to n."""
    if k == 1:
        return ((n,),)
    out = []
    for i in range(n + 1):
        for rest in compositions(n - i, k - 1):
            out.append((i,) + rest)
    return tuple(out)


@lru_cache(maxsize=None)
def _multinomial_coeff(counts):
    n = sum(counts)
    c = factorial(n)
    for x in counts:
        c //= factorial(x)
    return c


@lru_cache(maxsize=None)
def _multinomial_cached(n, q):
    return tuple(_multinomial_gen(n, q))


def multinomial_outcomes(n, q):
    return _multinomial_cached(n, tuple(q))


def _multinomial_gen(n, q):
    powers = [[qq ** c for c in range(n + 1)] for qq in q]
    for counts in compositions(n, len(q)):
        p = F(_multinomial_coeff(counts))
        for i, c in enumerate(counts):
            if c:
                if q[i] == 0:
                    p = F(0)
                    break
                p *= powers[i][c]
        if p:
            yield counts, p


class Model:
    """Finite-state Feynman-Kac model with rational data."""

    def __init__(self, mu, P, G, f):
        self.mu = tuple(F(x) for x in mu)
        self.P = tuple(tuple(F(x) for x in row) for row in P)
        self.G = tuple(F(x) for x in G)
        self.f = tuple(F(x) for x in f)
        self.S = len(self.mu)
        assert sum(self.mu) == 1 and all(x >= 0 for x in self.mu)
        assert len(self.P) == self.S and len(self.G) == self.S and len(self.f) == self.S
        for row in self.P:
            assert len(row) == self.S and sum(row) == 1 and all(x >= 0 for x in row)
        assert all(x > 0 for x in self.G)

    # -- exact target -----------------------------------------------------
    def gamma(self, L, m, func=None):
        """E[func(X_m) prod_{t<L} G(X_t)] exactly."""
        if func is None:
            func = self.f
        v = list(self.mu)
        for t in range(L):
            if t == m:
                v = [v[x] * func[x] for x in range(self.S)]
            v = [
                sum(v[x] * self.G[x] * self.P[x][y] for x in range(self.S))
                for y in range(self.S)
            ]
        if m == L:
            v = [v[x] * func[x] for x in range(self.S)]
        return sum(v)

    def target(self, L, m):
        gf = self.gamma(L, m)
        g1 = self.gamma(L, m, [F(1)] * self.S)
        return gf, g1, gf / g1

    # -- particle DP ------------------------------------------------------
    def _initial_dist(self, N):
        """counts over (x, a) types -> [prob, E[Pprod*1], E[Pprod^2*1],
        E[1/Pprod*1], E[1/Pprod^2*1]] with Pprod = 1 initially."""
        S, T = self.S, self.S * self.S
        q = [F(0)] * T
        for x in range(S):
            q[x * S + x] = self.mu[x]
        dist = {}
        for counts, p in multinomial_outcomes(N, q):
            dist[counts] = [p, p, p, p, p]
        return dist

    def _mark(self, dist):
        """Reset ancestor label a := current state x (marking time)."""
        S, T = self.S, self.S * self.S
        nd = defaultdict(lambda: [F(0)] * 5)
        for counts, vals in dist.items():
            nc = [0] * T
            for x in range(S):
                for a in range(S):
                    nc[x * S + x] += counts[x * S + a]
            e = nd[tuple(nc)]
            for i in range(5):
                e[i] += vals[i]
        return dict(nd)

    def _step(self, dist, N):
        S, T = self.S, self.S * self.S
        nd = defaultdict(lambda: [F(0)] * 5)
        for counts, (prob, m1, m2, mi1, mi2) in dist.items():
            tot = sum(counts[x * S + a] * self.G[x] for x in range(S) for a in range(S))
            zbar = tot / N
            q = [F(0)] * T
            for a in range(S):
                for y in range(S):
                    q[y * S + a] = (
                        sum(counts[x * S + a] * self.G[x] * self.P[x][y] for x in range(S))
                        / tot
                    )
            for nc, tp in multinomial_outcomes(N, q):
                e = nd[nc]
                e[0] += prob * tp
                e[1] += m1 * zbar * tp
                e[2] += m2 * zbar * zbar * tp
                e[3] += mi1 / zbar * tp
                e[4] += mi2 / (zbar * zbar) * tp
        return dict(nd)

    def run(self, N, L, m):
        """Exact bias/variance/MSE of the three single-window estimators."""
        dist = self._initial_dist(N)
        for t in range(L):
            if t == m:
                dist = self._mark(dist)
            dist = self._step(dist, N)
        if m == L:
            dist = self._mark(dist)
        S = self.S

        def fw(counts):
            return sum(
                counts[x * S + a] * self.f[a] for x in range(S) for a in range(S)
            ) / N

        e_fw = sum(v[0] * fw(c) for c, v in dist.items())
        e_fw2 = sum(v[0] * fw(c) ** 2 for c, v in dist.items())
        e_pfw = sum(v[1] * fw(c) for c, v in dist.items())
        e_pfw2 = sum(v[2] * fw(c) ** 2 for c, v in dist.items())
        e_p = sum(v[1] for v in dist.values())
        e_p2 = sum(v[2] for v in dist.values())
        e_inv = sum(v[3] for v in dist.values())
        e_inv2 = sum(v[4] for v in dist.values())
        gf, g1, theta = self.target(L, m)

        var_fw = e_fw2 - e_fw ** 2
        mean_lag_oracle = e_pfw / g1
        var_lag_oracle = e_pfw2 / g1 ** 2 - mean_lag_oracle ** 2
        mean_lag_indep = e_pfw * e_inv
        var_lag_indep = e_pfw2 * e_inv2 - mean_lag_indep ** 2
        cov_p_fw = e_pfw - e_p * e_fw
        return {
            "N": N, "L": L, "m": m, "k": L - m,
            "theta": theta, "gamma_f": gf, "gamma_1": g1,
            "e_fw": e_fw, "bias_fw": e_fw - theta, "var_fw": var_fw,
            "mse_fw": var_fw + (e_fw - theta) ** 2,
            "e_pfw": e_pfw, "e_p": e_p, "var_p": e_p2 - e_p ** 2,
            "cov_p_fw": cov_p_fw,
            "mean_lag_oracle": mean_lag_oracle,
            "bias_lag_oracle": mean_lag_oracle - theta,
            "var_lag_oracle": var_lag_oracle,
            "mse_lag_oracle": var_lag_oracle + (mean_lag_oracle - theta) ** 2,
            "mean_lag_indep": mean_lag_indep,
            "bias_lag_indep": mean_lag_indep - theta,
            "var_lag_indep": var_lag_indep,
            "mse_lag_indep": var_lag_indep + (mean_lag_indep - theta) ** 2,
            "e_inv_p": e_inv,
            "nstates": len(dist),
        }


    # -- float DP for larger N (same recursions, float arithmetic) ----------
    def run_float(self, N, L, m):
        """Float version of run(); cross-checked against exact at small N."""
        from math import comb

        S, T = self.S, self.S * self.S
        mu = [float(x) for x in self.mu]
        P = [[float(x) for x in row] for row in self.P]
        G = [float(x) for x in self.G]
        f = [float(x) for x in self.f]
        comps = compositions(N, T)
        coeffs = [_multinomial_coeff(c) for c in comps]
        if not hasattr(self, '_float_trans_cache'):
            self._float_trans_cache = {}
        trans_cache = self._float_trans_cache

        def transitions(counts):
            got = trans_cache.get((N, counts))
            if got is not None:
                return got
            tot = sum(counts[x * S + a] * G[x] for x in range(S) for a in range(S))
            zbar = tot / N
            q = [0.0] * T
            for a in range(S):
                for y in range(S):
                    q[y * S + a] = (
                        sum(counts[x * S + a] * G[x] * P[x][y] for x in range(S)) / tot
                    )
            powers = [[qq ** c for c in range(N + 1)] for qq in q]
            out = []
            for counts2, coeff in zip(comps, coeffs):
                p = float(coeff)
                for i, c in enumerate(counts2):
                    if c:
                        if q[i] == 0.0:
                            p = 0.0
                            break
                        p *= powers[i][c]
                if p > 0.0:
                    out.append((counts2, p))
            got = (zbar, out)
            trans_cache[(N, counts)] = got
            return got

        q0 = [0.0] * T
        for x in range(S):
            q0[x * S + x] = mu[x]
        dist = {}
        powers = [[qq ** c for c in range(N + 1)] for qq in q0]
        for counts, coeff in zip(comps, coeffs):
            p = float(coeff)
            for i, c in enumerate(counts):
                if c:
                    if q0[i] == 0.0:
                        p = 0.0
                        break
                    p *= powers[i][c]
            if p > 0.0:
                dist[counts] = [p, p, p, p, p]

        def mark(dist):
            nd = defaultdict(lambda: [0.0] * 5)
            for counts, vals in dist.items():
                nc = [0] * T
                for x in range(S):
                    for a in range(S):
                        nc[x * S + x] += counts[x * S + a]
                e = nd[tuple(nc)]
                for i in range(5):
                    e[i] += vals[i]
            return dict(nd)

        for t in range(L):
            if t == m:
                dist = mark(dist)
            nd = defaultdict(lambda: [0.0] * 5)
            for counts, (prob, m1, m2, mi1, mi2) in dist.items():
                zbar, outs = transitions(counts)
                for nc, tp in outs:
                    e = nd[nc]
                    e[0] += prob * tp
                    e[1] += m1 * zbar * tp
                    e[2] += m2 * zbar * zbar * tp
                    e[3] += mi1 / zbar * tp
                    e[4] += mi2 / (zbar * zbar) * tp
            dist = dict(nd)
        if m == L:
            dist = mark(dist)

        def fw(counts):
            return sum(counts[x * S + a] * f[a] for x in range(S) for a in range(S)) / N

        e_fw = sum(v[0] * fw(c) for c, v in dist.items())
        e_fw2 = sum(v[0] * fw(c) ** 2 for c, v in dist.items())
        e_pfw = sum(v[1] * fw(c) for c, v in dist.items())
        e_pfw2 = sum(v[2] * fw(c) ** 2 for c, v in dist.items())
        e_p = sum(v[1] for v in dist.values())
        e_inv = sum(v[3] for v in dist.values())
        e_inv2 = sum(v[4] for v in dist.values())
        gf, g1, theta = (float(x) for x in self.target(L, m))
        var_fw = e_fw2 - e_fw ** 2
        mean_or = e_pfw / g1
        var_or = e_pfw2 / g1 ** 2 - mean_or ** 2
        mean_ind = e_pfw * e_inv
        var_ind = e_pfw2 * e_inv2 - mean_ind ** 2
        return {
            "N": N, "L": L, "m": m, "k": L - m, "theta": theta,
            "gamma_f": gf, "gamma_1": g1,
            "e_fw": e_fw, "bias_fw": e_fw - theta, "var_fw": var_fw,
            "mse_fw": var_fw + (e_fw - theta) ** 2,
            "e_pfw": e_pfw, "e_p": e_p,
            "bias_lag_oracle": mean_or - theta, "var_lag_oracle": var_or,
            "mse_lag_oracle": var_or + (mean_or - theta) ** 2,
            "bias_lag_indep": mean_ind - theta, "var_lag_indep": var_ind,
            "mse_lag_indep": var_ind + (mean_ind - theta) ** 2,
            "nstates": len(dist),
        }

    # -- weight degeneracy --------------------------------------------------
    def ess_profile(self, N, L):
        """Expected effective sample size (sum w)^2 / sum w^2 at each time
        t = 0..L-1, exact, from the configuration-by-state distribution."""
        S = self.S
        dist = dict(multinomial_outcomes(N, list(self.mu)))
        profile = []
        for _t in range(L):
            ess = F(0)
            for counts, prob in dist.items():
                sw = sum(counts[x] * self.G[x] for x in range(S))
                sw2 = sum(counts[x] * self.G[x] ** 2 for x in range(S))
                ess += prob * sw * sw / sw2
            profile.append(ess)
            nd = defaultdict(F)
            for counts, prob in dist.items():
                tot = sum(counts[x] * self.G[x] for x in range(S))
                q = [
                    sum(counts[x] * self.G[x] * self.P[x][y] for x in range(S)) / tot
                    for y in range(S)
                ]
                for nc, tp in multinomial_outcomes(N, q):
                    nd[nc] += prob * tp
            dist = dict(nd)
        return profile

    # -- time-averaged estimators over independent windows ------------------
    def window_outcomes(self, N, L, m):
        """Exact distribution of (Pprod, FW) for one window (small sizes)."""
        S, T = self.S, self.S * self.S
        q0 = [F(0)] * T
        for x in range(S):
            q0[x * S + x] = self.mu[x]
        dist = {}
        for counts, p in multinomial_outcomes(N, q0):
            dist[(counts, F(1))] = p
        for t in range(L):
            if t == m:
                nd = defaultdict(F)
                for (counts, pprod), prob in dist.items():
                    nc = [0] * T
                    for x in range(S):
                        for a in range(S):
                            nc[x * S + x] += counts[x * S + a]
                    nd[(tuple(nc), pprod)] += prob
                dist = dict(nd)
            nd = defaultdict(F)
            for (counts, pprod), prob in dist.items():
                tot = sum(counts[x * S + a] * self.G[x] for x in range(S) for a in range(S))
                zbar = tot / N
                q = [F(0)] * T
                for a in range(S):
                    for y in range(S):
                        q[y * S + a] = (
                            sum(counts[x * S + a] * self.G[x] * self.P[x][y] for x in range(S))
                            / tot
                        )
                for nc, tp in multinomial_outcomes(N, q):
                    nd[(nc, pprod * zbar)] += prob * tp
            dist = dict(nd)
        if m == L:
            nd = defaultdict(F)
            for (counts, pprod), prob in dist.items():
                nc = [0] * T
                for x in range(S):
                    for a in range(S):
                        nc[x * S + x] += counts[x * S + a]
                nd[(tuple(nc), pprod)] += prob
            dist = dict(nd)
        out = defaultdict(F)
        for (counts, pprod), prob in dist.items():
            fw = sum(counts[x * S + a] * self.f[a] for x in range(S) for a in range(S)) / N
            out[(pprod, fw)] += prob
        return dict(out)

    def time_average(self, N, L, m, n_windows):
        """Exact moments of (a) mean of FW over n independent windows and
        (b) lagged ratio of sums sum(Pprod*FW)/sum(Pprod)."""
        outcomes = self.window_outcomes(N, L, m)
        # distribution of (sum_p, sum_pfw); mean-FW moments are analytic
        dist = {(F(0), F(0)): F(1)}
        for _ in range(n_windows):
            nd = defaultdict(F)
            for (sp, spfw), prob in dist.items():
                for (pprod, fw), p in outcomes.items():
                    nd[(sp + pprod, spfw + pprod * fw)] += prob * p
            dist = dict(nd)
        gf, g1, theta = self.target(L, m)
        e_fw = sum(p * fw for (pprod, fw), p in outcomes.items())
        e_fw2 = sum(p * fw ** 2 for (pprod, fw), p in outcomes.items())
        e_mean_fw = e_fw
        e_mean_fw2 = e_fw ** 2 + (e_fw2 - e_fw ** 2) / n_windows
        e_ratio = sum(prob * spfw / sp for (sp, spfw), prob in dist.items())
        e_ratio2 = sum(prob * (spfw / sp) ** 2 for (sp, spfw), prob in dist.items())
        return {
            "n_windows": n_windows, "theta": theta,
            "bias_mean_fw": e_mean_fw - theta,
            "var_mean_fw": e_mean_fw2 - e_mean_fw ** 2,
            "bias_ratio": e_ratio - theta,
            "var_ratio": e_ratio2 - e_ratio ** 2,
            "n_outcomes": len(outcomes),
        }


def two_state(stay=F(3, 5), g_ratio=F(4), mu1=F(1, 2), f=(F(0), F(1))):
    """Default 2-state model: G = (1, g_ratio), symmetric-ish chain."""
    P = [[stay, 1 - stay], [1 - stay, stay]]
    return Model([1 - mu1, mu1], P, [F(1), g_ratio], list(f))


def three_state():
    mu = [F(1, 3)] * 3
    P = [[F(3, 5), F(1, 5), F(1, 5)],
         [F(1, 5), F(3, 5), F(1, 5)],
         [F(1, 5), F(1, 5), F(3, 5)]]
    return Model(mu, P, [F(1, 2), F(1), F(2)], [F(0), F(1), F(3)])
