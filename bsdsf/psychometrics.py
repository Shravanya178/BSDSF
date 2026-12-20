"""Measurement-quality checks: Cronbach's alpha, McDonald's omega, corrected
item-total correlations and a maximum-likelihood CFA.

The CFA here uses ML on Pearson covariances (a common approximation for 6-point
items). For publication, re-estimate with an ordinal estimator (WLSMV) in R
lavaan using R/cfa_lavaan.R and report both."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def cronbach_alpha(X: pd.DataFrame) -> float:
    X = X.dropna()
    k = X.shape[1]
    if k < 2:
        return np.nan
    return k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1))


def alpha_ci(X: pd.DataFrame, n_boot=2000, seed=42) -> tuple[float, float]:
    X = X.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = X[rng.integers(0, len(X), len(X))]
        k = s.shape[1]
        tv = s.sum(1).var(ddof=1)
        vals.append(k / (k - 1) * (1 - s.var(0, ddof=1).sum() / tv) if tv > 0 else np.nan)
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def item_total(X: pd.DataFrame) -> pd.Series:
    X = X.dropna()
    tot = X.sum(axis=1)
    return pd.Series({c: np.corrcoef(X[c], tot - X[c])[0, 1] for c in X})


def alpha_if_deleted(X: pd.DataFrame) -> pd.Series:
    return pd.Series({c: cronbach_alpha(X.drop(columns=c)) for c in X})


# ---------------------------------------------------------------- CFA (ML)
class CFA:
    """Simple-structure CFA with factor variances fixed to 1 (standardised factors)."""

    def __init__(self, model: dict[str, list[str]], correlated_residuals: list[tuple[str, str]] = ()):
        self.model = model
        self.items = [i for v in model.values() for i in v]
        self.factors = list(model)
        self.cr = list(correlated_residuals)

    def fit(self, X: pd.DataFrame):
        X = X[self.items].dropna()
        self.n = len(X)
        S = np.cov(X.to_numpy(), rowvar=False)
        self.S = S
        p, m = len(self.items), len(self.factors)
        idx = {it: i for i, it in enumerate(self.items)}
        self._lam_pos = [(idx[it], j) for j, f in enumerate(self.factors) for it in self.model[f]]
        self._phi_pos = [(a, b) for a in range(m) for b in range(a)]
        self._cr_pos = [(idx[a], idx[b]) for a, b in self.cr]
        nl, nphi, ncr = len(self._lam_pos), len(self._phi_pos), len(self._cr_pos)
        x0 = np.concatenate([np.full(nl, 0.7), np.full(nphi, 0.3), np.log(np.diag(S) * 0.5), np.zeros(ncr)])
        logdetS = np.linalg.slogdet(S)[1]

        def implied(x):
            L = np.zeros((p, m))
            for v, (i, j) in zip(x[:nl], self._lam_pos):
                L[i, j] = v
            P = np.eye(m)
            for v, (a, b) in zip(x[nl:nl + nphi], self._phi_pos):
                P[a, b] = P[b, a] = v
            T = np.diag(np.exp(x[nl + nphi:nl + nphi + p]))
            for v, (a, b) in zip(x[nl + nphi + p:], self._cr_pos):
                T[a, b] = T[b, a] = v
            return L, P, T, L @ P @ L.T + T

        def f(x):
            *_, Sig = implied(x)
            sign, ld = np.linalg.slogdet(Sig)
            if sign <= 0:
                return 1e10
            return ld + np.trace(S @ np.linalg.inv(Sig)) - logdetS - p

        res = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 200000})
        self.res = res
        L, P, T, Sig = implied(res.x)
        self.L, self.Phi, self.Theta, self.Sigma = L, P, T, Sig
        q = len(res.x)
        self.df = p * (p + 1) // 2 - q
        self.chi2 = (self.n - 1) * res.fun
        # baseline (independence) model
        f0 = np.sum(np.log(np.diag(S))) - logdetS
        chi0, df0 = (self.n - 1) * f0, p * (p - 1) // 2
        d, d0 = max(self.chi2 - self.df, 0), max(chi0 - df0, 0)
        self.cfi = 1 - d / max(d, d0, 1e-12)
        self.tli = ((chi0 / df0) - (self.chi2 / self.df)) / ((chi0 / df0) - 1)
        self.rmsea = np.sqrt(d / (self.df * (self.n - 1)))
        sd = np.sqrt(np.diag(S))
        R = S / np.outer(sd, sd)
        Rh = Sig / np.outer(sd, sd)
        tri = np.tril_indices(p)
        self.srmr = np.sqrt(np.mean((R[tri] - Rh[tri]) ** 2))
        self.converged = bool(res.success)
        return self

    def rmsea_ci(self, level=0.90):
        from scipy.stats import ncx2, chi2 as c2
        from scipy.optimize import brentq
        N, df, x = self.n, self.df, self.chi2
        def lam_for(pr):
            g = lambda lam: (ncx2.cdf(x, df, lam) if lam > 0 else c2.cdf(x, df)) - pr
            if g(0) < 0:
                return 0.0
            return brentq(g, 0, max(10 * x, 100))
        lo = lam_for((1 + level) / 2); hi = lam_for((1 - level) / 2)
        return np.sqrt(lo / (df * (N - 1))), np.sqrt(hi / (df * (N - 1)))

    def std_loadings(self) -> pd.DataFrame:
        sd = np.sqrt(np.diag(self.Sigma))
        rows = []
        for i, j in self._lam_pos:
            rows.append((self.factors[j], self.items[i], self.L[i, j] / sd[i]))
        return pd.DataFrame(rows, columns=["factor", "item", "std_loading"])

    def factor_correlations(self) -> pd.DataFrame:
        return pd.DataFrame(self.Phi, index=self.factors, columns=self.factors)

    def reliability(self) -> pd.DataFrame:
        """Omega (composite reliability) and AVE per factor, from standardised loadings.
        Ignores correlated residuals, so treat omega as approximate when they are present."""
        sl = self.std_loadings()
        out = []
        for f, g in sl.groupby("factor", sort=False):
            l = g["std_loading"].to_numpy()
            omega = l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum())
            out.append((f, omega, np.mean(l ** 2)))
        return pd.DataFrame(out, columns=["factor", "omega", "AVE"]).set_index("factor")

    def htmt(self, X: pd.DataFrame) -> pd.DataFrame:
        """Heterotrait-monotrait ratio (Henseler et al., 2015) for discriminant validity."""
        R = X[self.items].dropna().corr().abs()
        F = self.factors
        H = pd.DataFrame(np.nan, index=F, columns=F)
        def mono(f):
            it = self.model[f]
            if len(it) < 2:
                return np.nan
            v = R.loc[it, it].to_numpy()[np.triu_indices(len(it), 1)]
            return v.mean()
        for a in F:
            for b in F:
                if a != b:
                    het = R.loc[self.model[a], self.model[b]].to_numpy().mean()
                    H.loc[a, b] = het / np.sqrt(mono(a) * mono(b))
        return H

    def fit_table(self) -> dict:
        lo, hi = self.rmsea_ci()
        return {"n": self.n, "chi2": self.chi2, "df": self.df, "CFI": self.cfi, "TLI": self.tli,
                "RMSEA": self.rmsea, "RMSEA_90CI_low": lo, "RMSEA_90CI_high": hi,
                "SRMR": self.srmr, "converged": self.converged}

    def modification_hints(self, top=10) -> pd.DataFrame:
        """Largest standardised residual correlations: where the model misfits."""
        sd = np.sqrt(np.diag(self.S))
        Rr = (self.S - self.Sigma) / np.outer(sd, sd)
        rows = [(self.items[i], self.items[j], Rr[i, j]) for i in range(len(sd)) for j in range(i)]
        return pd.DataFrame(rows, columns=["item_a", "item_b", "resid_r"]).reindex(
            columns=["item_a", "item_b", "resid_r"]).sort_values("resid_r", key=abs, ascending=False).head(top)
