"""
Physics-informed prediction of H2 adsorption isotherms from an N2 fingerprint.

Model
-----
Modified Dubinin-Astakhov (mD-A) isotherm (Richard, Benard & Chahine,
Adsorption 15 (2009) 43-51), which describes excess H2 adsorption over a wide
temperature range with one parameter set per material:

    n_abs(T, P) = n_max * exp( -[ R T / (alpha + beta T) ]^2 * ln^2(P0 / P) )
    n_ex (T, P) = n_abs(T, P) - rho_gas(T, P) * V_a
    n_tot(T, P) = n_abs(T, P) + rho_gas(T, P) * (V_p - V_a)

  n_max  limiting absolute uptake (mmol/g)
  alpha  enthalpic factor (kJ/mol);  beta entropic factor (J/mol/K)
  P0     pseudo-saturation pressure (bar), ~14,700 bar (1470 MPa) for H2
  V_a    adsorbed-phase volume (cm3/g); V_p total pore volume (cm3/g)

The material-specific parameters are predicted from the N2 fingerprint:

  V_tot  = q_N2(0.9) * 0.03467 cm3/mmol          (Gurvich rule, liquid N2)
  V_mic  = q_N2(0.1) * 0.03467 cm3/mmol          (micropore proxy)
  z      = standardized [ln q0.1, ln(q0.3/q0.1), ln(q0.9/q0.3), extra...]
  n_max  = V_mic * exp(a0 + a . z)               exp(.) = adsorbed-phase
                                                 density, mmol/cm3
  alpha  = softplus(c0 + c . z) + 0.5            kJ/mol
  V_a    = k_V * V_tot   ;  V_p = V_tot
  beta, k_V, (optionally P0) are global.

All coefficients are fitted end-to-end on every measured point with
DOI-balanced weights. The three log-ratio features decorrelate the
fingerprint (raw q's are r ~ 0.9-0.96 correlated).

Because the curve is physical, predictions are non-negative in absolute
uptake, monotonic in pressure, show the excess maximum at 77 K, and give
the isosteric heat and usable (deliverable) capacity directly. Each data
point is compared with the quantity it reports (excess / absolute / total),
so mixed uptake definitions in NIST-ISODB are handled explicitly.

Usage
-----
    python mda_isotherm.py data.csv --outdir results
    python mda_isotherm.py --demo --outdir demo      # synthetic data test

Requirements: numpy, scipy, pandas, scikit-learn, matplotlib.
Strongly recommended: CoolProp (real-gas H2 density; pip install CoolProp).
Optional: xgboost (point-wise baseline for comparison).
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

R = 8.314462618e-3          # kJ/mol/K
M_H2 = 2.01588              # mg/mmol
VM_N2_LIQ = 0.03467         # cm3 per mmol of liquid N2 at 77 K
FP_COLS = ("q01", "q03", "q09")

# ---------------------------------------------------------------- gas density
try:
    import CoolProp.CoolProp as _CP
    _HAVE_COOLPROP = True
except Exception:  # pragma: no cover
    _HAVE_COOLPROP = False
_warned = False


def h2_density(T, P_bar, fluid: str = "Hydrogen"):
    """Bulk H2 molar density in mmol/cm3 (== mol/L).

    Uses CoolProp (normal hydrogen by default; 'ParaHydrogen' also possible).
    Without CoolProp, falls back to a truncated virial equation
    (B(T) = 23.96 - 2731/T cm3/mol), which is only approximate at 77 K and
    high pressure: use it for testing, never for reported results.
    """
    global _warned
    T = np.asarray(T, float)
    P = np.asarray(P_bar, float) * 1e5
    T, P = np.broadcast_arrays(T, P)
    if _HAVE_COOLPROP:
        out = np.zeros(T.shape)
        m = P > 0
        if m.any():
            out[m] = _CP.PropsSI("Dmolar", "T", T[m], "P", P[m], fluid) * 1e-3
        return out
    if not _warned:
        warnings.warn("CoolProp not installed: using an APPROXIMATE virial "
                      "equation for H2 density. Install CoolProp before "
                      "producing results for the paper.")
        _warned = True
    B = (23.96 - 2731.0 / T) * 1e-6                      # m3/mol
    Rg = 8.314462618
    rho_ideal = P / (Rg * T)                             # mol/m3
    # solve Z = 1 + B rho  ->  rho = P / (R T (1 + B rho)), quadratic
    disc = 1 + 4 * B * rho_ideal
    rho = np.where(np.abs(B) > 0, (-1 + np.sqrt(np.maximum(disc, 0))) / (2 * B),
                   rho_ideal)
    return rho * 1e-3


# ------------------------------------------------------------- unit helpers
def mmolg_to_wt(n, basis: str = "adsorbent"):
    """mmol/g -> wt%. basis='adsorbent': 100*m_H2/m_ads;
    basis='total': 100*m_H2/(m_ads + m_H2)."""
    mg = np.asarray(n, float) * M_H2
    return 100 * mg / 1000 if basis == "adsorbent" else 100 * mg / (1000 + mg)


def wt_to_mmolg(w, basis: str = "adsorbent"):
    w = np.asarray(w, float)
    mg = 10 * w if basis == "adsorbent" else 1000 * w / (100 - w)
    return mg / M_H2


# ------------------------------------------------------------- mD-A physics
def mda_absolute(T, P_bar, n_max, alpha_kJ, beta_J, P0_bar):
    T = np.asarray(T, float)
    P = np.clip(np.asarray(P_bar, float), 1e-12, None)
    E = alpha_kJ + beta_J * 1e-3 * T                     # kJ/mol
    x = (R * T / E) * np.log(P0_bar / P)
    return n_max * np.exp(-x ** 2)


def isosteric_heat(n_abs, n_max, alpha_kJ):
    """Isosteric heat (kJ/mol) of the mD-A model at absolute loading n_abs:
    q_st = alpha * sqrt(ln(n_max / n_abs)) (Richard et al., 2009)."""
    r = np.clip(np.asarray(n_abs, float) / n_max, 1e-12, 1 - 1e-12)
    return alpha_kJ * np.sqrt(-np.log(r))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


# ------------------------------------------------------------- the model
@dataclass
class MDAConfig:
    extra_features: tuple = ()        # e.g. ("oms_density", "N_wt")
    fit_P0: bool = False
    P0_bar: float = 14700.0           # 1470 MPa
    fit_kV: bool = False          # final model: fix V_a = V_p, so k_V = 1
    ridge: float = 0.05               # L2 penalty on feature coefficients
    wt_basis: str = "adsorbent"
    default_uptake_type: str = "unspecified"
    unspecified_mode: str = "error"   # "error", "excess", or "absolute"
    fluid: str = "Hydrogen"
    loss: str = "soft_l1"
    f_scale: float = 0.2              # wt%


@dataclass
class MDAModel:
    cfg: MDAConfig = field(default_factory=MDAConfig)
    mu_: np.ndarray | None = None
    sd_: np.ndarray | None = None
    theta_: np.ndarray | None = None
    fit_info_: dict | None = None

    # ---- features
    def _raw_features(self, df):
        q1, q3, q9 = (df[c].to_numpy(float) for c in FP_COLS)
        cols = [np.log(q1), np.log(q3 / q1), np.log(q9 / q3)]
        cols += [df[c].to_numpy(float) for c in self.cfg.extra_features]
        return np.column_stack(cols)

    def _z(self, df):
        return (self._raw_features(df) - self.mu_) / self.sd_

    # ---- parameter layout:
    # [log_rho_lim, unused_a(k), c0, c(k), log_beta, log_kV, log_P0]
    # unused_a(k) is retained only for compatibility and is frozen at zero.
    def _k(self):
        return 3 + len(self.cfg.extra_features)

    def _unpack(self, th):
        k = self._k()
        a0, a = th[0], th[1:1 + k]
        c0, c = th[1 + k], th[2 + k:2 + 2 * k]
        beta = np.exp(th[2 + 2 * k])
        kV = np.exp(th[3 + 2 * k]) if self.cfg.fit_kV else 1.0
        P0 = np.exp(th[4 + 2 * k]) if self.cfg.fit_P0 else self.cfg.P0_bar
        return a0, a, c0, c, beta, kV, P0

    def material_params(self, df):
        """Per-row mD-A parameters predicted from the fingerprint."""
        a0, a, c0, c, beta, kV, P0 = self._unpack(self.theta_)
        z = self._z(df)
        V_tot = df["q09"].to_numpy(float) * VM_N2_LIQ

        # Constrained saturation-capacity model:
        # V_a = kV * V_p
        # n_max = rho_lim * V_a
        # rho_lim is one global limiting adsorbed-phase density.
        V_a = kV * V_tot
        rho_lim = np.exp(a0)                              # mmol/cm3
        n_max = rho_lim * V_a                             # mmol/g

        return dict(n_max=n_max,
                    rho_lim=np.full(len(df), rho_lim),
                    alpha=_softplus(c0 + z @ c) + 0.5,
                    beta=np.full(len(df), beta), V_a=V_a,
                    V_p=V_tot, P0=np.full(len(df), P0))

    def predict_mmolg(self, df, quantity=None):
        """Predict uptake (mmol/g). quantity: 'excess', 'absolute', 'total',
        or None to use each row's uptake_type column."""
        p = self.material_params(df)
        T, P = df["T"].to_numpy(float), df["P_bar"].to_numpy(float)
        n_abs = mda_absolute(T, P, p["n_max"], p["alpha"], p["beta"], p["P0"])
        rho = h2_density(T, P, self.cfg.fluid)
        n_ex = n_abs - rho * p["V_a"]
        n_tot = n_abs + rho * (p["V_p"] - p["V_a"])
        if quantity is not None:
            return {"excess": n_ex, "absolute": n_abs, "total": n_tot}[quantity]
        qt = self._types(df)
        return np.where(qt == "absolute", n_abs, np.where(qt == "total", n_tot, n_ex))

    def predict(self, df, quantity=None):
        """Predict uptake in wt% (same basis as the training target)."""
        return mmolg_to_wt(self.predict_mmolg(df, quantity), self.cfg.wt_basis)

    def _types(self, df):
        """Resolve reported uptake basis safely.

        Known values: excess, absolute, total.
        Unspecified values must be handled explicitly through
        cfg.unspecified_mode.
        """
        if "uptake_type" in df:
            qt = (
                df["uptake_type"]
                .astype("string")
                .str.lower()
                .fillna(self.cfg.default_uptake_type)
            )
        else:
            qt = pd.Series(
                self.cfg.default_uptake_type,
                index=df.index,
                dtype="string"
            )

        allowed = {"excess", "absolute", "total", "unspecified"}
        unknown = sorted(set(qt.dropna().unique()) - allowed)

        if unknown:
            raise ValueError(
                f"Unknown uptake_type value(s): {unknown}"
            )

        if (qt == "unspecified").any():
            mode = str(self.cfg.unspecified_mode).lower()

            if mode == "error":
                n_unspecified = int((qt == "unspecified").sum())
                raise ValueError(
                    f"{n_unspecified} rows have uptake_type='unspecified'. "
                    "Choose unspecified_mode='excess' or "
                    "unspecified_mode='absolute' explicitly."
                )

            if mode not in {"excess", "absolute"}:
                raise ValueError(
                    "unspecified_mode must be 'error', "
                    "'excess', or 'absolute'."
                )

            qt = qt.mask(qt == "unspecified", mode)

        return qt.to_numpy(dtype=str)

    # ---- fitting
    def fit(self, df, weights=None, theta0=None):
        X = self._raw_features(df)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        k = self._k()
        y = df["uptake_wt"].to_numpy(float)
        w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
        sw = np.sqrt(w / w.mean())
        # precompute gas density once
        T, P = df["T"].to_numpy(float), df["P_bar"].to_numpy(float)
        rho = h2_density(T, P, self.cfg.fluid)
        qt = self._types(df)
        V_tot = df["q09"].to_numpy(float) * VM_N2_LIQ
        Z = (X - self.mu_) / self.sd_

        if theta0 is None:
            theta0 = np.r_[np.log(50.0), np.zeros(k),      # rho_lim ~ 50 mmol/cm3
                           np.log(np.expm1(3.0)), np.zeros(k),  # alpha ~ 3.5 kJ/mol
                           np.log(18.0), 0.0, np.log(self.cfg.P0_bar)]
        lam = np.sqrt(self.cfg.ridge)
        idx_coef = np.arange(2 + k, 2 + 2 * k)

        def resid(th):
            a0, a, c0, c, beta, kV, P0 = self._unpack(th)
            Va = kV * V_tot
            rho_lim = np.exp(a0)
            n_max = rho_lim * Va
            alpha = _softplus(c0 + Z @ c) + 0.5
            n_abs = mda_absolute(T, P, n_max, alpha, beta, P0)
            n = np.where(qt == "absolute", n_abs,
                         np.where(qt == "total", n_abs + rho * (V_tot - Va),
                                  n_abs - rho * Va))
            r = (mmolg_to_wt(n, self.cfg.wt_basis) - y) * sw
            return np.r_[r, lam * th[idx_coef]]

        lb = np.full(theta0.size, -np.inf); ub = np.full(theta0.size, np.inf)

        # Broad physical bound for global limiting adsorbed-phase density
        lb[0], ub[0] = np.log(20.0), np.log(120.0)                   # mmol/cm3

        lb[2 + 2 * k], ub[2 + 2 * k] = np.log(1.0), np.log(60.0)     # beta J/mol/K
        lb[3 + 2 * k], ub[3 + 2 * k] = np.log(0.2), np.log(1.0)      # k_V, enforce V_a <= V_p
        lb[4 + 2 * k], ub[4 + 2 * k] = np.log(2000.), np.log(1e5)    # P0 bar
        th0 = np.clip(theta0, lb + 1e-9, ub - 1e-9)
        free = np.ones(th0.size, bool)

        # The old material-specific n_max coefficients are no longer used.
        # Keep their slots for compatibility, but freeze them at zero.
        free[1:1 + k] = False

        if not self.cfg.fit_kV: free[3 + 2 * k] = False
        if not self.cfg.fit_P0: free[4 + 2 * k] = False

        def wrap(tf):
            th = th0.copy(); th[free] = tf; return resid(th)

        sol = least_squares(wrap, th0[free], bounds=(lb[free], ub[free]),
                            loss=self.cfg.loss, f_scale=self.cfg.f_scale,
                            x_scale="jac", max_nfev=5000)
        th = th0.copy(); th[free] = sol.x
        self.theta_ = th
        self.fit_info_ = dict(success=bool(sol.success), nfev=int(sol.nfev),
                              cost=float(sol.cost), message=sol.message)
        return self

    def summary(self):
        a0, a, c0, c, beta, kV, P0 = self._unpack(self.theta_)
        names = ["ln_q01", "ln_q03_q01", "ln_q09_q03", *self.cfg.extra_features]
        return dict(rho_lim_mmol_cm3=float(np.exp(a0)),
                    alpha_intercept_kJ=float(_softplus(c0) + 0.5),
                    alpha_coefs=dict(zip(names, map(float, c))),
                    beta_J_molK=float(beta), k_V=float(kV), P0_bar=float(P0),
                    feature_mean=dict(zip(names, map(float, self.mu_))),
                    feature_sd=dict(zip(names, map(float, self.sd_))),
                    fit_info=self.fit_info_)

    # ---- derived quantities
    def usable_capacity(self, mat_df, charge=(77.0, 100.0), discharge=(160.0, 5.0),
                        quantity="total"):
        """Deliverable capacity (wt%) between charge (T K, P bar) and discharge
        conditions for each row of mat_df (one row per material with q01..q09).
        quantity='total' is the material-level stored amount; use 'excess'
        to match literature excess values."""
        def at(T, P):
            d = mat_df.copy(); d["T"] = T; d["P_bar"] = P
            return self.predict(d, quantity)
        return at(*charge) - at(*discharge)

    def qst(self, mat_df, n_abs):
        p = self.material_params(mat_df)
        return isosteric_heat(n_abs, p["n_max"], p["alpha"])


# ------------------------------------------------------------- per-material fit
def fit_single_material(dm: pd.DataFrame, beta_J=18.0, P0_bar=14700.0,
                        wt_basis="adsorbent", fit_beta=None, fluid="Hydrogen",
                        unspecified_mode="error"):
    """Fit mD-A parameters (n_max, alpha, V_a[, beta]) to ONE material's
    measured isotherms. Gives the 'physics ceiling': how well the mD-A form
    itself can describe each material, independent of the N2 fingerprint.
    beta is fitted only when >= 2 temperatures are present (else fixed).

    Unspecified uptake definitions must be handled explicitly with
    unspecified_mode='excess' or 'absolute'.
    """
    T, P = dm["T"].to_numpy(float), dm["P_bar"].to_numpy(float)
    y = dm["uptake_wt"].to_numpy(float)

    if "uptake_type" in dm:
        qt = (
            dm["uptake_type"]
            .astype("string")
            .str.lower()
            .fillna("unspecified")
        )
    else:
        qt = pd.Series("unspecified", index=dm.index, dtype="string")

    allowed = {"excess", "absolute", "total", "unspecified"}
    unknown = sorted(set(qt.dropna().unique()) - allowed)

    if unknown:
        raise ValueError(
            f"Unknown uptake_type value(s): {unknown}"
        )

    if (qt == "unspecified").any():
        mode = str(unspecified_mode).lower()

        if mode == "error":
            raise ValueError(
                f"{int((qt == 'unspecified').sum())} rows have "
                "uptake_type='unspecified'. Choose "
                "unspecified_mode='excess' or 'absolute' explicitly."
            )

        if mode not in {"excess", "absolute"}:
            raise ValueError(
                "unspecified_mode must be 'error', "
                "'excess', or 'absolute'."
            )

        qt = qt.mask(qt == "unspecified", mode)

    qt = qt.to_numpy(dtype=str)
    rho = h2_density(T, P, fluid)
    if fit_beta is None:
        fit_beta = np.unique(np.round(T)).size >= 2
    Vg = float(dm["q09"].iloc[0]) * VM_N2_LIQ if "q09" in dm else 1.0

    def model(th):
        n_max, alpha, Va, beta = np.exp(th)
        n_abs = mda_absolute(T, P, n_max, alpha, beta, P0_bar)
        n = np.where(qt == "absolute", n_abs,
                     np.where(qt == "total", n_abs + rho * (Vg - Va), n_abs - rho * Va))
        return mmolg_to_wt(n, wt_basis)

    full0 = np.log([max(wt_to_mmolg(y.max()) * 2, 5.0), 3.5, Vg, beta_J])
    free = np.array([True, True, True, bool(fit_beta)])
    # V_a is only identifiable from high-pressure excess data
    if P.max() < 10 or not (qt == "excess").any():
        free[2] = False

    def full(tf):
        th = full0.copy(); th[free] = tf; return th
    sol = least_squares(lambda tf: model(full(tf)) - y, full0[free], max_nfev=5000)
    th = full(sol.x)
    yhat = model(th)
    n_max, alpha, Va, beta = np.exp(th)
    return dict(n_max=float(n_max), alpha=float(alpha), V_a=float(Va),
                beta=float(beta), beta_fitted=bool(fit_beta),
                rmse=float(np.sqrt(np.mean((yhat - y) ** 2))), n=len(y))


# ------------------------------------------------------------- evaluation
def doi_weights(groups):
    g = pd.Series(groups)
    return (1.0 / g.map(g.value_counts())).to_numpy()


def metrics(y, yhat, materials=None):
    e = yhat - y
    out = dict(n=len(y), R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
               RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
               bias=float(np.mean(e)), n_negative_pred=int((yhat < 0).sum()))
    if materials is not None:
        out["MAE_material_balanced"] = float(
            pd.Series(np.abs(e)).groupby(np.asarray(materials)).mean().mean())
    return out


def weighted_quantile(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def interval_halfwidths(abs_resid, groups, bins=None, levels=(0.90, 0.95)):
    """DOI-balanced residual quantiles (CV+-style). With `bins` (e.g. pressure
    bins), half-widths are computed per bin (group-conditional/Mondrian),
    giving heteroscedastic intervals."""
    w = doi_weights(groups)
    if bins is None:
        return {lv: weighted_quantile(abs_resid, w, lv) for lv in levels}
    out = {}
    for b in pd.unique(bins):
        m = np.asarray(bins) == b
        out[str(b)] = {lv: weighted_quantile(abs_resid[m], w[m], lv) for lv in levels}
    return out


P_BINS = [0, 0.1, 1, 5, 10, 20, 50, 100, np.inf]


def cross_validate(df, cfg=MDAConfig(), n_splits=5, seed=42, baseline=True):
    """DOI-grouped CV of the mD-A model (and optionally a point-wise
    gradient-boosting baseline on T, ln(1+P), q01, q03, q09)."""
    if "fold" in df:   # reuse the outer folds of the XGBoost analysis
        codes = {f: i for i, f in enumerate(sorted(df["fold"].unique()))}
        folds = df["fold"].map(codes).to_numpy(); n_splits = len(codes)
    else:
        rng = np.random.default_rng(seed)
        dois = np.array(df["doi"].unique(), dtype=object); rng.shuffle(dois)
        fold_of = {d: i % n_splits for i, d in enumerate(dois)}
        folds = df["doi"].map(fold_of).to_numpy()
    pred = np.full(len(df), np.nan); base = np.full(len(df), np.nan)
    per_fold = []
    for f in range(n_splits):
        tr, te = folds != f, folds == f
        dtr, dte = df[tr], df[te]
        m = MDAModel(cfg).fit(dtr, weights=doi_weights(dtr["doi"]))
        pred[te] = m.predict(dte)
        per_fold.append(metrics(dte["uptake_wt"].to_numpy(), pred[te]))
        if baseline:
            base[te] = _baseline_fit_predict(dtr, dte)
    out = df.copy()
    out["fold"] = folds
    out["pred_mda"] = pred
    if baseline: out["pred_baseline"] = base
    return out, per_fold


def _baseline_fit_predict(dtr, dte):
    def X(d):
        return np.column_stack([d["T"], np.log1p(d["P_bar"]), d["q01"], d["q03"], d["q09"]])
    try:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=600, max_depth=2, learning_rate=0.01,
                         subsample=0.9, colsample_bytree=0.9, reg_lambda=0.5,
                         random_state=42)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                          max_iter=400, random_state=42)
    m.fit(X(dtr), dtr["uptake_wt"])
    return m.predict(X(dte))


# ------------------------------------------------------------- demo data
def make_synthetic(n_materials=80, n_dois=35, seed=0):
    """Synthetic dataset with the same schema as the curated data, generated
    from known mD-A parameters (for testing the pipeline only)."""
    rng = np.random.default_rng(seed)
    rows = []
    doi_of = rng.integers(0, n_dois, n_materials)
    for i in range(n_materials):
        q01 = rng.uniform(3, 30)
        q03 = q01 * rng.uniform(1.03, 1.35)
        q09 = q03 * rng.uniform(1.02, 1.6)
        V_mic, V_tot = q01 * VM_N2_LIQ, q09 * VM_N2_LIQ
        rho_ads = 62 * np.exp(-0.25 * np.log(q03 / q01)) * rng.lognormal(0, 0.08)
        n_max = V_mic * rho_ads
        alpha = 3.1 + 0.6 * np.exp(-q01 / 8) + rng.normal(0, 0.15)  # small pores bind stronger
        temps = [77.0] if rng.random() < 0.6 else [77.0, 87.0, 298.0]
        pmax = rng.choice([1.2, 20.0, 50.0, 100.0], p=[0.45, 0.2, 0.2, 0.15])
        utype = rng.choice(["excess", "absolute"], p=[0.85, 0.15])
        for T in temps:
            P = np.geomspace(0.01, pmax, rng.integers(12, 40))
            n_abs = mda_absolute(T, P, n_max, alpha, 18.0, 14700.0)
            n = n_abs if utype == "absolute" else n_abs - h2_density(T, P) * 0.95 * V_tot
            y = mmolg_to_wt(n) + rng.normal(0, 0.03, P.size)
            for p_, y_ in zip(P, y):
                rows.append(dict(doi=f"10.0000/syn.{doi_of[i]}", material=f"M{i:03d}",
                                 T=T, P_bar=p_, uptake_wt=y_, uptake_type=utype,
                                 q01=q01, q03=q03, q09=q09))
    return pd.DataFrame(rows)


# ------------------------------------------------------------- plots / CLI
def _plots(cv, model, df, outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    fig, ax = plt.subplots(1, 2 if "pred_baseline" in cv else 1, figsize=(10, 4.5),
                           squeeze=False)
    cols = [("pred_mda", "mD-A (fingerprint → parameters)")]
    if "pred_baseline" in cv: cols.append(("pred_baseline", "Point-wise GBM baseline"))
    lim = [min(0, cv["uptake_wt"].min()), cv["uptake_wt"].max() * 1.1]
    for a, (c, t) in zip(ax[0], cols):
        a.scatter(cv["uptake_wt"], cv[c], s=6, alpha=0.4)
        a.plot(lim, lim, "k--", lw=1); a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel("Experimental uptake (wt%)"); a.set_ylabel("Predicted (wt%)")
        a.set_title(t, fontsize=10)
    fig.tight_layout(); fig.savefig(outdir / "parity_cv.png", dpi=150); plt.close(fig)

    # example predicted isotherms for 4 materials with multi-T or high-P data
    mats = (df.groupby("material")["P_bar"].max().sort_values(ascending=False)
            .index[:4])
    fig, axs = plt.subplots(1, len(mats), figsize=(4 * len(mats), 3.6), squeeze=False)
    for a, mat in zip(axs[0], mats):
        dm = df[df["material"] == mat]
        for T, g in dm.groupby("T"):
            ln = a.plot(g["P_bar"], g["uptake_wt"], "o", ms=3, label=f"{T:.0f} K exp")[0]
            Pg = np.geomspace(0.01, max(100, g["P_bar"].max()), 120)
            d = pd.DataFrame({"T": T, "P_bar": Pg, **{c: dm[c].iloc[0] for c in FP_COLS},
                              "uptake_type": dm["uptake_type"].iloc[0]
                              if "uptake_type" in dm else "excess"})
            a.plot(Pg, model.predict(d), "-", lw=1.2, color=ln.get_color())
        a.set_title(str(mat), fontsize=9); a.set_xlabel("P (bar)"); a.set_ylabel("wt%")
        a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(outdir / "example_isotherms.png", dpi=150); plt.close(fig)


def run(df, outdir, cfg=MDAConfig(), n_splits=5, external=None, ext_split_bar=None):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    need = {"doi", "material", "T", "P_bar", "uptake_wt", *FP_COLS}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    df = df.dropna(subset=list(need)).query("P_bar > 0").reset_index(drop=True)

    cv, per_fold = cross_validate(df, cfg, n_splits)
    y = cv["uptake_wt"].to_numpy()
    res = {"mda_cv": metrics(y, cv["pred_mda"].to_numpy(), cv["material"]),
           "mda_per_fold": per_fold}
    if "pred_baseline" in cv:
        res["baseline_cv"] = metrics(y, cv["pred_baseline"].to_numpy(), cv["material"])

    # error and bias by pressure bin
    cv["P_bin"] = pd.cut(cv["P_bar"], P_BINS)
    cv["abs_err_mda"] = (cv["pred_mda"] - cv["uptake_wt"]).abs()
    res["mda_by_pressure"] = (cv.groupby("P_bin", observed=True)
        .apply(lambda g: pd.Series(dict(n=len(g), MAE=g["abs_err_mda"].mean(),
               bias=(g["pred_mda"] - g["uptake_wt"]).mean())), include_groups=False)
        .reset_index().astype({"P_bin": str}).to_dict("records"))

    # intervals: global and pressure-conditional
    res["PI_halfwidths_global"] = interval_halfwidths(cv["abs_err_mda"].to_numpy(), cv["doi"])
    res["PI_halfwidths_by_pressure"] = interval_halfwidths(
        cv["abs_err_mda"].to_numpy(), cv["doi"], bins=cv["P_bin"].astype(str))

    # final model on all data
    final = MDAModel(cfg).fit(df, weights=doi_weights(df["doi"]))
    res["final_model"] = final.summary()

    # frozen-model external validation
    if external is not None:
        ex = external.dropna(subset=list(need - {"doi"} if "doi" not in external else need))
        ex = ex.query("P_bar > 0").reset_index(drop=True)
        ex["pred_mda"] = final.predict(ex)
        grp = "doi" if "doi" in ex else None
        res["external"] = {"combined": metrics(ex["uptake_wt"].to_numpy(),
                                               ex["pred_mda"].to_numpy(), ex["material"])}
        if grp:
            for g, d in ex.groupby(grp):
                res["external"][str(g)] = metrics(d["uptake_wt"].to_numpy(),
                                                  d["pred_mda"].to_numpy(), d["material"])
        if ext_split_bar is not None:
            for name, d in (("P<=split", ex[ex["P_bar"] <= ext_split_bar]),
                            ("P>split", ex[ex["P_bar"] > ext_split_bar])):
                if len(d) > 1:
                    res["external"][f"{name} ({ext_split_bar} bar)"] = metrics(
                        d["uptake_wt"].to_numpy(), d["pred_mda"].to_numpy(), d["material"])
        hw = res["PI_halfwidths_global"]
        e = (ex["pred_mda"] - ex["uptake_wt"]).abs()
        res["external"]["PI_coverage"] = {str(lv): float((e <= h).mean()) for lv, h in hw.items()}
        ex.to_csv(outdir / "external_predictions.csv", index=False)

    # isosteric heat at 10% filling for each material

    # physics ceiling: per-material free fits
    ceil = [dict(
            material=m,
            **fit_single_material(
                g,
                wt_basis=cfg.wt_basis,
                fluid=cfg.fluid,
                unspecified_mode=cfg.unspecified_mode
            )
        )
        for m, g in df.groupby("material")]
    ceil = pd.DataFrame(ceil)
    ceil.to_csv(outdir / "per_material_mda_fits.csv", index=False)
    res["physics_ceiling_median_rmse_wt"] = float(ceil["rmse"].median())

    # material-level summary: params + usable capacity
    mats = df.groupby("material").first().reset_index()
    p = final.material_params(mats)
    summ = mats[["material", "doi", *FP_COLS]].copy()
    for k in ("n_max", "alpha", "V_a"):
        summ[k] = p[k]
    summ["usable_77K100bar_to_160K5bar_wt"] = final.usable_capacity(mats)
    summ["qst_at_10pct_filling_kJ"] = isosteric_heat(0.1 * p["n_max"], p["n_max"], p["alpha"])
    summ["excess_77K_100bar_wt"] = final.predict(mats.assign(T=77.0, P_bar=100.0), "excess")
    summ.to_csv(outdir / "material_predictions.csv", index=False)

    cv.drop(columns=["P_bin"]).to_csv(outdir / "cv_predictions.csv", index=False)
    (outdir / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    _plots(cv, final, df, outdir)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="curated data (one row per H2 point)")
    ap.add_argument("--outdir", default="mda_results")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    ap.add_argument("--extra", nargs="*", default=[], help="extra feature columns")
    ap.add_argument("--fit-p0", action="store_true")
    ap.add_argument("--wt-basis", choices=["adsorbent", "total"], default="adsorbent")
    ap.add_argument("--unspecified-mode", choices=["error", "excess", "absolute"], default="error", help="how to handle uptake_type=unspecified")
    ap.add_argument("--folds", type=int, default=5,
                    help="number of DOI folds (ignored if the CSV has a 'fold' column)")
    ap.add_argument("--external", help="external validation CSV (same columns)")
    ap.add_argument("--ext-split-bar", type=float,
                    help="also report external metrics below/above this pressure")
    a = ap.parse_args()
    cfg = MDAConfig(
        extra_features=tuple(a.extra),
        fit_P0=a.fit_p0,
        wt_basis=a.wt_basis,
        unspecified_mode=a.unspecified_mode
    )
    if a.demo:
        df = make_synthetic()
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(a.outdir) / "synthetic_data.csv", index=False)
    elif a.csv:
        df = pd.read_csv(a.csv)
    else:
        ap.error("give a CSV path or --demo")
    ext = pd.read_csv(a.external) if a.external else None
    res = run(df, a.outdir, cfg, a.folds, ext, a.ext_split_bar)
    keys = ["mda_cv", "baseline_cv", "physics_ceiling_median_rmse_wt", "external"]
    print(json.dumps({k: res[k] for k in keys if k in res}, indent=2))
    print(json.dumps({k: res["final_model"][k] for k in
                      ("rho_lim_mmol_cm3", "alpha_intercept_kJ", "beta_J_molK", "k_V")}, indent=2))


if __name__ == "__main__":
    main()
