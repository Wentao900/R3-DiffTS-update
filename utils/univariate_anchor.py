"""Strictly univariate (K=1), leak-free Residual Anchor + MCD-TSF calendar timestamp helper.

Provides:
  - `build_mcd_time_features(dates, freq)`: exact GluonTS/MCD-TSF calendar encodings
    (`m` -> 1D [MonthOfYear], `w` -> 2D [DayOfMonth, WeekOfYear], `d` -> 3D).
  - `UnivariateResidualAnchor`: closed-form dimensionality-scaled Ridge linear anchor
    fitted strictly on `train`, with hyperparameters selected strictly on `val` MSE,
    and chronological blocked out-of-fold (OOF) predictions on `train` so the downstream
    residual diffusion model trains on true out-of-sample residuals with zero leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from utils.timefeatures import time_features

DOMAIN_FREQ = {
    "Agriculture": "m",
    "Economy": "m",
    "SocialGood": "m",
    "Traffic": "m",
    "Security": "m",
    "Climate": "w",
    "Energy": "w",
    "Health_US": "w",
    "Health_AFR": "w",
    "Environment": "d",
}

TIMESTEP_DIM_BY_FREQ = {"m": 1, "w": 2, "d": 3}

# Exact published MCD-TSF Appendix Table 6/7 single-horizon H=12 test metrics (arXiv:2504.19669).
MCD_TSF_PUBLISHED_H12 = {
    "Agriculture": (0.219, 0.323),
    "Climate": (0.864, 0.763),
    "Economy": (0.245, 0.380),
    "Energy": (0.088, 0.220),
    "Health_US": (1.026, 0.651),
    "SocialGood": (0.950, 0.531),
    "Traffic": (0.097, 0.164),
}


def build_mcd_time_features(dates, freq: str) -> np.ndarray:
    """Return `(N, D_freq)` float32 calendar features identical to official MCD-TSF."""
    dt_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    feats = time_features(dt_idx, freq=freq).T.astype(np.float32)
    return feats


def calendar_harmonics(dates, freq: str) -> np.ndarray:
    """Smooth low-order Fourier calendar harmonics strictly from known calendar dates."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    if freq == "m":
        phase = 2.0 * np.pi * (d.month.to_numpy(dtype=np.float64) - 1.0) / 12.0
        feats = [np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase)]
    elif freq == "w":
        woy = d.isocalendar().week.to_numpy(dtype=np.float64)
        phase = 2.0 * np.pi * (woy - 1.0) / 52.1775
        feats = [
            np.sin(phase), np.cos(phase),
            np.sin(2.0 * phase), np.cos(2.0 * phase),
            np.sin(3.0 * phase), np.cos(3.0 * phase),
        ]
    else:
        doy = d.dayofyear.to_numpy(dtype=np.float64)
        dow = d.dayofweek.to_numpy(dtype=np.float64)
        p_yr = 2.0 * np.pi * (doy - 1.0) / 365.25
        p_wk = 2.0 * np.pi * dow / 7.0
        feats = [np.sin(p_yr), np.cos(p_yr), np.sin(2.0 * p_yr), np.cos(2.0 * p_yr), np.sin(p_wk), np.cos(p_wk)]
    return np.stack(feats, axis=1).astype(np.float64)


def _extract_anchor_blocks(
    z: np.ndarray,
    cal: np.ndarray,
    origins: np.ndarray,
    history: int,
    freq: str,
    pred_len: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    period = 12 if freq == "m" else (52 if freq == "w" else 7)
    Y = np.stack([z[int(o) : int(o) + pred_len] for o in origins]).astype(np.float64)
    last = z[origins - 1].astype(np.float64)[:, None]
    H = np.stack([z[int(o) - history : int(o)] for o in origins]).astype(np.float64)
    C = cal[origins - 1].astype(np.float64)
    d_mean_all = H.mean(axis=1, keepdims=True) - last
    d_mean_half = H[:, history // 2 :].mean(axis=1, keepdims=True) - last
    if history > period and period >= pred_len:
        seas_prof = H[:, -period:][:, :pred_len] - H[:, -period - 1, None]
    else:
        seas_prof = np.zeros((len(origins), pred_len), dtype=np.float64)
    blocks = {
        "ar1": last,
        "compact": np.concatenate([d_mean_all, d_mean_half, seas_prof, C], axis=1),
        "anchored": np.concatenate([H - last, C], axis=1),
        "direct": np.concatenate([H, C], axis=1),
    }
    return Y, last, blocks


def _fit_ridge(x, y, alpha, intercept, robust=False):
    reg = Ridge(alpha=alpha, fit_intercept=intercept).fit(x, y)
    if robust:
        # Reweight complete paths to limit the influence of isolated extreme episodes.
        for _ in range(3):
            gap = np.mean(np.abs(reg.predict(x) - y), axis=1)
            cutoff = max(1.5 * float(np.median(gap)), 1e-6)
            reg.fit(x, y, sample_weight=np.minimum(1.0, cutoff / np.maximum(gap, 1e-8)))
    return reg


def _forward_ridge_predictions(origins, x, target, last, pred_len, alpha, fit_intercept, is_delta, folds, *, robust=False):
    predictions = np.repeat(last, pred_len, axis=1)
    for block in np.array_split(np.arange(len(origins)), folds):
        if not len(block):
            continue
        eligible = origins + pred_len <= origins[block[0]]
        if eligible.sum() < max(16, x.shape[1] // 2):
            continue
        reg = _fit_ridge(x[eligible], target[eligible], alpha, fit_intercept, robust)
        predictions[block] = reg.predict(x[block]) + (last[block] if is_delta else 0.0)
    return predictions


def rolling_boundaries(history, pred_len, train_end, folds):
    """Return expanding train cutoffs and disjoint held-out label ranges."""
    first = max(history + 3 * pred_len, train_end // 2)
    edges = np.linspace(first, train_end, folds + 1, dtype=int)
    ranges = list(zip(edges[:-1], edges[1:]))
    if any(stop - start < pred_len + 2 for start, stop in ranges):
        raise ValueError("Insufficient history for the rolling anchor protocol")
    return [(int(start), int(stop)) for start, stop in ranges]


def _rolling_anchor_features(z, dates, origins, history, freq, pred_len):
    dates = pd.DatetimeIndex(dates)
    cal = calendar_harmonics(dates, freq)
    actual, last, blocks = _extract_anchor_blocks(
        z, cal, origins, history, freq, pred_len,
    )
    past = z[origins[:, None] + np.arange(-history, 0)]
    recent = np.column_stack([past[:, -k:].mean(1) for k in (1, 2, 4, 8, 13)])
    jumps = np.diff(past, axis=1)
    ordinary = np.maximum(np.median(np.abs(jumps), axis=1), 0.05)
    # Give recent jumps a separately fitted coefficient, preserving their sign.
    innovation = jumps[:, -1] * (np.abs(jumps[:, -1]) > 3 * ordinary)
    blocks["recent"] = np.column_stack([recent, innovation, cal[origins - 1]])

    offsets = pd.DateOffset(years=1)
    query = dates.to_numpy()[origins[:, None] + np.arange(-4, pred_len)].reshape(-1)
    prior_dates = (pd.DatetimeIndex(query) - offsets).to_numpy().reshape(-1, 4 + pred_len)
    same_year = []
    day = np.timedelta64(1, "D")
    radius = {"w": 10, "m": 20, "d": 3}[freq]
    for i, origin in enumerate(origins):
        # Calendar matching uses only historical values, including when week numbers repeat.
        history_dates = dates[origin - history:origin].to_numpy()
        distance = np.abs((history_dates[:, None] - prior_dates[i][None, :]) / day)
        weights = np.maximum(0.0, 1.0 - distance / radius)
        mass = weights.sum(axis=0)
        curve = past[i] @ weights / np.maximum(mass, 1e-12)
        same_year.append(np.where(mass > 0, curve, last[i, 0]))
    seasonal = np.asarray(same_year)
    blocks["calendar"] = np.column_stack([
        recent, seasonal[:, 4:], recent[:, 2] - seasonal[:, :4].mean(1),
        cal[origins - 1],
    ])
    return actual, last, blocks


def fit_rolling_anchor(z, dates, train_end, val_origins, test_origins, *, history, freq, pred_len,
                       incumbent=None):
    """Select on expanding folds, with a latest-validation check when an incumbent is supplied."""
    train = np.arange(history, train_end - pred_len + 1)
    origins = np.concatenate([train, val_origins, test_origins])
    actual, last, features = _rolling_anchor_features(z, dates, origins, history, freq, pred_len)
    train_count = len(train)
    ranges = rolling_boundaries(history, pred_len, train_end, 3)
    folds = []
    for start, stop in ranges:
        held = (train >= start) & (train + pred_len <= stop)
        fit = train + pred_len <= start
        err = last[:train_count][held] - actual[:train_count][held]
        scale = np.maximum([np.mean(err**2), np.mean(np.abs(err))], 1e-8)
        folds.append((fit, held, scale))

    best = None
    best_score = 1.0
    if incumbent is not None:
        valid = slice(train_count, train_count + len(val_origins))
        incumbent_error = incumbent.val_pred - actual[valid]
        guard = np.asarray([np.mean(incumbent_error**2), np.mean(np.abs(incumbent_error))])
        if incumbent.mode == "persistence":
            incumbent_ratios = np.ones((len(folds), 2))
        else:
            x = features[incumbent.mode][:train_count]
            y = actual[:train_count] - last[:train_count] if incumbent.is_delta else actual[:train_count]
            incumbent_ratios = []
            for fit, held, scale in folds:
                reg = _fit_ridge(x[fit], y[fit], incumbent.alpha_eff, incumbent.fit_intercept)
                err = reg.predict(x[held]) - y[held]
                incumbent_ratios.append(np.asarray([np.mean(err**2), np.mean(np.abs(err))]) / scale)
            incumbent_ratios = np.asarray(incumbent_ratios)
        best_score = float(0.75 * incumbent_ratios.mean() + 0.25 * incumbent_ratios.max())
    for mode, is_delta, intercept in [
        ("ar1", False, True), ("compact", True, False), ("anchored", True, False),
        ("direct", False, True), ("recent", False, True), ("calendar", False, True),
    ]:
        all_x = features[mode]
        x = all_x[:train_count]
        target = actual[:train_count] - last[:train_count] if is_delta else actual[:train_count]
        options = [(alpha, False) for alpha in (0.05, 0.5, 2.0, 10.0, 50.0)]
        if mode in ("recent", "calendar", "compact"):
            options.extend((alpha, True) for alpha in (0.5, 2.0, 10.0))
        for alpha_unit, robust in options:
            alpha = alpha_unit * x.shape[1]
            errors = []
            for fit, held, scale in folds:
                reg = _fit_ridge(x[fit], target[fit], alpha, intercept, robust)
                err = reg.predict(x[held]) - target[held]
                errors.append(np.asarray([np.mean(err**2), np.mean(np.abs(err))]) / scale)
            ratios = np.stack(errors)
            score = float(0.75 * ratios.mean() + 0.25 * ratios.max())
            if score >= best_score - 1e-8:
                continue
            if incumbent is not None:
                reg = _fit_ridge(x, target, alpha, intercept, robust)
                val = reg.predict(all_x[valid]) + (last[valid] if is_delta else 0.0)
                err = val - actual[valid]
                if np.any(np.asarray([np.mean(err**2), np.mean(np.abs(err))]) > guard):
                    continue
            best_score = score
            best = (mode, alpha_unit, alpha, is_delta, intercept, robust)
    if best is None and incumbent is not None:
        return incumbent
    if best is None:
        mode, alpha_unit, alpha, is_delta, intercept, robust = "persistence", float("inf"), float("inf"), True, False, False
        oof = np.repeat(last[:train_count], pred_len, axis=1)
        pred = np.repeat(last[train_count:], pred_len, axis=1)
    else:
        mode, alpha_unit, alpha, is_delta, intercept, robust = best
        all_x = features[mode]
        x, y = all_x[:train_count], actual[:train_count]
        target = y - last[:train_count] if is_delta else y
        reg = _fit_ridge(x, target, alpha, intercept, robust)
        pred = reg.predict(all_x[train_count:]) + (last[train_count:] if is_delta else 0.0)
        oof = _forward_ridge_predictions(
            train, x, target, last[:train_count], pred_len, alpha, intercept, is_delta, 5, robust=robust,
        )
    val, test = pred[:len(val_origins)], pred[len(val_origins):]
    val_mse = float(np.mean((val - actual[train_count:train_count + len(val)]) ** 2))
    return UnivariateResidualAnchor(mode, alpha_unit, alpha, is_delta, intercept, val_mse, oof, val, test, robust)


@dataclass
class UnivariateResidualAnchor:
    """Strictly univariate (K=1) closed-form linear residual anchor with leak-free train OOF."""
    mode: str
    alpha_unit: float
    alpha_eff: float
    is_delta: bool
    fit_intercept: bool
    val_mse: float
    train_oof_pred: np.ndarray
    val_pred: np.ndarray
    test_pred: np.ndarray
    robust: bool = False

    @classmethod
    def fit_and_select(
        cls,
        z: np.ndarray,
        dates,
        train_origins: np.ndarray,
        val_origins: np.ndarray,
        test_origins: np.ndarray,
        *,
        history: int,
        freq: str,
        pred_len: int = 12,
        n_oof_folds: int = 5,
    ) -> "UnivariateResidualAnchor":
        cal = calendar_harmonics(dates, freq)
        Y_tr, B_tr, F_tr = _extract_anchor_blocks(z, cal, train_origins, history, freq, pred_len)
        Y_va, B_va, F_va = _extract_anchor_blocks(z, cal, val_origins, history, freq, pred_len)
        _, B_te, F_te = _extract_anchor_blocks(z, cal, test_origins, history, freq, pred_len)

        # Candidate 0: exact last-value persistence (alpha -> inf)
        best_vm = float(np.mean((B_va - Y_va) ** 2))
        best_cfg = ("persistence", float("inf"), float("inf"), True, False)
        best_va = np.repeat(B_va, pred_len, axis=1)
        best_te = np.repeat(B_te, pred_len, axis=1)

        # Dimensionality-scaled ridge penalty: alpha_eff = alpha_unit * D (unit prior variance per feature).
        specs = [
            ("ar1", False, True),
            ("compact", True, False),
            ("anchored", True, False),
            ("direct", False, True),
        ]
        for key, is_delta, fit_int in specs:
            D = F_tr[key].shape[1]
            target_tr = (Y_tr - B_tr) if is_delta else Y_tr
            base_va = B_va if is_delta else 0.0
            base_te = B_te if is_delta else 0.0
            for a_unit in (0.5, 2.0, 10.0, 50.0, 200.0):
                alpha_eff = float(a_unit * D)
                reg = Ridge(alpha=alpha_eff, fit_intercept=fit_int).fit(F_tr[key], target_tr)
                p_va = base_va + reg.predict(F_va[key])
                vm = float(np.mean((p_va - Y_va) ** 2))
                if vm < best_vm - 1e-8:
                    best_vm = vm
                    best_cfg = (key, float(a_unit), alpha_eff, is_delta, fit_int)
                    best_va = p_va
                    best_te = base_te + reg.predict(F_te[key])

        mode, a_unit, alpha_eff, is_delta, fit_int = best_cfg
        # Each expanding fold fits on targets that have ended before its first origin.
        if mode == "persistence":
            train_oof = np.repeat(B_tr, pred_len, axis=1)
        else:
            X_all = F_tr[mode]
            target_all = (Y_tr - B_tr) if is_delta else Y_tr
            train_oof = _forward_ridge_predictions(
                train_origins, X_all, target_all, B_tr, pred_len,
                alpha_eff, fit_int, is_delta, n_oof_folds,
            )

        return cls(
            mode=mode,
            alpha_unit=a_unit,
            alpha_eff=alpha_eff,
            is_delta=is_delta,
            fit_intercept=fit_int,
            val_mse=best_vm,
            train_oof_pred=train_oof.astype(np.float64),
            val_pred=best_va.astype(np.float64),
            test_pred=best_te.astype(np.float64),
        )


def forecast_error(error):
    return np.array([np.mean(error**2), np.mean(np.abs(error))])


def shock_recovery(z, fit_end, past, forecast, quantile, decay):
    """Blend the forecast toward a decaying deviation from the pre-jump level."""
    changes = np.diff(past, axis=1)[:, -6:]
    index = np.argmax(np.abs(changes), axis=1)
    amplitude = np.max(np.abs(changes), axis=1)
    threshold = max(float(np.quantile(np.abs(np.diff(z[:fit_end])), quantile)), 1e-6)
    prehistory = past[:, -12:-1]
    baseline = np.median(np.take_along_axis(prehistory, index[:, None] + np.arange(6), axis=1), axis=1)
    curve = baseline[:, None] + (past[:, -1] - baseline)[:, None] * np.exp(
        -np.arange(1, forecast.shape[1] + 1) / decay
    )
    weight = np.clip((amplitude - threshold) / threshold, 0.0, 1.0)
    return forecast + weight[:, None] * (curve - forecast), weight > 0


def apply_anchor_correction(data, origins, base, choice):
    history = data["history"]
    family, *params = choice
    z, cutoff, anchor = data["z"], data["train_end"], data["anchor"]
    if family == "shock":
        past = z[origins[:, None] + np.arange(-history, 0)]
        return shock_recovery(z, cutoff, past, base, *params)
    if family == "median_bias":
        strength, = params
        train = data["train_origins"]
        tail = slice(len(train) // 2, None)
        residual = z[train[tail, None] + np.arange(base.shape[1])] - anchor.train_oof_pred[tail]
        return base + strength * np.median(residual, axis=0), np.ones(len(base), dtype=bool)
    return base.copy(), np.zeros(len(base), dtype=bool)


def select_anchor_correction(data, blocks):
    """Compare two low-cost forecast corrections in chronological validation."""
    blocks = [*blocks, (data, data["anchor"].val_pred)]
    candidates = [
        ("shock", q, decay) for q in (0.9, 0.95, 0.975) for decay in (3.0, 6.0, 12.0)
    ] + [("median_bias", strength) for strength in (0.5, 1.0)]
    best_score = 1.0 - 0.001
    selected = ("none",)
    audit = []
    for choice in candidates:
        ratios, active = [], []
        for block, base in blocks:
            forecast, used = apply_anchor_correction(block, block["val_origins"], base, choice)
            actual = block["val_actual"]
            baseline_error = forecast_error(base - actual)
            error = forecast_error(forecast - actual)
            # A perfect baseline can tie, but any introduced error must be rejected.
            ratios.append(np.where(
                baseline_error > 1e-12,
                error / np.maximum(baseline_error, 1e-12),
                1.0 + error / 1e-12,
            ))
            active.append(int(used.sum()))
        ratios = np.asarray(ratios)
        audit.append(dict(choice=choice, ratios=ratios.tolist(), active=active))
        if (ratios <= 1.0 + 1e-8).all() and ratios.mean() < best_score:
            best_score, selected = float(ratios.mean()), choice
    return selected, audit


def _recent_anchor_inputs(block, dates, freq, origins):
    train = block["train_origins"]
    horizon = block["pred_len"]
    all_origins = np.concatenate((train, origins))
    actual, last, fields = _rolling_anchor_features(
        block["z"], dates, all_origins, block["history"], freq, horizon,
    )
    seasonal = fields["calendar"][:, 5:5 + horizon]
    recent = fields["recent"]
    features = np.column_stack((
        recent[:, :5] - last, recent[:, 5], seasonal - last,
        calendar_harmonics(dates, freq)[all_origins - 1], last,
    ))
    split = len(train)
    return features[:split], (actual - last)[:split], features[split:], last[split:]


def _predict_recent_anchor(inputs, half_life, penalty):
    train, actual, future, last = inputs
    age = np.arange(len(train) - 1, -1, -1)
    recency = np.exp2(-age / (half_life * len(train)))
    model = Ridge(alpha=penalty * train.shape[1])
    model.fit(train, actual, sample_weight=recency)
    for _ in range(3):
        errors = np.abs(model.predict(train) - actual)
        scale = np.maximum(1.5 * np.median(errors, axis=0), 0.01)
        robust_weight = np.minimum(1.0, scale / np.maximum(errors, 1e-6)).mean(1)
        model.fit(train, actual, sample_weight=recency * robust_weight)
    return last + model.predict(future)


def select_recent_anchor(data, blocks, freq):
    """Blend a recency- and error-weighted seasonal ridge fit with the anchor."""
    dates = data["numeric"].date
    history = [(block, baseline, _recent_anchor_inputs(block, dates, freq, block["val_origins"]))
               for block, baseline in [*blocks, (data, data["anchor"].val_pred)]]
    baselines = np.stack([forecast_error(base - block["val_actual"]) for block, base, _ in history])
    best_score, choice, audit = 1.0 - 0.001, None, []
    for half_life in (0.25, 0.5, 1.0):
        for penalty in (0.25, 1.0, 4.0):
            proposals = [_predict_recent_anchor(inputs, half_life, penalty) for _, _, inputs in history]
            for weight in (0.25, 0.5, 1.0):
                errors = np.stack([
                    forecast_error(base + weight * (proposal - base) - block["val_actual"])
                    for proposal, (block, base, _) in zip(proposals, history)
                ])
                ratios = np.where(
                    baselines > 1e-12, errors / np.maximum(baselines, 1e-12), 1.0 + errors / 1e-12,
                )
                score = float(0.75 * ratios.mean() + 0.25 * ratios.max())
                audit.append(dict(choice=(half_life, penalty, weight), ratios=ratios.tolist(), score=score))
                if (ratios[-1] < 1).all() and (ratios.mean(0) < 1).all() and score < best_score:
                    best_score = score
                    choice = half_life, penalty, weight
    if choice is None:
        return choice, audit, None, None
    half_life, penalty, weight = choice
    val, test = (data["anchor"].val_pred, data["anchor"].test_pred)
    origins = np.concatenate((data["val_origins"], data["test_origins"]))
    proposal = _predict_recent_anchor(_recent_anchor_inputs(data, dates, freq, origins), half_life, penalty)
    val_proposal, test_proposal = np.split(proposal, [len(val)])
    return choice, audit, val + weight * (val_proposal - val), test + weight * (test_proposal - test)


def rolling_anchor_folds(data, freq):
    """Fit each historical anchor using a disjoint inner and outer validation block."""
    history, pred_len = data["history"], data["pred_len"]
    values, dates = data["numeric"].OT.to_numpy(dtype=np.float64), data["numeric"].date
    for start, stop in rolling_boundaries(history, pred_len, data["train_end"], 3):
        fit_end = start - max(2 * pred_len, start // 10)
        train = np.arange(history, fit_end - pred_len + 1)
        inner = np.arange(fit_end, start - pred_len + 1)
        valid = np.arange(start, stop - pred_len + 1)
        scale = values[:fit_end].std()
        if scale <= 0:
            raise ValueError("Rolling training prefix needs a positive target standard deviation")
        z = (values - values[:fit_end].mean()) / scale
        anchor_args = dict(history=history, freq=freq, pred_len=pred_len)
        incumbent = UnivariateResidualAnchor.fit_and_select(z, dates, train, inner, valid, **anchor_args)
        anchor = fit_rolling_anchor(
            z, dates, fit_end, inner, valid, incumbent=incumbent, **anchor_args,
        )
        actual = z[valid[:, None] + np.arange(pred_len)]
        yield dict(z=z, history=history, train_end=fit_end, train_origins=train, val_origins=valid, anchor=anchor,
                   val_actual=actual, start=start, stop=stop, pred_len=pred_len)
