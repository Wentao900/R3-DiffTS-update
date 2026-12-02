"""Calibrated probabilistic trajectory sampling with text-conditioned uncertainty and scenario mixtures."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def empirical_crps(samples: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Compute exact empirical CRPS for samples of shape (N, S, H) against actual (N, H)."""
    # samples: (N, S, H), actual: (N, H)
    s_sorted = np.sort(samples, axis=1)
    n_draws = s_sorted.shape[1]
    ranks = np.arange(1, n_draws + 1, dtype=np.float64)[None, :, None]
    spread = np.sum((2.0 * ranks - n_draws - 1.0) * s_sorted, axis=1) / (n_draws ** 2)
    return np.mean(np.abs(samples - actual[:, None, :]), axis=1) - spread


def winkler_interval_score(samples: np.ndarray, actual: np.ndarray, alpha: float = 0.10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (interval_score, covered_mask, width) for nominal (1 - alpha) interval."""
    lo = np.quantile(samples, alpha / 2.0, axis=1)
    hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=1)
    width = hi - lo
    covered = ((actual >= lo) & (actual <= hi)).astype(np.float64)
    below = np.maximum(lo - actual, 0.0)
    above = np.maximum(actual - hi, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return score, covered, width


@dataclass
class CalibratedDistributionController:
    """Validation-calibrated residual distribution with text-controlled variance and scenario mixture.

    All parameters are fitted strictly on validation residuals (zero test leakage).
    Symmetric antithetic trajectory sampling guarantees exact preservation of point-forecast
    mean/median accuracy while calibrating coverage and enabling text-modulated risk dispersion.
    """
    cholesky_factor: np.ndarray  # (H, H)
    conformal_scale: float
    unc_beta: float
    unc_center: float
    min_scale: float = 0.55
    max_scale: float = 1.90
    alpha_level: float = 0.10

    @classmethod
    def fit(
        cls,
        val_pred: np.ndarray,
        val_actual: np.ndarray,
        val_unc: np.ndarray | None = None,
        val_donor_unc: np.ndarray | None = None,
        *,
        alpha_level: float = 0.10,
        cov_shrinkage: float = 0.25,
        beta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.4, 1.8),
        require_beat_donor: bool = True,
        min_scale: float = 0.55,
        max_scale: float = 1.90,
    ) -> "CalibratedDistributionController":
        resid = np.asarray(val_actual - val_pred, dtype=np.float64)  # (N_val, H)
        n_val, h = resid.shape
        if n_val < 3:
            std = np.maximum(np.std(resid, axis=0), 1e-3)
            return cls(np.diag(std), 1.0, 0.0, 0.0, min_scale, max_scale, alpha_level)

        # Zero-mean second moment (captures both variance and residual bias magnitude per horizon).
        raw_cov = (resid.T @ resid) / max(n_val, 1)
        diag_cov = np.diag(np.maximum(np.diag(raw_cov), 1e-8))
        cov = (1.0 - cov_shrinkage) * raw_cov + cov_shrinkage * diag_cov
        # Ensure strict positive definiteness.
        cov = cov + np.eye(h) * (1e-6 * float(np.mean(np.diag(cov))) + 1e-8)
        chol = np.linalg.cholesky(cov)

        # Split-conformal / finite-sample quantile calibration so marginal (1 - alpha) interval hits nominal coverage.
        marginal_sd = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        norm_abs = np.abs(resid) / marginal_sd[None, :]
        target_q = min((1.0 - alpha_level) * (1.0 + 1.0 / max(n_val, 1)), 0.995)
        emp_q = float(np.quantile(norm_abs, target_q))
        z_nom = float(norm.ppf(1.0 - alpha_level / 2.0))
        conformal_scale = float(np.clip(emp_q / max(z_nom, 1e-6), 0.5, 2.5))

        # Calibrate text uncertainty sensitivity beta_u strictly on validation CRPS + Gaussian NLL,
        # requiring real text uncertainty to beat both beta=0 and matched donor uncertainty!
        unc_beta = 0.0
        unc_center = 0.0
        if val_unc is not None:
            u = np.asarray(val_unc, dtype=np.float64).reshape(n_val)
            active = u > 1e-8
            if active.sum() >= 8 and float(np.std(u[active])) > 1e-4:
                unc_center = float(np.mean(u[active]))
                base_sd = marginal_sd[None, :] * conformal_scale
                base_nll = cls._gaussian_nll(resid, base_sd)
                base_crps = cls._gaussian_crps(resid, base_sd)

                d_u = np.asarray(val_donor_unc, dtype=np.float64).reshape(n_val) if val_donor_unc is not None else None
                best_crps = base_crps
                for beta in beta_grid:
                    if beta == 0.0:
                        continue
                    s_real = cls._scale_from_unc(u, beta, unc_center, min_scale, max_scale)
                    sd_real = base_sd * s_real[:, None]
                    crps_r = cls._gaussian_crps(resid, sd_real)
                    nll_r = cls._gaussian_nll(resid, sd_real)
                    if crps_r < best_crps - 1e-7 and nll_r < base_nll - 1e-7:
                        if require_beat_donor and d_u is not None:
                            s_don = cls._scale_from_unc(d_u, beta, unc_center, min_scale, max_scale)
                            sd_don = base_sd * s_don[:, None]
                            if not (crps_r < cls._gaussian_crps(resid, sd_don) and nll_r < cls._gaussian_nll(resid, sd_don)):
                                continue
                        best_crps = crps_r
                        unc_beta = float(beta)

        return cls(
            cholesky_factor=chol,
            conformal_scale=conformal_scale,
            unc_beta=unc_beta,
            unc_center=unc_center,
            min_scale=min_scale,
            max_scale=max_scale,
            alpha_level=alpha_level,
        )

    @staticmethod
    def _scale_from_unc(u: np.ndarray, beta: float, center: float, lo: float, hi: float) -> np.ndarray:
        active = u > 1e-8
        delta = np.clip(u - center, -0.45, 0.45)
        return np.where(active, np.clip(np.exp(beta * delta), lo, hi), 1.0)

    @staticmethod
    def _gaussian_nll(resid: np.ndarray, sd: np.ndarray) -> float:
        var = np.maximum(sd ** 2, 1e-10)
        return float(np.mean(0.5 * (np.log(2.0 * np.pi * var) + (resid ** 2) / var)))

    @staticmethod
    def _gaussian_crps(resid: np.ndarray, sd: np.ndarray) -> float:
        s = np.maximum(sd, 1e-8)
        z = resid / s
        crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
        return float(np.mean(crps))

    def dispersion_scale(self, text_unc: np.ndarray | None, n_windows: int, *, override_beta: float | None = None) -> np.ndarray:
        beta = self.unc_beta if override_beta is None else float(override_beta)
        if text_unc is None or beta <= 0.0:
            return np.ones(n_windows, dtype=np.float64)
        u = np.asarray(text_unc, dtype=np.float64).reshape(n_windows)
        return self._scale_from_unc(u, beta, self.unc_center, self.min_scale, self.max_scale)

    def sample(
        self,
        point_pred: np.ndarray,
        n_samples: int = 50,
        *,
        seed: int = 2025,
        text_unc: np.ndarray | None = None,
        override_beta: float | None = None,
        alt_pred: np.ndarray | None = None,
        scenario_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw (N, n_samples, H) calibrated, temporally-correlated trajectories.

        Uses antithetic pairs so sample mean/median stays centered on `point_pred`
        (zero degradation to MSE/MAE when `alt_pred` is None).
        """
        mu = np.asarray(point_pred, dtype=np.float64)
        n_win, h = mu.shape
        rng = np.random.default_rng(seed)

        # Antithetic standard normal draws (N, S, H) for exact zero-mean symmetry.
        half = n_samples // 2
        z_half = rng.standard_normal((n_win, half, h))
        if n_samples % 2 == 1:
            z = np.concatenate([z_half, -z_half, np.zeros((n_win, 1, h))], axis=1)
        else:
            z = np.concatenate([z_half, -z_half], axis=1)

        # Correlate across horizon steps via Cholesky factor L and apply conformal + text-uncertainty scale.
        corr_eps = np.einsum("nsh,kh->nsk", z, self.cholesky_factor) * self.conformal_scale
        scales = self.dispersion_scale(text_unc, n_win, override_beta=override_beta)
        corr_eps = corr_eps * scales[:, None, None]

        if alt_pred is not None and scenario_prob is not None:
            alt = np.asarray(alt_pred, dtype=np.float64)
            p = np.clip(np.asarray(scenario_prob, dtype=np.float64).reshape(n_win), 0.0, 1.0)
            # Stratified scenario assignment across draws so mixture weights are exact.
            u_rank = (np.arange(n_samples, dtype=np.float64) + 0.5) / n_samples  # (S,)
            use_alt = u_rank[None, :] < p[:, None]  # (N, S)
            centers = np.where(use_alt[:, :, None], alt[:, None, :], mu[:, None, :])
            return centers + corr_eps

        return mu[:, None, :] + corr_eps
