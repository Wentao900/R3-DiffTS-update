"""A two-coefficient forecast curve conditioned on the seven SymDiff v3 text features."""
from dataclasses import dataclass

import numpy as np


def _basis(horizon):
    if horizon < 2:
        raise ValueError("Expected at least two forecast steps")
    slope = np.arange(horizon, dtype=float) - (horizon - 1) / 2
    return np.column_stack((np.full(horizon, 1 / np.sqrt(horizon)), slope / np.linalg.norm(slope)))


def _controls(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
        raise ValueError("Expected finite CTI controls with shape (windows, 7)")
    return values


def _active_training(controls, residuals):
    return np.isfinite(residuals).all(axis=1) & (np.abs(controls).sum(axis=1) > 1e-6)


@dataclass(frozen=True)
class LinearHorizonHead:
    weights: np.ndarray
    horizon: int

    @classmethod
    def fit(cls, controls, residuals, alpha):
        """Fit level and slope using a ridge penalty per active training example."""
        x = _controls(controls)
        residuals = np.asarray(residuals, dtype=float)
        if residuals.ndim != 2 or len(residuals) != len(x):
            raise ValueError("Expected one training residual path per control")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge penalty must be finite and positive")
        horizon = residuals.shape[1]
        basis = _basis(horizon)
        active = _active_training(x, residuals)
        x = x[active]
        if len(x) < 8:
            return cls(np.zeros((7, 2)), horizon)
        target = residuals[active] @ basis
        gram = x.T @ x + len(x) * alpha * np.eye(x.shape[1])
        return cls(np.linalg.solve(gram, x.T @ target), horizon)

    def predict(self, controls):
        """Return an additive forecast correction. A missing report gives exactly zero."""
        return (_controls(controls) @ self.weights) @ _basis(self.horizon).T


def _errors(residual):
    return np.array([np.mean(residual**2), np.mean(np.abs(residual))])


def select_linear_horizon_head(
    train_controls, train_residuals, val_controls, val_donor_controls, val_base, val_actual,
    *, eligible, paired,
):
    """Select on validation only. Fallback windows are excluded from both comparisons."""
    train_controls = _controls(train_controls)
    train_residuals = np.asarray(train_residuals, dtype=float)
    real, donor = _controls(val_controls), _controls(val_donor_controls)
    val_base, val_actual = np.asarray(val_base, dtype=float), np.asarray(val_actual, dtype=float)
    if (
        val_base.ndim != 2 or val_actual.shape != val_base.shape or len(val_base) != len(real)
        or donor.shape != real.shape or not np.isfinite(val_base).all() or not np.isfinite(val_actual).all()
    ):
        raise ValueError("Validation forecasts, labels and controls must be finite and aligned")
    horizon = val_base.shape[1]
    if horizon < 2 or train_residuals.shape != (len(train_controls), horizon):
        raise ValueError("Training residuals must match the validation horizon")
    eligible, paired = np.asarray(eligible), np.asarray(paired)
    if any(mask.dtype != bool or mask.shape != (len(real),) for mask in (eligible, paired)):
        raise ValueError("Expected boolean eligibility and donor masks aligned to validation windows")
    paired = paired & eligible
    active_train = _active_training(train_controls, train_residuals)
    best = LinearHorizonHead(np.zeros((7, 2)), horizon)
    audit = dict(selected_alpha=None, active_train=int(active_train.sum()), eligible=int(eligible.sum()),
                 paired=int(paired.sum()), candidates=[])
    # Same sample-support floors used for the v3 adapter.
    if active_train.sum() < 8 or paired.sum() < 5:
        return best, audit

    residual = val_base - val_actual
    baseline = _errors(residual[eligible])
    audit["baseline"] = baseline.tolist()
    best_mse = baseline[0]
    for alpha in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0):
        head = LinearHorizonHead.fit(train_controls, train_residuals, alpha)
        real_residual = residual + head.predict(real)
        real_score = _errors(real_residual[eligible])
        real_paired = _errors(real_residual[paired])
        donor_paired = _errors(residual[paired] + head.predict(donor[paired]))
        passes = bool(np.all(real_score < baseline - 1e-7) and np.all(real_paired < donor_paired - 1e-7))
        audit["candidates"].append(dict(alpha=alpha, real=real_score.tolist(),
                                        real_paired=real_paired.tolist(), donor_paired=donor_paired.tolist(),
                                        passes=passes))
        if passes and real_score[0] < best_mse - 1e-7:
            best, best_mse = head, real_score[0]
            audit["selected_alpha"] = alpha
    return best, audit
