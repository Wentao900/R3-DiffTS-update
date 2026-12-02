"""Shared numerical preparation for diffusion and direct text-head experiments."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from data_provider.data_loader import is_missing_report_fact
from utils.univariate_anchor import DOMAIN_FREQ, UnivariateResidualAnchor, fit_rolling_anchor

DOMAIN_HISTORY = {"Economy": 36, "Agriculture": 36, "Energy": 96, "Climate": 96,
                  "SocialGood": 36, "Traffic": 36, "Health_US": 96}

def read_timemmd_numeric(numeric_path: Path) -> pd.DataFrame:
    return (
        pd.read_csv(numeric_path, parse_dates=["date", "start_date", "end_date"])
        .dropna(subset=["OT"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def prepare_upgraded_data(domain: str, root: Path, pred_len: int, *, rolling: bool = False):
    numeric_path = root / "numerical" / domain / f"{domain}.csv"
    text_path = root / "textual" / domain / f"{domain}_report.csv"
    n = read_timemmd_numeric(numeric_path)
    reports = (
        pd.read_csv(text_path, parse_dates=["start_date", "end_date"])
        .dropna(subset=["fact"])
        .sort_values("end_date", kind="stable")
        .reset_index(drop=True)
    )
    reports = reports.loc[
        reports.start_date.le(reports.end_date) & ~reports.fact.map(is_missing_report_fact)
    ].reset_index(drop=True)
    history = DOMAIN_HISTORY[domain]
    freq = DOMAIN_FREQ[domain]

    values = n.OT.to_numpy(dtype=np.float64)
    train_end = int(0.7 * len(n))
    test_start = len(n) - int(0.2 * len(n))
    mean, sd = float(values[:train_end].mean()), float(values[:train_end].std(ddof=0))
    if not np.isfinite(values).all() or sd <= 0:
        raise ValueError(f"{domain}: OT must be finite with a positive training standard deviation")
    z = (values - mean) / sd

    train_origins = np.arange(history, train_end - pred_len + 1)
    val_origins = np.arange(train_end, test_start - pred_len + 1)
    test_origins = np.arange(test_start, len(n) - pred_len + 1)
    if min(len(train_origins), len(val_origins), len(test_origins)) < 2:
        raise ValueError(f"{domain}: insufficient windows for H={pred_len}")
    anchor_kwargs = dict(history=history, freq=freq, pred_len=pred_len)
    anchor = UnivariateResidualAnchor.fit_and_select(
        z, n.date, train_origins, val_origins, test_origins, **anchor_kwargs,
    )
    if rolling:
        anchor = fit_rolling_anchor(
            z, n.date, train_end, val_origins, test_origins, incumbent=anchor, **anchor_kwargs,
        )
    return dict(
        numeric=n, reports=reports, z=z, history=history, pred_len=pred_len,
        train_origins=train_origins, val_origins=val_origins, test_origins=test_origins,
        val_actual=z[val_origins[:, None] + np.arange(pred_len)],
        test_actual=z[test_origins[:, None] + np.arange(pred_len)],
        train_cutoff=n.start_date.iloc[train_end], anchor=anchor, mean=mean, sd=sd,
        train_end=train_end,
        numeric_sha256=hashlib.sha256(numeric_path.read_bytes()).hexdigest(),
        reports_sha256=hashlib.sha256(text_path.read_bytes()).hexdigest(),
    )


