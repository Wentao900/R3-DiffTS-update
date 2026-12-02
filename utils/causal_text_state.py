"""Aggregate report probes at multiple time scales and combine them with observed history."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping

import numpy as np
import pandas as pd

from utils.qwen_primitive_extractor import DOMAIN_SPECS, _sha_key, summarize_numeric_history
from utils.vulnerability_gate import compute_numeric_vulnerability

CAUSAL_STATE_DIM = 7

# Universal domain-agnostic patterns capturing numeric change/deviation magnitudes (%, $, cents, inches, etc.)
# without any domain-specific vocabulary or polarity hardcoding.
_CHANGE_NUM_BEFORE = re.compile(
    r"\b(?:up|down|increased|decreased|rose|fell|declined|grew|widened|narrowed|changed|change of|by)\s+"
    r"(?:by\s+)?[+-]?\$?(?P<val>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|percent|billion|million|cents?|inch(?:es)?|points?)?",
    re.I,
)
_CHANGE_NUM_AFTER = re.compile(
    r"[+-]?\$?(?P<val>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|percent|billion|million|cents?|per\s+\w+|inch(?:es)?|points?)\s+"
    r"(?:more|less|above|below|higher|lower|under|over)\b",
    re.I,
)
_SIGNED_DELTA = re.compile(r"(?<!\d)[+-]\$?(?P<val>\d+(?:\.\d+)?)\s*(?:%|billion|million|cents?|inch(?:es)?)", re.I)


def extract_generic_change_magnitude(text: str) -> float:
    """Extract the largest quantitative change/deviation magnitude in a report (domain-agnostic raw float)."""
    s = str(text)
    vals: list[float] = []
    for pat in (_CHANGE_NUM_BEFORE, _CHANGE_NUM_AFTER, _SIGNED_DELTA):
        for m in pat.finditer(s):
            raw = m.group("val").replace(",", "")
            try:
                v = abs(float(raw))
                if math.isfinite(v) and v > 0.0:
                    vals.append(v)
            except ValueError:
                continue
    return float(max(vals)) if vals else 0.0


@dataclass(frozen=True)
class CausalTextState:
    """Seven signed report-control features and uncertainty at the forecast origin."""
    f_short: float     # Immediate near-horizon text pressure (1x cadence, magnitude-modulated)
    f_mid: float       # Forward/far-horizon LLM outlook (2x cadence, decoupled from near pressure)
    f_long: float      # V3 long-minus-short pressure, or legacy accumulated pressure
    delta_f: float     # Delta-Text innovation (newest report minus immediately preceding report)
    mom_sl: float      # V3 shift-weighted latest pressure, or legacy short-minus-long pressure
    ctx_surp: float    # V3 weighted report impulse, or legacy history-conditioned surprise
    ct_vuln: float     # Counter-trend vulnerability interaction (signed by text, gated by numeric regime)
    uncertainty: float # Universal risk/shock uncertainty cue in [0, 1]
    has_text: bool

    def control_vector(self) -> np.ndarray:
        """Return the signed control vector, or zeros when no report is available."""
        if not self.has_text:
            return np.zeros(CAUSAL_STATE_DIM, dtype=np.float32)
        return np.array(
            [self.f_short, self.f_mid, self.f_long, self.delta_f, self.mom_sl, self.ctx_surp, self.ct_vuln],
            dtype=np.float32,
        )


def infer_report_cadence_days(reports: pd.DataFrame) -> float:
    """Infer natural reporting cadence (days) strictly from report dates (no domain hardcoding)."""
    uniq_dates = pd.Series(reports["end_date"].dropna().unique()).sort_values()
    if len(uniq_dates) < 3:
        return 30.0
    diffs = uniq_dates.diff().dt.days.dropna()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 30.0
    return float(np.clip(np.median(diffs), 7.0, 45.0))


def fit_magnitude_scale(reports: pd.DataFrame, cutoff_date: pd.Timestamp) -> float:
    """Fit corpus median numeric change magnitude strictly on pre-cutoff training reports (zero leakage)."""
    train_rep = reports.loc[reports["end_date"] < cutoff_date]
    mags = [extract_generic_change_magnitude(f) for f in train_rep["fact"]]
    pos = [m for m in mags if m > 0.0]
    if len(pos) < 3:
        return 1.0
    return float(max(np.median(pos), 1e-4))


def _select_nonoverlap_donor_window(
    scored_df: pd.DataFrame,
    real_cutoff: pd.Timestamp,
    span: pd.Timedelta,
    fallback_ids: list[int],
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Select a strictly non-overlapping stale donor window ending BEFORE `real_cutoff - span`.

    Prefers same-season 1-year-stale reports (`real_cutoff - 365d`, strictly earlier than `real_cutoff - span`
    for all monthly/weekly cadences) so the counterfactual test is BOTH 0%-overlap AND season-matched!
    """
    hard_upper = real_cutoff - span - pd.Timedelta(days=1)
    same_season_anchor = real_cutoff - pd.Timedelta(days=365)
    # 1) Try same-season 1-year-stale window (strictly before real_cutoff - span).
    if same_season_anchor <= hard_upper:
        cand = scored_df.loc[
            (scored_df.end_date <= same_season_anchor)
            & (scored_df.end_date >= same_season_anchor - span)
        ].drop_duplicates("fact", keep="last")
        if not cand.empty:
            return cand, same_season_anchor
    # 2) Otherwise use the latest report strictly before `real_cutoff - span` (exact 0% overlap).
    earlier = scored_df.loc[scored_df.end_date <= hard_upper]
    if not earlier.empty:
        anchor_end = earlier["end_date"].iloc[-1]
        cand = earlier.loc[earlier.end_date >= anchor_end - span].drop_duplicates("fact", keep="last")
        if not cand.empty:
            return cand, anchor_end
    # 3) Edge fallback only for very earliest origins with <1 span of prior archive history.
    if fallback_ids:
        d_recent = scored_df.loc[fallback_ids].sort_values("end_date", kind="stable")
        anchor_end = d_recent["end_date"].iloc[-1]
        cand = scored_df.loc[
            (scored_df.end_date <= anchor_end)
            & (scored_df.end_date >= anchor_end - span)
        ].drop_duplicates("fact", keep="last")
        return (cand if not cand.empty else d_recent), anchor_end
    return scored_df.iloc[0:0], real_cutoff


def build_causal_text_states(
    domain: str,
    numeric: pd.DataFrame,
    reports: pd.DataFrame,
    z: np.ndarray,
    origins: np.ndarray,
    history: int,
    report_cache: Mapping[str, Mapping],
    window_cache: Mapping[tuple[str, str], Mapping],
    *,
    magnitude_scale: float = 1.0,
    donor_nonoverlap: bool = False,
    train_cadence: float | None = None,
) -> list[CausalTextState]:
    """Build report controls from the available archive and observed numerical history.

    With a training cadence, use report-level probes for both real and matched
    donor reports. Legacy controls also use a history-conditioned window probe.
    """
    tdef = DOMAIN_SPECS.get(domain, {"target_def": f"Target series for {domain}."})["target_def"]
    cadence = infer_report_cadence_days(reports) if train_cadence is None else train_cadence
    tau_short = max(1.0 * cadence, 7.0)
    tau_mid = max(2.0 * cadence, 14.0)
    tau_long = max(6.0 * cadence, 42.0)
    span_days = int(round(6.5 * cadence))
    span = pd.Timedelta(days=span_days)
    mag_denom = max(2.0 * float(magnitude_scale), 1e-4)

    scored_rows = []
    for orig_idx, row in reports.iterrows():
        fact = str(row["fact"]).strip()
        k = _sha_key("report_v1", domain, tdef, fact)
        rec = report_cache.get(k)
        if rec is None:
            continue
        raw_mag = extract_generic_change_magnitude(fact)
        norm_mag = float(math.tanh(raw_mag / mag_denom)) if raw_mag > 0.0 else 0.0
        mag_mod = 0.65 + 0.35 * norm_mag if raw_mag > 0.0 else 0.80
        l_near = float(rec["near_dir"]) * (0.4 + 0.6 * float(rec["near_conf"])) * mag_mod
        l_far = float(rec["far_dir"]) * (0.4 + 0.6 * float(rec["far_conf"]))
        comb_unc = 0.55 * float(rec["llm_unc"]) + 0.45 * norm_mag if raw_mag > 0.0 else float(rec["llm_unc"])
        scored_rows.append((
            orig_idx, row["end_date"], fact, l_near, l_far,
            float(rec["near_dir"]), float(rec["shift_prob"]), comb_unc,
            l_near * float(rec["shape_probs"][2]),
        ))
    scored_df = pd.DataFrame(
        scored_rows,
        columns=["orig_idx", "end_date", "fact", "l_near", "l_far", "raw_near", "shift_prob", "comb_unc", "impulse"],
    ).set_index("orig_idx").sort_values("end_date", kind="stable")

    rep_with_words = reports.copy()
    if "words" not in rep_with_words.columns:
        rep_with_words["words"] = rep_with_words["fact"].astype(str).str.split().str.len()
    real_keys = []
    for orig in origins:
        i = int(orig)
        cut = numeric.start_date.iloc[i]
        el = rep_with_words.loc[
            (rep_with_words.end_date < cut)
            & (rep_with_words.end_date <= numeric.end_date.iloc[i - 1])
            & (rep_with_words.end_date >= numeric.start_date.iloc[max(i - 6, 0)])
        ].drop_duplicates("fact", keep="last").tail(3)
        real_keys.append(",".join(map(str, el.index)))
    donor_keys = None
    if donor_nonoverlap and train_cadence is None:
        from utils.report_donors import donor_docs
        donor_keys = donor_docs(rep_with_words, numeric, origins, real_keys)[1]

    states: list[CausalTextState] = []
    for pos, orig in enumerate(origins):
        i = int(orig)
        real_cutoff = numeric.start_date.iloc[i]
        real_hist_end = numeric.end_date.iloc[i - 1]
        z_hist = z[i - history : i]
        vuln = compute_numeric_vulnerability(z_hist)

        r_ids = [int(x) for x in real_keys[pos].split(",") if x and int(x) in scored_df.index]
        if not r_ids:
            states.append(CausalTextState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False))
            continue

        real = scored_df.loc[
            (scored_df.end_date < real_cutoff)
            & (scored_df.end_date <= real_hist_end)
            & (scored_df.end_date >= real_cutoff - span)
        ].drop_duplicates("fact", keep="last")
        if train_cadence is not None and donor_nonoverlap:
            elig, anchor_end = _matched_donor(scored_df, real, real_cutoff, span)
        elif donor_nonoverlap:
            fb_ids = [int(x) for x in donor_keys[pos].split(",") if x and int(x) in scored_df.index]
            elig, anchor_end = _select_nonoverlap_donor_window(scored_df, real_cutoff, span, fb_ids)
        else:
            elig, anchor_end = real, real_cutoff
        if elig.empty:
            states.append(CausalTextState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False))
            continue
        ages = np.maximum((anchor_end - elig.end_date).dt.days.to_numpy(dtype=np.float64), 0.0)

        near_arr = elig["l_near"].to_numpy()
        far_arr = elig["l_far"].to_numpy()
        raw_near = elig["raw_near"].to_numpy()
        shift_p = elig["shift_prob"].to_numpy()
        unc_arr = elig["comb_unc"].to_numpy()

        ws = np.exp(-ages / tau_short); ws /= ws.sum()
        wm = np.exp(-ages / tau_mid); wm /= wm.sum()
        wl = np.exp(-ages / tau_long); wl /= wl.sum()

        # Short-term pressure, far outlook, and accumulated pressure.
        # 1) f_short: immediate near-horizon pressure
        f_short = float(np.clip(ws @ near_arr, -1.0, 1.0))
        # 2) f_mid: distinct far-horizon LLM outlook (decoupled from near pressure)
        f_mid = float(np.clip(wm @ far_arr, -1.0, 1.0))
        buildup = float(1.0 - math.exp(-len(elig) / 3.0))

        # 4) Delta-Text innovation: newest report minus immediately preceding report.
        if len(elig) >= 2:
            delta_f = float(np.clip((raw_near[-1] - raw_near[-2]) * shift_p[-1], -1.0, 1.0))
        elif train_cadence is None:
            earlier = scored_df.loc[scored_df.end_date < elig.end_date.iloc[0]].drop_duplicates("fact", keep="last").tail(1)
            if not earlier.empty:
                delta_f = float(np.clip((raw_near[-1] - float(earlier["raw_near"].iloc[0])) * shift_p[-1], -1.0, 1.0))
            else:
                delta_f = float(np.clip(raw_near[-1] * shift_p[-1], -1.0, 1.0))
        else:
            delta_f = 0.0

        if train_cadence is not None:
            ctx_surp = float(ws @ elig["impulse"].to_numpy())
            f_long = float(buildup * ((wl - ws) @ near_arr))
            mom_sl = float(shift_p[-1] * near_arr[-1])
        else:
            f_long = float(np.clip(buildup * (0.70 * (wl @ near_arr) + 0.30 * (wl @ far_arr)), -1.0, 1.0))
            mom_sl = float(np.clip(f_short - f_long, -1.0, 1.0))
            h_sum = summarize_numeric_history(z_hist).strip()
            latest_fact = str(elig["fact"].iloc[-1]).strip()
            ctx_rec = window_cache.get((h_sum, latest_fact))
            if ctx_rec is not None:
                ctx_surp = float(np.clip(ctx_rec["ctx_surprise_dir"] * (0.4 + 0.6 * ctx_rec["ctx_surprise_conf"]), -1.0, 1.0))
            else:
                ctx_surp = 0.0

        recent_slope = float(vuln[3])
        vuln_idx = float(vuln[4])
        ct_vuln = float(vuln_idx * f_short) if (f_short * recent_slope < -1e-4) else 0.0

        u_val = float(np.clip(0.65 * float(ws @ unc_arr) + 0.35 * abs(delta_f), 0.0, 1.0))
        states.append(CausalTextState(
            f_short=f_short, f_mid=f_mid, f_long=f_long, delta_f=delta_f,
            mom_sl=mom_sl, ctx_surp=ctx_surp, ct_vuln=ct_vuln,
            uncertainty=u_val, has_text=True,
        ))
    return states


def _matched_donor(scored, real, cutoff, span):
    """Find an equal-count, same-season donor using report dates and body lengths."""
    if real.empty:
        return real, cutoff
    pool = scored.loc[(scored.end_date < cutoff - span) & ~scored.fact.isin(real.fact)]
    if len(pool) < len(real):
        return pool.iloc[:0], cutoff
    from scipy.optimize import linear_sum_assignment

    real_ages = (cutoff - real.end_date).dt.days.to_numpy()
    real_words = np.log1p(real.fact.str.split().str.len().to_numpy())
    for year in range(1, cutoff.year - pool.end_date.iloc[0].year + 2):
        anchor = cutoff - pd.DateOffset(years=year)
        candidates = pool.loc[
            (pool.end_date >= anchor - span) & (pool.end_date < anchor)
        ].drop_duplicates("fact", keep="last")
        if len(candidates) >= len(real):
            ages = (anchor - candidates.end_date).dt.days.to_numpy()
            words = np.log1p(candidates.fact.str.split().str.len().to_numpy())
            cost = np.abs(real_ages[:, None] - ages) / span.days + np.abs(real_words[:, None] - words)
            _, positions = linear_sum_assignment(cost)
            return candidates.iloc[positions].sort_values("end_date", kind="stable"), anchor
    return pool.iloc[:0], cutoff
