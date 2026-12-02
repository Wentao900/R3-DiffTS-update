"""Compare text conditions on identical held-out Time-MMD forecast windows."""

import numpy as np
import torch
from torch.utils.data import default_collate


def _predict(model, item, n_samples, guide_weight, seed, *, pattern_trace=None):
    batch = default_collate([item])
    target_index = int(item["target_feature_index"])
    history_length = model.lookback_len
    target = batch["observed_data"][0, history_length:, target_index].double().clone()
    score_mask = batch["observed_mask"][0, history_length:, target_index].bool()
    # The sampler receives timestamps and the forecast mask, but no future values.
    batch["observed_data"][:, history_length:, :] = 0
    device = torch.device(model.device)
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        extra = {"pattern_trace": pattern_trace} if pattern_trace is not None else {}
        samples, _, returned_mask, *_ = model.evaluate(batch, n_samples, guide_weight, **extra)
    if not torch.equal(returned_mask[0, target_index, history_length:].cpu().bool(), score_mask):
        raise ValueError("Model target mask differs from the dataset replay mask")
    return samples[0, :, target_index, history_length:].cpu().double(), target, score_mask


def forecast_errors(samples, target, estimator):
    """Return per-position squared error, absolute error and empirical CRPS."""
    point = samples.median(dim=0).values if estimator == "median" else samples.mean(dim=0)
    absolute = (point - target).abs()
    sorted_samples = samples.sort(dim=0).values
    n = samples.shape[0]
    ranks = torch.arange(1, n + 1, dtype=samples.dtype, device=samples.device)
    spread = ((2 * ranks - n - 1)[:, None] * sorted_samples).sum(dim=0) / n**2
    crps = (samples - target).abs().mean(dim=0) - spread
    return torch.stack((absolute.square(), absolute, crps))


def _native_scale(dataset):
    if dataset.scaler is None:
        return 0.0, 1.0
    reference = np.zeros((2, dataset.feature_dim))
    reference[1, dataset.target_index] = 1.0
    zero, one = dataset.scaler.inverse_transform(reference)[:, dataset.target_index]
    return float(zero), float(one - zero)


def _turn_group(item, history_length, score_mask):
    index = int(item["target_feature_index"])
    series = item["observed_data"][:, index]
    history = series[:history_length][item["gt_mask"][:history_length, index] > 0]
    future = series[history_length:][score_mask.numpy()]
    if len(history) < 2 or not len(future):
        return "insufficient"
    half = min(3, len(history) // 2)
    before = history[-half:].mean() - history[-2 * half:-half].mean()
    after = future.mean() - history[-half:].mean()
    if before == 0 or after == 0:
        return "flat"
    return "reversal" if before * after < 0 else "continuation"


def _metrics(total, count, target_scale):
    """Match the main evaluator's point-error scale and retain native-unit errors."""
    mse, mae, crps = (total / count).tolist()
    return {
        "MSE": mse,
        "MAE": mae,
        "MSE_original": mse * target_scale**2,
        "MAE_original": mae * target_scale,
        "CRPS": crps * target_scale,
    }


def _gain_features(item, base_samples, text_samples):
    # Every column is observable at the forecast origin or computed by the frozen model.
    delta = text_samples.mean(0) - base_samples.mean(0)
    evidence = torch.as_tensor(item["text_evidence_vec"], dtype=torch.double)
    trend = torch.as_tensor(item["trend_prior_text"], dtype=torch.double)
    common = torch.cat((torch.ones(1, dtype=torch.double), evidence, trend))
    return torch.cat((common.expand(len(delta), -1), delta[:, None], delta.abs()[:, None]), dim=1)


def fit_horizon_text_gain(model, dataset, *, n_samples, guide_weight, seed, max_windows):
    """Fit horizon-specific signed squared-error gains on the reserved training tail."""
    if dataset.set_type != 3:
        raise ValueError("Horizon gain must be fitted on the reserved training tail")
    eligible = []
    for index in range(len(dataset)):
        sets = dataset.replay_report_sets(index)
        if not sets["original"].empty and len(sets["stale"]) == len(sets["original"]):
            eligible.append(index)
    indices = np.asarray(eligible)[np.linspace(
        0, len(eligible) - 1, num=min(max_windows, len(eligible)), dtype=int
    )] if eligible else []
    if len(indices) < 3:
        raise ValueError("At least three paired training-tail windows are needed for the horizon fit")
    design, gains, masks, dates = [], [], [], []
    old_mode, old_text = model.guide_mode, model.text_conditioning_enabled
    model.eval()
    model.guide_mode = "manual"
    try:
        for index in indices:
            reports = dataset.replay_report_sets(index)
            window_seed = seed + int(index)
            model.text_conditioning_enabled = False
            base, target, mask = _predict(model, dataset.replay_window(index, reports["no_text"]),
                                          n_samples, guide_weight, window_seed)
            model.text_conditioning_enabled = True
            for condition in ("original", "stale"):
                item = dataset.replay_window(index, reports[condition])
                text, other_target, other_mask = _predict(model, item, n_samples, guide_weight, window_seed)
                if not (torch.equal(target, other_target) and torch.equal(mask, other_mask)):
                    raise ValueError(f"Misaligned training-tail target at window {index}")
                design.append(_gain_features(item, base, text))
                gains.append((base.mean(0) - target).square() - (text.mean(0) - target).square())
                masks.append(mask)
            dates.append({
                "target_start": dataset.num_dates.start_date.iloc[index + dataset.seq_len].isoformat(),
                "target_end": dataset.num_dates.end_date.iloc[index + dataset.seq_len + dataset.pred_len - 1].isoformat(),
            })
    finally:
        model.guide_mode, model.text_conditioning_enabled = old_mode, old_text
    design, gains, masks = map(torch.stack, (design, gains, masks))
    coefficients = []
    ridge = 1.0
    penalty = torch.eye(design.shape[-1], dtype=torch.double) * ridge
    penalty[0, 0] = 0.0
    for horizon in range(dataset.pred_len):
        present = masks[:, horizon]
        x, y = design[present, horizon], gains[present, horizon]
        if len(y) < 3:
            raise ValueError(f"Insufficient training targets at horizon {horizon + 1}")
        coefficients.append(torch.linalg.solve(x.T @ x + penalty, x.T @ y))
    return {
        "coefficients": torch.stack(coefficients).tolist(),
        "ridge": ridge,
        "window_indices": [int(index) for index in indices],
        "target_windows": dates,
        "scored_points_by_horizon": masks.sum(dim=0).tolist(),
        "seed": seed,
        "signed_gain": "squared error(no text) minus squared error(fixed text), in normalized units",
    }


def _horizon_correct(item, base, text, coefficients):
    estimated_gain = (_gain_features(item, base, text) * coefficients).sum(dim=1)
    shift_squared = (text.mean(0) - base.mean(0)).square()
    # Expected gain at blend weight w = w * (gain + d²) - w² * d².
    # Use a blend only if the fitted gain supports using the text forecast.
    weight = ((estimated_gain + shift_squared) / (2 * shift_squared.clamp_min(1e-12))).clamp(0, 1)
    weight = torch.where((estimated_gain > 0) & (shift_squared > 1e-12), weight, 0.0)
    return base + weight * (text - base), weight


def run_paired_replay(model, dataset, *, n_samples, guide_weight, seed, estimator,
                      start_index=0, max_windows=None, horizon_gain=None):
    if not model.with_texts:
        raise ValueError("Paired replay needs a checkpoint with text support")
    if n_samples < 1 or start_index < 0 or (max_windows is not None and max_windows < 1):
        raise ValueError("Invalid replay draw count or window limits")
    if estimator not in {"mean", "median"}:
        raise ValueError("Paired replay requires a fixed mean or median estimator")
    conditions = ("original", "stale", "no_text")
    coefficients = None
    if horizon_gain is not None:
        if estimator != "mean":
            raise ValueError("Horizon gain requires the sample mean estimator")
        coefficients = torch.tensor(horizon_gain["coefficients"], dtype=torch.double)
        conditions += ("original_auto", "stale_auto", "original_horizon", "stale_horizon")
    totals = {condition: torch.zeros(3, dtype=torch.double) for condition in conditions}
    router = getattr(model, "segment_pattern_router", None)
    segment_ends = router.horizons if router is not None else ()
    segment_slices = [slice(start, end) for start, end in zip((0, *segment_ends), segment_ends)]
    segment_totals = {condition: torch.zeros((len(segment_slices), 5), dtype=torch.double) for condition in conditions}
    segment_counts = [0] * len(segment_slices)
    groups = {}
    windows = []
    skipped = {"no_original": 0, "insufficient_stale": 0}
    scored_points = 0
    dataset_offset, dataset_scale = _native_scale(dataset)
    model.eval()
    previous_text_mode = model.text_conditioning_enabled
    previous_guide_mode = model.guide_mode
    if horizon_gain is not None:
        model.guide_mode = "manual"
    dates = dataset.num_dates
    try:
        for index in range(start_index, len(dataset)):
            report_sets = dataset.replay_report_sets(index)
            if report_sets["original"].empty:
                skipped["no_original"] += 1
                continue
            if len(report_sets["stale"]) < len(report_sets["original"]):
                skipped["insufficient_stale"] += 1
                continue
            first_target = index + dataset.seq_len
            last_target = first_target + dataset.pred_len - 1
            window_seed = seed + index
            row = {
                "index": index,
                "seed": window_seed,
                "history_start": dates.start_date.iloc[index].isoformat(),
                "history_end": dates.end_date.iloc[first_target - 1].isoformat(),
                "text_window_start": dates.start_date.iloc[max(first_target - dataset.text_len, 0)].isoformat(),
                "target_start": dates.start_date.iloc[first_target].isoformat(),
                "target_end": dates.end_date.iloc[last_target].isoformat(),
                "conditions": {},
            }
            reference = None
            predictions = {}
            for condition in conditions:
                base_condition = condition.split("_", 1)[0] if condition != "no_text" else condition
                reports = report_sets[base_condition]
                item = dataset.replay_window(index, reports)
                weight = None
                trace = {} if router is not None else None
                if condition.endswith("_horizon"):
                    samples, weight = _horizon_correct(
                        item, predictions["no_text"], predictions[base_condition], coefficients
                    )
                    target, mask = reference
                else:
                    model.text_conditioning_enabled = condition != "no_text"
                    if horizon_gain is not None:
                        model.guide_mode = "auto" if condition.endswith("_auto") else "manual"
                    samples, target, mask = _predict(
                        model, item, n_samples, guide_weight, window_seed, pattern_trace=trace,
                    )
                    if condition in report_sets:
                        predictions[condition] = samples
                if reference is None:
                    reference = (target, mask)
                    count = int(mask.sum())
                    if count == 0:
                        raise ValueError(f"No scorable target positions for window {index}")
                    group = _turn_group(item, dataset.seq_len, mask)
                    row.update(target_count=count, group=group)
                    group_total = groups.setdefault(group, {
                        "windows": 0, "count": 0, "sum": {key: torch.zeros_like(totals[key]) for key in conditions}
                    })
                    group_total["windows"] += 1
                    group_total["count"] += count
                    for segment_idx, section in enumerate(segment_slices):
                        segment_counts[segment_idx] += int(mask[section].sum())
                elif not (torch.equal(target, reference[0]) and torch.equal(mask, reference[1])):
                    raise ValueError(f"Paired targets changed for window {index}")
                errors = forecast_errors(samples[:, mask], target[mask], estimator).sum(dim=1)
                if not torch.isfinite(errors).all():
                    raise ValueError(f"Non-finite scores for {condition} in window {index}")
                totals[condition] += errors
                group_total["sum"][condition] += errors
                row["conditions"][condition] = {
                    "reports": [
                        {"csv_row": int(key), "start": report.start_date.isoformat(), "end": report.end_date.isoformat()}
                        for key, report in reports.iterrows()
                    ],
                    **_metrics(errors, count, dataset_scale),
                }
                if weight is not None:
                    row["conditions"][condition]["weight_by_horizon"] = weight.tolist()
                if trace:
                    baseline = trace.pop("baseline")[0, int(item["target_feature_index"])].double()
                    absolute = (baseline - target).abs()
                    segment_info = []
                    for segment_idx, section in enumerate(segment_slices):
                        active = mask[section]
                        n_points = int(active.sum())
                        if n_points == 0:
                            segment_info.append(None)
                            continue
                        forecast = forecast_errors(samples[:, section][:, active], target[section][active], estimator).sum(dim=1)
                        base_absolute = absolute[section][active]
                        base_errors = torch.stack((base_absolute.square().sum(), base_absolute.sum()))
                        segment_totals[condition][segment_idx] += torch.cat((forecast, base_errors))
                        segment_info.append({
                            **_metrics(forecast, n_points, dataset_scale),
                            "baseline_MSE": float(base_errors[0] / n_points),
                            "baseline_MAE": float(base_errors[1] / n_points),
                        })
                    row["conditions"][condition]["segment_router"] = {
                        **{key: value[0].tolist() for key, value in trace.items()},
                        "baseline": baseline.tolist(),
                        "metrics_by_segment": segment_info,
                    }
            scored_points += count
            windows.append(row)
            if len(windows) == max_windows:
                break
    finally:
        model.text_conditioning_enabled = previous_text_mode
        model.guide_mode = previous_guide_mode
    if not windows:
        raise ValueError(f"No eligible paired windows at or after index {start_index}: {skipped}")
    report = {
        "dataset": {"root_path": dataset.root_path, "data_path": dataset.data_path, "target": dataset.target},
        "dataset_split_rows": len(dates),
        "dataset_split_start": dates.start_date.iloc[0].isoformat(),
        "dataset_split_end": dates.end_date.iloc[-1].isoformat(),
        "dataset_windows": len(dataset),
        "start_index": start_index,
        "max_windows": max_windows,
        "window_count": len(windows),
        "scored_points": scored_points,
        "skipped_windows": skipped,
        "lookback": dataset.seq_len,
        "horizon": dataset.pred_len,
        "text_lookback": dataset.text_len,
        "window_range": {"history_start": windows[0]["history_start"], "target_end": windows[-1]["target_end"]},
        "sampling": {"seed": seed, "seed_rule": "seed + split window index", "draws": n_samples,
                     "steps": model.sample_steps, "method": model.sample_method, "ddim": model.ddim},
        "point_estimator": estimator,
        "guide_mode": "manual plus automatic and horizon comparisons" if horizon_gain is not None else model.guide_mode,
        "guide_weight": guide_weight,
        "rag": False,
        "calibration": False,
        "target_scale": {"units": "original", "offset": dataset_offset, "multiplier": dataset_scale},
        "metric_units": {
            "MSE": "model target units squared", "MAE": "model target units",
            "MSE_original": "original target units squared", "MAE_original": "original target units",
            "CRPS": "original target units",
        },
        "crps": "empirical ensemble CRPS in target units",
        "report_availability": "report period end <= history period end and < first forecast period start",
        "stale_selection": "latest reports ending before text window start, excluding original facts, matched report count",
        "turn_group_rule": "compare the direction of two trailing history means (up to three observations each) with displacement from the latter mean to the forecast target mean",
        "metrics": {key: _metrics(value, scored_points, dataset_scale) for key, value in totals.items()},
        "horizon_gain": horizon_gain,
        "groups": {
            group: {"windows": values["windows"], "scored_points": values["count"],
                    "metrics": {key: _metrics(total, values["count"], dataset_scale) for key, total in values["sum"].items()}}
            for group, values in groups.items()
        },
        "windows": windows,
    }
    if router is not None:
        report["segment_router"] = {
            "segment_ends": list(segment_ends),
            "experts": ["trend", "seasonal", "persistence", "mean_reversion", "event"],
            "calibrated_text_share": router.text_share.tolist(),
            "scored_points": segment_counts,
            "metrics": {
                key: [
                    {
                        **_metrics(total[:3], count, dataset_scale),
                        "baseline_MSE": float(total[3] / count),
                        "baseline_MAE": float(total[4] / count),
                    } if count else None
                    for total, count in zip(values, segment_counts)
                ]
                for key, values in segment_totals.items()
            },
        }
    return report
