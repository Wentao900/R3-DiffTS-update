"""Fit the two baseline routers and calibrate their mixture on held-out origins."""

import torch

from utils.segment_text_control import directions, segment_ranges
from utils.text_control_primitives import parse_control_primitives
from torch.optim import Adam


def _fit_head(model, loader, config, epochs, *, use_text):
    router = model.segment_pattern_router
    head = router.text if use_text else router.numeric
    optimizer = Adam(head.parameters(), lr=float(config.get("segment_router_lr", config["lr"])), weight_decay=1e-6)
    history = []
    for _ in range(epochs):
        loss_sum = point_count = 0.0
        for index, batch in enumerate(loader, start=1):
            pattern, target, mask, means, stdev = model.segment_pattern_batch(batch, use_text=use_text)
            if use_text:
                mask = mask * pattern["text_available"][:, None, None]
            points = mask.sum().item()
            if points:
                predicted = pattern["baseline"][:, :, model.lookback_len:] * stdev + means
                squared_error = torch.where(mask > 0, (predicted - target).square() * mask, 0.0).sum()
                optimizer.zero_grad()
                (squared_error / points).backward()
                optimizer.step()
                loss_sum += squared_error.detach().item()
                point_count += points
            if index >= config["itr_per_epoch"]:
                break
        history.append({"scored_points": int(point_count), "mse": loss_sum / point_count if point_count else None})
    return history


@torch.no_grad()
def _calibrate_shares(model, loader):
    router = model.segment_pattern_router
    segments = len(router.horizons)
    # For the quadratic loss in alpha, retain sum(e^2), sum(e*d) and sum(d^2).
    sums = torch.zeros((4, segments), device=router.text_share.device, dtype=torch.double)
    windows = 0
    for batch in loader:
        pattern, target, mask, means, stdev = model.segment_pattern_batch(batch, use_text=True)
        experts = pattern["expert_futures"]
        numeric = (router.mix(pattern["pi_numeric"], experts) * stdev + means).double()
        textual = (router.mix(pattern["pi_text"], experts) * stdev + means).double()
        eligible = (mask > 0) & pattern["text_available"][:, None, None]
        delta = torch.where(eligible, textual - numeric, 0.0)
        error = torch.where(eligible, target.double() - numeric, 0.0)
        values = torch.stack((error.square(), error * delta, delta.square(), eligible.double()))
        sums.index_add_(1, router.segment_index, values.sum(dim=(1, 2)))
        windows += target.shape[0]
    base, gain, energy, count = sums
    share = torch.where(energy > 0, gain / energy.clamp_min(torch.finfo(energy.dtype).tiny), 0.0).clamp(0, 1)
    router.text_share.copy_(share)
    fitted = base - 2 * share * gain + share.square() * energy
    return {
        "windows": windows,
        "text_share": router.text_share.tolist(),
        "segments": [
            {
                "horizon_end": end,
                "scored_points": int(n),
                "numeric_mse": old / n if n else None,
                "fitted_mse": new / n if n else None,
            }
            for end, n, old, new in zip(router.horizons, count.tolist(), base.tolist(), fitted.tolist())
        ],
    }


@torch.no_grad()
def _fit_control(model, loader, config):
    """Estimate the residual signed endpoint change attributable to a training command."""
    router = model.segment_pattern_router
    numer = torch.zeros_like(router.control_gain, dtype=torch.double)
    denom = torch.zeros_like(numer)
    counts = torch.zeros((len(router.horizons), 2), device=numer.device, dtype=torch.long)
    router.control_gain.zero_()
    for batch_no, batch in enumerate(loader, start=1):
        pattern, target, valid, means, stdev = model.segment_pattern_batch(batch, use_text=False)
        baseline = pattern["baseline"][:, :, model.lookback_len:] * stdev + means
        parsed = [parse_control_primitives(text, model.segment_control_target, router.horizons)
                  for text in batch["texts"]]
        codes = torch.tensor([row["directions"].tolist() for row in parsed], device=numer.device)
        intens = torch.tensor([row["intensities"].tolist() for row in parsed], device=numer.device)
        active_text = batch["text_mark"].to(numer.device).reshape(-1, 1).gt(0)
        codes = codes * active_text
        intens = intens * active_text
        for segment, (start, end) in enumerate(segment_ranges(router.horizons)):
            a, b = start - 1, end - 1
            eligible = valid[:, 0, a].bool() & valid[:, 0, b].bool()
            sign = codes[:, segment] * eligible
            observed_change = target[:, 0, b] - target[:, 0, a]
            if ((sign != 0) & (sign != torch.sign(observed_change))).any():
                raise ValueError("Training command does not match its observed endpoint direction")
            residual = observed_change - (baseline[:, 0, b] - baseline[:, 0, a])
            predictor = (sign * intens[:, segment]).double() * stdev[:, 0, 0].double()
            numer[segment] += (predictor * residual.double()).sum()
            denom[segment] += predictor.square().sum()
            counts[segment, 0] += sign.gt(0).sum()
            counts[segment, 1] += sign.lt(0).sum()
        if batch_no >= config["itr_per_epoch"]:
            break
    if (counts == 0).any():
        raise ValueError("Each control segment needs training windows for both directions")
    fitted = (numer / denom.clamp_min(1e-12)).clamp(0, 2)
    router.control_gain.copy_(fitted)
    return {"gain": fitted.tolist(), "positive_negative_counts": counts.tolist()}


def fit_segment_pattern_router(model, config, train_loader, valid_loader):
    router = model.segment_pattern_router
    epochs = int(config.get("segment_router_epochs", 8))
    training_share = float(config.get("segment_router_training_text_share", 0.5))
    fit_text = router.text is not None and model.text_conditioning_enabled
    if epochs < 1 or not 0 < training_share <= 1:
        raise ValueError("Segment router training needs positive epochs and a text training share in (0, 1]")
    if fit_text and valid_loader is None:
        raise ValueError("Text shares require a validation loader separate from router training")

    model.eval()
    router.text_share.zero_()
    router.numeric.requires_grad_(True)
    numeric = _fit_head(model, train_loader, config, epochs, use_text=False)
    if not any(epoch["scored_points"] for epoch in numeric):
        raise ValueError("No scored training targets for the numeric segment router")
    router.numeric.requires_grad_(False)
    textual = []
    calibration = None
    if fit_text:
        router.text.requires_grad_(True)
        router.text_share.fill_(training_share)
        textual = _fit_head(model, train_loader, config, epochs, use_text=True)
        router.text_share.zero_()
        if any(epoch["scored_points"] for epoch in textual):
            calibration = _calibrate_shares(model, valid_loader)
    control = None
    if model.segment_control_target and model.text_conditioning_enabled:
        control = _fit_control(model, train_loader, config)
    router.requires_grad_(False)
    return {
        "segment_control": control,
        "segment_ends": list(router.horizons),
        "training_text_share": training_share,
        "numeric_training": numeric,
        "text_training": textual,
        "validation": calibration,
        "text_share": router.text_share.tolist(),
    }
