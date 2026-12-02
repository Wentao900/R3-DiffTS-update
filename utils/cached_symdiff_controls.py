"""Rebuild the v3 real-report and matched-donor controls from frozen probe scores."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from utils.causal_text_state import (
    CAUSAL_STATE_DIM,
    build_causal_text_states,
    fit_magnitude_scale,
    infer_report_cadence_days,
)
from utils.qwen_primitive_extractor import DOMAIN_SPECS, _sha_key


@dataclass(frozen=True)
class CachedV3Controls:
    real: np.ndarray
    available: np.ndarray
    donor: np.ndarray | None
    donor_available: np.ndarray | None

    @property
    def paired(self) -> np.ndarray | None:
        return None if self.donor_available is None else self.available & self.donor_available


def cached_v3_controls(data, domain, reference: Path, origins, *, include_donor=True):
    """Use the upgraded v3 CTI and its training-only scale for the specified origins."""
    cache_path = Path(reference) / domain / "qwen_report_cache.json"
    report_cache = json.loads(cache_path.read_text())
    reports = data["reports"]
    target = DOMAIN_SPECS[domain]["target_def"]
    missing = sum(
        _sha_key("report_v1", domain, target, str(fact).strip()) not in report_cache
        for fact in reports.fact.unique()
    )
    if missing:
        raise ValueError(f"{domain}: {missing} reports missing from {cache_path}")
    cutoff = data["train_cutoff"]
    scale = fit_magnitude_scale(reports, cutoff)
    cadence = infer_report_cadence_days(reports.loc[reports.end_date < cutoff])

    def build(donor):
        # With train_cadence, v3 takes the contextual impulse from report probes.
        # The window cache is used only in the legacy mode without train_cadence.
        states = build_causal_text_states(
            domain, data["numeric"], reports, data["z"], origins, data["history"],
            report_cache, {}, magnitude_scale=scale, donor_nonoverlap=donor,
            train_cadence=cadence,
        )
        controls = np.asarray([s.control_vector() for s in states], dtype=np.float32)
        available = np.asarray([s.has_text for s in states], dtype=bool)
        return controls.reshape(-1, CAUSAL_STATE_DIM), available

    real, available = build(False)
    donor, donor_available = build(True) if include_donor else (None, None)
    return CachedV3Controls(real, available, donor, donor_available)
