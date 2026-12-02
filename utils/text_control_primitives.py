"""Auditable structured text control primitives and causal Delta-Text extraction."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping, Sequence

import numpy as np

SHAPES = ("ramp", "step", "impulse", "inflection")
SHAPE_TO_INDEX = {name: idx for idx, name in enumerate(SHAPES)}
INTENSITY_WORDS = {
    "none": 0.0,
    "weak": 0.35,
    "mild": 0.35,
    "slight": 0.35,
    "moderate": 0.65,
    "medium": 0.65,
    "strong": 1.0,
    "sharp": 1.0,
    "severe": 1.0,
}
UNCERTAINTY_WORDS = {
    "low": 0.15,
    "medium": 0.5,
    "moderate": 0.5,
    "high": 0.9,
    "extreme": 1.0,
}

# Supports both legacy syntax ("Target: X; steps 1-4; trend: increase.") and extended P1 syntax
# ("Target: X; steps 1-4; trend: increase; intensity: strong; shape: step; uncertainty: high.").
EXTENDED_CLAUSE = re.compile(
    r"^Target:\s*(?P<target>.+?);\s*steps\s+(?P<start>[1-9]\d*)-(?P<end>[1-9]\d*);\s*"
    r"trend:\s*(?P<trend>increase|decrease)"
    r"(?P<extras>(?:;\s*(?:intensity|shape|uncertainty):\s*[a-z0-9._-]+)*)\.$",
    re.I,
)
EXTRA_KV = re.compile(r";\s*(intensity|shape|uncertainty):\s*([a-z0-9._-]+)", re.I)

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "at", "by", "from", "with",
    "was", "were", "is", "are", "be", "been", "being", "as", "that", "this", "it", "its",
    "objective", "facts", "about", "monthly", "situation", "report", "percent", "per",
})


def segment_ranges(ends: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return tuple(zip((1, *(int(end) + 1 for end in ends[:-1])), (int(end) for end in ends), strict=True))


def _parse_level(raw: str, table: Mapping[str, float]) -> float | None:
    key = raw.strip().lower()
    if key in table:
        return float(table[key])
    try:
        val = float(key)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


def parse_control_primitives(text: str, target: str, ends: Sequence[int]) -> dict[str, np.ndarray]:
    """Parse legacy or extended BRIDGE commands into per-segment control arrays.

    Rejects malformed, foreign-target, duplicate, overlapping, or unsupported segment commands
    by safely falling back to all-zero controls.
    """
    expected = segment_ranges(ends)
    n_seg = len(expected)
    empty = {
        "directions": np.zeros(n_seg, dtype=np.float32),
        "intensities": np.zeros(n_seg, dtype=np.float32),
        "shape_weights": np.zeros((n_seg, len(SHAPES)), dtype=np.float32),
        "uncertainties": np.zeros(n_seg, dtype=np.float32),
    }
    empty["shape_weights"][:, 0] = 1.0  # Default basis is ramp.

    seen = [False] * n_seg
    directions = np.zeros(n_seg, dtype=np.float32)
    intensities = np.zeros(n_seg, dtype=np.float32)
    shape_weights = np.zeros((n_seg, len(SHAPES)), dtype=np.float32)
    shape_weights[:, 0] = 1.0
    uncertainties = np.zeros(n_seg, dtype=np.float32)

    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = EXTENDED_CLAUSE.fullmatch(stripped)
        if m is None or m.group("target").strip().casefold() != target.casefold():
            return empty
        limits = (int(m.group("start")), int(m.group("end")))
        if limits not in expected:
            return empty
        idx = expected.index(limits)
        if seen[idx]:
            return empty
        seen[idx] = True

        direction = 1.0 if m.group("trend").lower() == "increase" else -1.0
        intensity = 1.0
        shape_idx = 0  # ramp
        uncertainty = 0.0

        seen_keys: set[str] = set()
        for key, raw_val in EXTRA_KV.findall(m.group("extras") or ""):
            k = key.lower()
            if k in seen_keys:
                return empty
            seen_keys.add(k)
            if k == "intensity":
                parsed = _parse_level(raw_val, INTENSITY_WORDS)
                if parsed is None:
                    return empty
                intensity = parsed
            elif k == "shape":
                s_key = raw_val.strip().lower()
                if s_key not in SHAPE_TO_INDEX:
                    return empty
                shape_idx = SHAPE_TO_INDEX[s_key]
            elif k == "uncertainty":
                parsed = _parse_level(raw_val, UNCERTAINTY_WORDS)
                if parsed is None:
                    return empty
                uncertainty = parsed

        directions[idx] = direction
        intensities[idx] = intensity
        shape_weights[idx] = 0.0
        shape_weights[idx, shape_idx] = 1.0
        uncertainties[idx] = uncertainty

    return {
        "directions": directions,
        "intensities": intensities,
        "shape_weights": shape_weights,
        "uncertainties": uncertainties,
    }


def describe_primitive(
    target: str,
    ends: Sequence[int],
    signs: Sequence[float],
    *,
    intensities: Sequence[float | str] | None = None,
    shapes: Sequence[str] | None = None,
    uncertainties: Sequence[float | str] | None = None,
) -> str:
    """Format auditable legacy or extended BRIDGE control commands."""
    lines = []
    for idx, ((first, last), sign) in enumerate(zip(segment_ranges(ends), signs, strict=True)):
        if not sign:
            continue
        trend = "increase" if sign > 0 else "decrease"
        extras = []
        if intensities is not None and intensities[idx] is not None:
            val = intensities[idx]
            if isinstance(val, str):
                extras.append(f"intensity: {val}")
            elif abs(float(val) - 1.0) > 1e-6:
                extras.append(f"intensity: {float(val):.2f}")
        if shapes is not None and shapes[idx] is not None and str(shapes[idx]).lower() != "ramp":
            extras.append(f"shape: {str(shapes[idx]).lower()}")
        if uncertainties is not None and uncertainties[idx] is not None:
            uval = uncertainties[idx]
            if isinstance(uval, str):
                extras.append(f"uncertainty: {uval}")
            elif float(uval) > 1e-6:
                extras.append(f"uncertainty: {float(uval):.2f}")
        suffix = "".join(f"; {part}" for part in extras)
        lines.append(f"Target: {target}; steps {first}-{last}; trend: {trend}{suffix}.")
    return "\n".join(lines)


def build_shape_bases(horizons: Sequence[int]) -> np.ndarray:
    """Return localized (S, 4, H) shape bases: ramp, step, impulse, inflection."""
    ends = tuple(int(h) for h in horizons)
    starts = (0, *ends[:-1])
    total = ends[-1]
    bases = np.zeros((len(ends), len(SHAPES), total), dtype=np.float32)
    for i, (start, end) in enumerate(zip(starts, ends)):
        length = end - start
        if length < 1:
            continue
        u = np.linspace(0.0, 1.0, length, dtype=np.float32) if length > 1 else np.ones(1, dtype=np.float32)
        # 0: ramp — linear 0 -> 1 (identical to legacy BRIDGE control_ramps)
        bases[i, 0, start:end] = u
        # 1: step — fast front-loaded transition plateauing near 1 (u=0 stays 0 for smooth boundary)
        if length > 1:
            step = u / (u + 0.15)
            step = step / max(float(step[-1]), 1e-6)
        else:
            step = np.ones(1, dtype=np.float32)
        bases[i, 1, start:end] = step
        # 2: impulse — transient shock peaking mid-segment then decaying
        if length > 2:
            imp = np.sin(np.pi * u)
            imp = imp / max(float(imp.max()), 1e-6)
        else:
            imp = u
        bases[i, 2, start:end] = imp
        # 3: inflection — gentle initial slope preserving short-term continuity, accelerating late
        bases[i, 3, start:end] = u ** 2
    return bases


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z]{3,}", text.lower()) if tok not in _STOPWORDS}


def _signed_change(text: str, pattern: str) -> list[float]:
    vals = []
    for m in re.finditer(pattern, text, re.I):
        word = m.group("dir").lower()
        num = float(m.group("val").replace(",", ""))
        sign = 1.0 if word in ("up", "more", "above", "increased", "rose", "higher", "gain", "gained", "plus", "+") else -1.0
        vals.append(sign * num)
    return vals


def _extract_single_domain_signal(domain: str, text: str) -> dict[str, float]:
    """Extract target-polarity-aligned quantitative & semantic signals from a report body.

    Critical sign conventions (aligned strictly to target OT in Time-MMD):
    - Economy: OT = goods trade balance (exports - imports). Trade DEFICIT UP => OT DOWN (-1)!
    - Climate: OT = 100 - D0 (area outside drought). Wetter / precipitation above avg => OT UP (+1)!
    - Energy: OT = retail gasoline price. Gasoline/crude price UP => OT UP (+1).
    - Agriculture: OT = monthly retail broiler composite price. Broiler price UP / tight supply => OT UP (+1).
    """
    low = text.lower()
    if not low.strip() or "not applicable, as there is no mention" in low or "not enough information" in low:
        return dict(
            direct_polarity=0.0,
            causal_polarity=0.0,
            intensity=0.0,
            yoy_reversion=0.0,
            uncertainty=0.0,
            evidence_tier=0.0,
        )

    uncertainty_hits = len(re.findall(
        r"\b(?:uncertain(?:ty)?|volatile|volatility|extreme|severe|record|sharp(?:ly)?|surge|plunge|"
        r"disruption|outage|hurricane|storm|drought|crisis|spike|fluctuat\w*|unusual|mixed)\b",
        low,
    ))
    uncertainty = float(np.tanh(uncertainty_hits / 3.0))

    direct_pol = 0.0
    causal_pol = 0.0
    intensity = 0.0
    yoy_rev = 0.0
    tier = 0.0

    dom = domain.strip().lower()

    if dom == "economy":
        # Deficit changes have INVERTED sign for OT = exports - imports.
        m_def = re.search(
            r"(?:goods(?: and services)?|international|trade)\s+deficit(?:[^.\n;]|\.(?=\d)){0,65}?"
            r"\b(?P<dir>up|down|increased|decreased|rose|fell|widened|narrowed|expanded|contracted)\b"
            r"(?:(?:[^.\n;\d]|\.(?=\d)){0,20}\$?(?P<val>\d+(?:\.\d+)?)\s*(?:billion|million)?)?",
            low,
        )
        if m_def:
            d = m_def.group("dir")
            def_sign = 1.0 if d in ("up", "increased", "rose", "widened", "expanded") else -1.0
            mag = float(m_def.group("val")) if m_def.group("val") else 1.5
            # Deficit up => balance OT down.
            direct_pol = -def_sign * float(np.tanh(mag / 3.0))
            intensity = max(intensity, float(np.tanh(mag / 4.0)))
            tier = 1.0

        # Also check explicit exports vs imports deltas (exports up -> OT up, imports up -> OT down).
        exp_m = re.search(
            r"exports(?:[^.\n;]|\.(?=\d)){0,55}?(?:\$?(?P<v1>\d+(?:\.\d+)?)\s*billion\s*(?P<d1>more|less|higher|lower)|"
            r"\b(?P<d2>increased|decreased|rose|fell|up|down)\b(?:(?:[^.\n;\d]|\.(?=\d)){0,18}\$?(?P<v2>\d+(?:\.\d+)?))?)",
            low,
        )
        imp_m = re.search(
            r"imports(?:[^.\n;]|\.(?=\d)){0,55}?(?:\$?(?P<v1>\d+(?:\.\d+)?)\s*billion\s*(?P<d1>more|less|higher|lower)|"
            r"\b(?P<d2>increased|decreased|rose|fell|up|down)\b(?:(?:[^.\n;\d]|\.(?=\d)){0,18}\$?(?P<v2>\d+(?:\.\d+)?))?)",
            low,
        )
        net_flow = 0.0
        if exp_m:
            dw = exp_m.group("d1") or exp_m.group("d2")
            v = float(exp_m.group("v1") or exp_m.group("v2") or 1.0)
            net_flow += (1.0 if dw in ("more", "higher", "increased", "rose", "up") else -1.0) * v
            tier = max(tier, 0.7)
        if imp_m:
            dw = imp_m.group("d1") or imp_m.group("d2")
            v = float(imp_m.group("v1") or imp_m.group("v2") or 1.0)
            net_flow -= (1.0 if dw in ("more", "higher", "increased", "rose", "up") else -1.0) * v
            tier = max(tier, 0.7)
        if abs(net_flow) > 1e-6:
            causal_pol = float(np.tanh(net_flow / 3.0))
            intensity = max(intensity, abs(causal_pol))
            if direct_pol == 0.0:
                direct_pol = causal_pol

    elif dom == "climate":
        # OT = 100 - D0 (area outside drought). Wetter / above-avg precip => OT UP (+1).
        precip_m = re.search(
            r"(?:precipitation|rainfall)(?:[^.\n;]|\.(?=\d)){0,70}?(?P<val>\d+(?:\.\d+)?)\s*inch(?:es)?\s*(?P<dir>above|below)\s*(?:the\s+)?(?:long-term\s+)?(?:average|normal|mean)",
            low,
        )
        if precip_m:
            v = float(precip_m.group("val"))
            s = 1.0 if precip_m.group("dir") == "above" else -1.0
            causal_pol = s * float(np.tanh(v / 0.35))
            intensity = max(intensity, float(np.tanh(v / 0.45)))
            tier = max(tier, 0.75)

        if re.search(r"\b(?:wettest|much wetter|above[- ]average precipitation|wetter[- ]than[- ]normal|abundant rainfall)\b", low):
            causal_pol = float(np.clip(causal_pol + 0.5, -1.0, 1.0))
            intensity = max(intensity, 0.6)
            tier = max(tier, 0.7)
        if re.search(r"\b(?:driest|much drier|below[- ]average precipitation|drier[- ]than[- ]normal|precipitation deficit)\b", low):
            causal_pol = float(np.clip(causal_pol - 0.5, -1.0, 1.0))
            intensity = max(intensity, 0.6)
            tier = max(tier, 0.7)

        # Temperature anomaly: hotter than average worsens drought (OT down), cooler eases drought (OT up).
        temp_m = re.search(
            r"temperature(?:[^.\n;]|\.(?=\d)){0,65}?(?P<val>\d+(?:\.\d+)?)\s*(?:°|deg\w*)\s*[fc]?\s*(?P<dir>above|below)\s*(?:the\s+)?(?:average|normal)",
            low,
        )
        if temp_m:
            v = float(temp_m.group("val"))
            s = -1.0 if temp_m.group("dir") == "above" else 1.0
            causal_pol = float(np.clip(causal_pol + 0.35 * s * np.tanh(v / 2.5), -1.0, 1.0))
            tier = max(tier, 0.65)

        # Direct drought extent statements: drought expand/worsen => OT DOWN; drought shrink/improve => OT UP.
        drought_bad = bool(re.search(
            r"drought(?:[^.\n;]|\.(?=\d)){0,50}\b(?:expand\w*|worsen\w*|increas\w*|intensif\w*|severe|extreme|exceptional)\b|"
            r"\b(?:expand\w*|worsen\w*|increas\w*|severe|extreme)\b(?:[^.\n;]|\.(?=\d)){0,35}drought",
            low,
        ))
        drought_good = bool(re.search(
            r"drought(?:[^.\n;]|\.(?=\d)){0,50}\b(?:improv\w*|decreas\w*|shrink\w*|contract\w*|eas\w*|remov\w*|relie\w*|declin\w*)\b|"
            r"\b(?:improv\w*|decreas\w*|contract\w*|remov\w*|eas\w*)\b(?:[^.\n;]|\.(?=\d)){0,35}drought",
            low,
        ))
        if drought_bad and not drought_good:
            direct_pol = -0.75
            intensity = max(intensity, 0.7)
            tier = 1.0
        elif drought_good and not drought_bad:
            direct_pol = 0.75
            intensity = max(intensity, 0.7)
            tier = 1.0
        elif direct_pol == 0.0 and causal_pol != 0.0:
            # Precipitation/temperature anomaly is the causal driver of future drought coverage.
            direct_pol = causal_pol

        # Mean reversion cue when report says "near average / near long-term mean".
        if re.search(r"\bnear(?: the)? (?:long-term )?(?:average|mean|normal)\b", low):
            yoy_rev = 0.4

    elif dom == "energy":
        # Retail gasoline price weekly change (near-term momentum).
        wk_m = re.search(
            r"\$?(?P<val>\d+(?:\.\d+)?)\s*(?:per gallon\s*)?(?P<dir>more|less|above|below|higher|lower|up|down)\s*"
            r"(?:than\s+)?(?:the\s+)?(?:last|previous|prior)\s+week",
            low,
        )
        if wk_m:
            v = float(wk_m.group("val"))
            s = 1.0 if wk_m.group("dir") in ("more", "above", "higher", "up") else -1.0
            direct_pol = s * float(np.tanh(v / 0.06))
            intensity = max(intensity, float(np.tanh(v / 0.08)))
            tier = 1.0
        else:
            if re.search(r"gasoline\s+price(?:[^.\n;]|\.(?=\d)){0,40}\b(?:increased|rose|higher|up|climbed|jumped)\b", low):
                direct_pol = 0.55
                intensity = max(intensity, 0.55)
                tier = 1.0
            elif re.search(r"gasoline\s+price(?:[^.\n;]|\.(?=\d)){0,40}\b(?:decreased|declined|fell|lower|down|dropped)\b", low):
                direct_pol = -0.55
                intensity = max(intensity, 0.55)
                tier = 1.0

        # Year-ago gap: strong deviation above year-ago creates reversion pressure; below creates rebound.
        yr_m = re.search(
            r"\$?(?P<val>\d+(?:\.\d+)?)\s*(?:per gallon\s*)?(?P<dir>more|less|above|below|under|higher|lower)\s*"
            r"(?:than\s+)?(?:the\s+)?(?:year-ago|a year ago|last year|same time last year)",
            low,
        )
        if yr_m:
            v = float(yr_m.group("val"))
            s = 1.0 if yr_m.group("dir") in ("more", "above", "higher") else -1.0
            # Reversion points opposite to large YoY stretch; causal momentum aligns with mild YoY trend.
            yoy_rev = -s * float(np.tanh(v / 0.50))
            causal_pol = s * float(np.tanh(v / 0.50))
            tier = max(tier, 0.75)

        # Upstream crude oil / refinery mentions.
        if re.search(r"(?:crude oil|oil price|refinery outage|supply cut)(?:[^.\n;]|\.(?=\d)){0,35}\b(?:rose|increased|higher|up|tight|surge)\b", low):
            causal_pol = float(np.clip(causal_pol + 0.5, -1.0, 1.0))
            tier = max(tier, 0.7)
        elif re.search(r"(?:crude oil|oil price|inventories)(?:[^.\n;]|\.(?=\d)){0,35}\b(?:fell|decreased|lower|down|glut|surplus)\b", low):
            causal_pol = float(np.clip(causal_pol - 0.5, -1.0, 1.0))
            tier = max(tier, 0.7)

    elif dom == "agriculture":
        # Weekly composite whole bird / broiler price change (high-frequency leading signal for monthly OT).
        signed_m = re.search(r"change of\s*(?P<val>[+-]?\d+(?:\.\d+)?)\s*cents", low)
        if signed_m:
            v = float(signed_m.group("val"))
            direct_pol = float(np.tanh(v / 2.5))
            intensity = max(intensity, float(np.tanh(abs(v) / 3.0)))
            tier = 1.0
        else:
            wk_m = re.search(
                r"\b(?P<dir>up|down|increased|decreased|higher|lower)\b(?:[^.\n;\d]|\.(?=\d)){0,18}(?P<val>\d+(?:\.\d+)?)\s*cents\s*"
                r"(?:per (?:lb|pound)\s*)?(?:from|compared to)?\s*(?:last|previous|prior)\s+week",
                low,
            )
            if wk_m:
                v = float(wk_m.group("val"))
                s = 1.0 if wk_m.group("dir") in ("up", "increased", "higher") else -1.0
                direct_pol = s * float(np.tanh(v / 2.5))
                intensity = max(intensity, float(np.tanh(v / 3.0)))
                tier = 1.0

        # Price vs 3-year seasonal average: below 3-yr avg => upward reversion pressure; above => downward pressure.
        cur_m = re.search(r"(?:weighted average|whole bird price)(?:[^.\n;\d]|\.(?=\d)){0,35}(?P<cur>\d+(?:\.\d+)?)\s*cents", low)
        avg3_m = re.search(r"3-year average(?:[^.\n;\d]|\.(?=\d)){0,35}(?P<avg>\d+(?:\.\d+)?)\s*cents", low)
        if cur_m and avg3_m:
            cur_v, avg_v = float(cur_m.group("cur")), float(avg3_m.group("avg"))
            gap = (avg_v - cur_v) / max(avg_v, 1.0)
            yoy_rev = float(np.tanh(gap / 0.12))
            tier = max(tier, 0.75)

        # Supply / demand tightness cues.
        if re.search(r"(?:demand(?:[^.\n;]|\.(?=\d)){0,25}\b(?:strong|active|good|firm)\b|suppl(?:y|ies)(?:[^.\n;]|\.(?=\d)){0,25}\b(?:tight|short|scarce)\b)", low):
            causal_pol = float(np.clip(causal_pol + 0.55, -1.0, 1.0))
            intensity = max(intensity, 0.45)
            tier = max(tier, 0.65)
        if re.search(r"(?:demand(?:[^.\n;]|\.(?=\d)){0,25}\b(?:weak|slow|sluggish|light)\b|suppl(?:y|ies)(?:[^.\n;]|\.(?=\d)){0,25}\b(?:ample|heavy|abundant|excess)\b)", low):
            causal_pol = float(np.clip(causal_pol - 0.55, -1.0, 1.0))
            intensity = max(intensity, 0.45)
            tier = max(tier, 0.65)
        if re.search(r"\bprices?\s+(?:are|were|remained)\s+steady\b", low):
            intensity = min(intensity, 0.25)
            tier = max(tier, 0.6)

    elif dom == "socialgood":
        # OT = monthly U.S. unemployment rate (%). Higher unemployment / weaker labor market => OT UP (+1).
        unemp_up = bool(re.search(r"unemployment(?:\s+rate)?(?:[^.\n;]|\.(?=\d)){0,45}\b(?:rose|increased|up|higher|edged up|climbed|jumped|deteriorat\w*)\b", low))
        unemp_dn = bool(re.search(r"unemployment(?:\s+rate)?(?:[^.\n;]|\.(?=\d)){0,45}\b(?:fell|decreased|declined|down|lower|edged down|dropped|improv\w*)\b", low))
        unchanged = bool(re.search(r"unemployment(?:\s+rate)?(?:[^.\n;]|\.(?=\d)){0,45}\b(?:unchanged|remained|little changed|steady|flat)\b", low))
        if unemp_up and not unemp_dn:
            direct_pol = 0.70
            intensity = 0.65
            tier = 1.0
        elif unemp_dn and not unemp_up:
            direct_pol = -0.70
            intensity = 0.65
            tier = 1.0
        elif unchanged:
            direct_pol = 0.0
            intensity = 0.15
            tier = 0.8
        # Payroll / job gains (more jobs => unemployment OT DOWN; layoffs/job losses => OT UP).
        if re.search(r"\b(?:job gains|employment (?:rose|increased|grew)|payrolls? (?:rose|increased|added))\b", low):
            causal_pol = float(np.clip(causal_pol - 0.55, -1.0, 1.0))
            intensity = max(intensity, 0.5)
            tier = max(tier, 0.75)
        if re.search(r"\b(?:job loss\w*|layoffs?|employment (?:fell|decreased|declined)|labor market conditions deteriorated)\b", low):
            causal_pol = float(np.clip(causal_pol + 0.65, -1.0, 1.0))
            intensity = max(intensity, 0.6)
            tier = max(tier, 0.75)

    elif dom == "traffic":
        # OT = monthly U.S. vehicle miles traveled. Positive % change => OT UP (+1).
        pct_m = re.search(
            r"(?:changed by|change of|a)\s*(?P<val>[+-]?\d+(?:\.\d+)?)%|"
            r"\b(?P<dir>increased|decreased|rose|fell|up|down)\s+(?:by\s+)?(?P<val2>\d+(?:\.\d+)?)%",
            low,
        )
        if pct_m:
            if pct_m.group("val") is not None:
                v = float(pct_m.group("val"))
            else:
                sgn = 1.0 if pct_m.group("dir") in ("increased", "rose", "up") else -1.0
                v = sgn * float(pct_m.group("val2"))
            direct_pol = float(np.tanh(v / 5.0))
            intensity = float(np.tanh(abs(v) / 8.0))
            # Large YoY deviation (e.g. -47% lockdown) carries mean-reversion pull on far horizon.
            yoy_rev = -float(np.tanh(v / 15.0)) if abs(v) > 5.0 else 0.0
            tier = 1.0

    elif dom == "health_us":
        # OT = weekly proportion of outpatient visits for ILI (%). Above baseline / rising => high flu activity.
        cur_m = re.search(r"(?:was|at|reached|reported)\s*(?P<cur>\d+(?:\.\d+)?)%", low)
        base_m = re.search(r"baseline(?:\s+of)?\s*(?P<base>\d+(?:\.\d+)?)%", low)
        if cur_m and base_m:
            cur_v, base_v = float(cur_m.group("cur")), float(base_m.group("base"))
            gap = cur_v - base_v
            # Above baseline signals active epidemic (near pressure, far mean reversion back toward baseline).
            direct_pol = float(np.tanh(gap / 1.5))
            yoy_rev = -float(np.tanh(gap / 2.0))
            intensity = float(np.tanh(abs(gap) / 2.0))
            tier = 1.0
        elif re.search(r"\babove(?:\s+the)?\s+national\s+baseline\b", low):
            direct_pol = 0.55
            yoy_rev = -0.45
            intensity = 0.55
            tier = 0.9
        elif re.search(r"\bbelow(?:\s+the)?\s+national\s+baseline\b", low):
            direct_pol = -0.35
            yoy_rev = 0.15
            intensity = 0.35
            tier = 0.9
        if re.search(r"\b(?:increas\w*|ris\w*|elevated|widespread|high activity)\b", low):
            causal_pol = float(np.clip(causal_pol + 0.5, -1.0, 1.0))
            tier = max(tier, 0.7)
        if re.search(r"\b(?:decreas\w*|declin\w*|low activity|subsiding)\b", low):
            causal_pol = float(np.clip(causal_pol - 0.5, -1.0, 1.0))
            tier = max(tier, 0.7)

    else:
        up_hits = len(re.findall(r"\b(?:increas\w*|ris\w*|rose|higher|surge\w*|expand\w*|strong\w*|gain\w*)\b", low))
        dn_hits = len(re.findall(r"\b(?:decreas\w*|declin\w*|fall\w*|fell|lower|drop\w*|contract\w*|weak\w*|loss\w*)\b", low))
        if up_hits or dn_hits:
            direct_pol = float(np.tanh((up_hits - dn_hits) / 2.0))
            intensity = abs(direct_pol)
            tier = 0.7

    return dict(
        direct_polarity=float(np.clip(direct_pol, -1.0, 1.0)),
        causal_polarity=float(np.clip(causal_pol, -1.0, 1.0)),
        intensity=float(np.clip(intensity, 0.0, 1.0)),
        yoy_reversion=float(np.clip(yoy_rev, -1.0, 1.0)),
        uncertainty=float(np.clip(uncertainty, 0.0, 1.0)),
        evidence_tier=float(np.clip(tier, 0.0, 1.0)),
    )


@dataclass(frozen=True)
class PrimitiveFeatures:
    """Compact causal Delta-Text control primitives for a single forecast origin."""
    direct_polarity: float
    causal_polarity: float
    delta_polarity: float
    intensity: float
    yoy_reversion: float
    uncertainty: float
    novelty: float
    freshness: float
    evidence_tier: float
    shape_weights: np.ndarray  # (4,) over ramp, step, impulse, inflection

    def as_vector(self) -> np.ndarray:
        return np.concatenate([
            np.array([
                self.direct_polarity,
                self.causal_polarity,
                self.delta_polarity,
                self.intensity,
                self.yoy_reversion,
                self.uncertainty,
                self.novelty,
                self.freshness,
                self.evidence_tier,
            ], dtype=np.float32),
            self.shape_weights.astype(np.float32),
        ])


def extract_report_primitives(
    domain: str,
    current_facts: Sequence[str],
    previous_facts: Sequence[str] | None = None,
    *,
    age_days: float = 0.0,
    tau_days: float = 30.0,
) -> PrimitiveFeatures:
    """Extract causal, Delta-Text control primitives from as-of available report facts.

    Uses the most recent report(s) for current signal and compares against the preceding report
    to isolate genuinely new narrative surprise (Delta-Text) rather than stale background.
    """
    valid_cur = [str(f).strip() for f in current_facts if str(f).strip()]
    if not valid_cur:
        return PrimitiveFeatures(
            direct_polarity=0.0,
            causal_polarity=0.0,
            delta_polarity=0.0,
            intensity=0.0,
            yoy_reversion=0.0,
            uncertainty=0.0,
            novelty=0.0,
            freshness=0.0,
            evidence_tier=0.0,
            shape_weights=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )

    # Exponentially weight recent facts so the freshest report dominates.
    per_fact = [_extract_single_domain_signal(domain, fact) for fact in valid_cur]
    weights = np.array([0.5 ** (len(per_fact) - 1 - idx) for idx in range(len(per_fact))], dtype=float)
    weights /= weights.sum()

    agg = {
        key: float(sum(w * item[key] for w, item in zip(weights, per_fact)))
        for key in ("direct_polarity", "causal_polarity", "intensity", "yoy_reversion", "uncertainty")
    }
    tier = max(item["evidence_tier"] for item in per_fact)

    # Delta-Text: compare latest fact against previous fact(s) (either prior report in window or earlier archive).
    valid_prev = [str(f).strip() for f in (previous_facts or ()) if str(f).strip()]
    if not valid_prev and len(valid_cur) >= 2:
        valid_prev = valid_cur[:-1]

    if valid_prev:
        prev_sig = _extract_single_domain_signal(domain, valid_prev[-1])
        cur_sig = per_fact[-1]
        cur_score = 0.65 * cur_sig["direct_polarity"] + 0.35 * cur_sig["causal_polarity"]
        prev_score = 0.65 * prev_sig["direct_polarity"] + 0.35 * prev_sig["causal_polarity"]
        delta_polarity = float(np.clip(cur_score - prev_score, -1.0, 1.0))
        cur_toks = _content_tokens(valid_cur[-1])
        prev_toks = _content_tokens(valid_prev[-1])
        novelty = float(len(cur_toks - prev_toks) / max(len(cur_toks), 1)) if cur_toks else 0.0
    else:
        cur_sig = per_fact[-1]
        delta_polarity = float(np.clip(0.65 * cur_sig["direct_polarity"] + 0.35 * cur_sig["causal_polarity"], -1.0, 1.0))
        novelty = 1.0

    freshness = float(math.exp(-max(float(age_days), 0.0) / max(float(tau_days), 1.0)))

    # Infer semantic shape distribution over (ramp, step, impulse, inflection).
    ramp_s = 0.5 + 0.5 * abs(agg["direct_polarity"]) * (1.0 - abs(delta_polarity) * 0.5)
    step_s = 0.2 + 0.9 * agg["intensity"] * abs(delta_polarity)
    impulse_s = 0.2 + 0.8 * agg["uncertainty"] + 0.4 * abs(agg["yoy_reversion"])
    inflection_s = 0.2 + 0.9 * float(agg["direct_polarity"] * delta_polarity < 0 or abs(delta_polarity) > 0.5)
    logits = np.array([ramp_s, step_s, impulse_s, inflection_s], dtype=np.float32) * 2.0
    logits -= logits.max()
    shape_w = np.exp(logits)
    shape_w /= shape_w.sum()

    return PrimitiveFeatures(
        direct_polarity=agg["direct_polarity"],
        causal_polarity=agg["causal_polarity"],
        delta_polarity=delta_polarity,
        intensity=agg["intensity"],
        yoy_reversion=agg["yoy_reversion"],
        uncertainty=agg["uncertainty"],
        novelty=novelty,
        freshness=freshness,
        evidence_tier=tier,
        shape_weights=shape_w,
    )
