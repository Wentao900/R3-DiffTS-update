"""Local Qwen3-8B 1-token logit probe extractor for auditable, strictly as-of causal primitives."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from utils.text_control_primitives import PrimitiveFeatures

DEFAULT_QWEN_DIR = Path("/wxxy1/R3-DiffTS-update-codex-vigorous-bhaskara-copy/Qwen3-8B")

DOMAIN_SPECS: dict[str, dict[str, str]] = {
    "Economy": {
        "unit_step": "months",
        "target_def": (
            "Monthly U.S. goods trade balance (exports minus imports, nominal USD). "
            "IMPORTANT SIGN: A LARGER/WIDENING trade deficit means the target moves DOWN (-). "
            "A smaller/narrowing deficit or rising exports vs imports means the target moves UP (+)."
        ),
    },
    "Agriculture": {
        "unit_step": "months",
        "target_def": (
            "Monthly U.S. retail broiler composite chicken price (cents/lb). "
            "Rising wholesale/composite broiler prices, tight supply, or strong demand mean the target moves UP (+). "
            "Falling prices or ample supply/weak demand mean the target moves DOWN (-)."
        ),
    },
    "Energy": {
        "unit_step": "weeks",
        "target_def": (
            "Weekly U.S. retail gasoline price (USD/gallon, all grades). "
            "Rising gasoline or crude oil prices, refinery outages, or tightening inventories mean the target moves UP (+). "
            "Falling prices or rising supply/inventories mean the target moves DOWN (-)."
        ),
    },
    "Climate": {
        "unit_step": "weeks",
        "target_def": (
            "Weekly percentage of contiguous U.S. area FREE of drought (100 - D0). "
            "IMPORTANT SIGN: Wetter conditions, above-average precipitation, or shrinking drought mean the target moves UP (+). "
            "Drier conditions, below-average precipitation, extreme heat, or expanding drought mean the target moves DOWN (-)."
        ),
    },
    "SocialGood": {
        "unit_step": "months",
        "target_def": (
            "Monthly U.S. unemployment rate (%). "
            "IMPORTANT SIGN: Higher unemployment, layoffs, or deteriorating labor market mean the target moves UP (+). "
            "Falling unemployment or strong job gains mean the target moves DOWN (-)."
        ),
    },
    "Traffic": {
        "unit_step": "months",
        "target_def": (
            "Monthly U.S. total highway travel volume (vehicle miles traveled). "
            "Increasing traffic, positive YoY travel growth, or reopening recovery mean the target moves UP (+). "
            "Falling travel volume or mobility restrictions mean the target moves DOWN (-)."
        ),
    },
    "Health_US": {
        "unit_step": "weeks",
        "target_def": (
            "Weekly percentage of U.S. outpatient visits for influenza-like illness (ILI%). "
            "Rising flu activity or elevated spread above epidemic baseline means near-term UP (+); "
            "subsiding activity or post-peak decline means DOWN (-)."
        ),
    },
}

_SYSTEM_LETTER = (
    "You are an as-of quantitative time-series analyst. Read ONLY the provided text and target definition. "
    "Output ONLY a single uppercase option letter (no explanation, no punctuation)."
)

_DIR_VALUES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
_UNC_VALUES = np.array([0.0, 0.3333333, 0.6666667, 1.0], dtype=np.float64)


def _sha_key(*parts: str) -> str:
    h = sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def _entropy_confidence(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    ent = float(-np.sum(p * np.log(p)))
    max_ent = math.log(len(probs))
    return float(np.clip(1.0 - ent / max(max_ent, 1e-8), 0.0, 1.0))


def summarize_numeric_history(z_hist: np.ndarray) -> str:
    """Concise, scale-standardized summary of the visible lookback window (strictly pre-origin)."""
    arr = np.asarray(z_hist, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return "no history"
    mean = float(np.mean(arr))
    sd = float(np.std(arr)) + 1e-6
    last6 = arr[-min(6, arr.size) :]
    slope_recent = (last6[-1] - last6[0]) / max(len(last6) - 1, 1)
    slope_full = (arr[-1] - arr[0]) / max(len(arr) - 1, 1)
    stretch = (arr[-1] - mean) / sd
    recent_vol = float(np.std(last6)) / sd
    vals_str = ", ".join(f"{v:+.2f}" for v in last6)
    return (
        f"Standardized history (z-score): last {len(last6)} steps=[{vals_str}]; "
        f"latest_vs_window_mean={stretch:+.2f} SD; recent_slope={slope_recent:+.3f}/step; "
        f"full_window_slope={slope_full:+.3f}/step; recent_vol_ratio={recent_vol:.2f}."
    )


@dataclass(frozen=True)
class LLMWindowSignal:
    """Combined Qwen3-8B report-level (+Delta-Text) and history-contextual signals for one origin."""
    near_dir: float
    near_conf: float
    far_dir: float
    far_conf: float
    delta_near: float
    delta_far: float
    shape_probs: np.ndarray      # (4,) ramp, step, impulse, inflection
    shift_prob: float
    llm_unc: float
    delta_unc: float
    ctx_surprise_dir: float
    ctx_surprise_conf: float
    ctx_expert_probs: np.ndarray  # (5,) trend, season, state, mean, event
    has_report: bool
    freshness: float

    def to_report_primitive(self) -> PrimitiveFeatures:
        """Convert pure report-level Qwen3-8B signal into a PrimitiveFeatures object."""
        if not self.has_report:
            return PrimitiveFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        intensity = float(np.clip(max(abs(self.near_dir), abs(self.far_dir)) * (0.5 + 0.5 * self.shift_prob), 0.0, 1.0))
        tier = float(np.clip(0.35 + 0.65 * max(self.near_conf, self.far_conf) * self.shift_prob, 0.0, 1.0))
        return PrimitiveFeatures(
            direct_polarity=float(self.near_dir),
            causal_polarity=float(self.far_dir),
            delta_polarity=float(np.clip(self.delta_near, -1.0, 1.0)),
            intensity=intensity,
            yoy_reversion=float(self.far_dir - self.near_dir) * 0.5,
            uncertainty=float(self.llm_unc),
            novelty=float(np.clip(abs(self.delta_near) + abs(self.delta_far), 0.0, 1.0)),
            freshness=float(self.freshness),
            evidence_tier=tier,
            shape_weights=self.shape_probs.astype(np.float32),
        )


class QwenPrimitiveExtractor:
    """Fast batched 1-token logit prober on local Qwen3-8B with deterministic SHA-256 disk caching."""

    def __init__(self, model_dir: Path | str = DEFAULT_QWEN_DIR, device: str = "cuda:0", batch_size: int = 32):
        self.model_dir = Path(model_dir)
        self.device = device
        self.batch_size = int(batch_size)
        self._tokenizer = None
        self._model = None
        self._letter_ids: torch.Tensor | None = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        ids = [tok.encode(ch, add_special_tokens=False) for ch in "ABCDE"]
        if any(len(x) != 1 for x in ids):
            raise RuntimeError(f"Unexpected multi-token letter encodings: {ids}")
        self._tokenizer = tok
        self._model = model
        self._letter_ids = torch.tensor([x[0] for x in ids], device=self.device)

    @torch.inference_mode()
    def _score_prompts(self, user_prompts: Sequence[str], n_options: int = 5) -> np.ndarray:
        """Score a batch of user prompts, returning (N, n_options) calibrated probabilities."""
        if not user_prompts:
            return np.zeros((0, n_options), dtype=np.float64)
        self._ensure_loaded()
        tok = self._tokenizer
        option_ids = self._letter_ids[:n_options]
        chat_texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": _SYSTEM_LETTER}, {"role": "user", "content": up}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for up in user_prompts
        ]
        # Sort by length for tight padding and restore original order after inference.
        order = np.argsort([len(t) for t in chat_texts])
        out = np.zeros((len(chat_texts), n_options), dtype=np.float64)
        for start in range(0, len(order), self.batch_size):
            batch_idx = order[start : start + self.batch_size]
            batch_texts = [chat_texts[i] for i in batch_idx]
            enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(self.device)
            logits = self._model(**enc).logits[:, -1, option_ids].float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            out[batch_idx] = probs
        return out

    def score_unique_reports(
        self,
        domain: str,
        facts: Sequence[str],
        cache_path: Path | None = None,
    ) -> dict[str, dict]:
        """Score unique report texts with 4 report-level 1-token probes; reuse SHA-256 disk cache."""
        spec = DOMAIN_SPECS.get(domain, {"unit_step": "steps", "target_def": f"Target series for {domain}."})
        target_def = spec["target_def"]
        unit = spec["unit_step"]

        cache: dict[str, dict] = {}
        if cache_path is not None and cache_path.exists():
            cache = json.loads(cache_path.read_text())

        unique_facts = list(dict.fromkeys(str(f).strip() for f in facts if str(f).strip()))
        missing_keys, missing_facts = [], []
        for fact in unique_facts:
            key = _sha_key("report_v1", domain, target_def, fact)
            if key not in cache:
                missing_keys.append(key)
                missing_facts.append(fact)

        if missing_facts:
            p_near = [
                f"Target: {target_def}\nReport fact: {fact[:900]}\n"
                f"Question: Based ONLY on this report, what is the expected directional pressure on the target over the NEXT 1 to 6 {unit}?\n"
                f"A=Strong Down, B=Mild Down, C=Neutral/Not Applicable, D=Mild Up, E=Strong Up.\nAnswer (A/B/C/D/E):"
                for fact in missing_facts
            ]
            p_far = [
                f"Target: {target_def}\nReport fact: {fact[:900]}\n"
                f"Question: Based ONLY on this report, what is the expected directional pressure (including mean-reversion or persistence) on the target over the LATER 7 to 12 {unit}?\n"
                f"A=Strong Down, B=Mild Down, C=Neutral/Reverted, D=Mild Up, E=Strong Up.\nAnswer (A/B/C/D/E):"
                for fact in missing_facts
            ]
            p_shape = [
                f"Target: {target_def}\nReport fact: {fact[:900]}\n"
                f"Question: Which future trajectory shape does this report best imply?\n"
                f"A=Gradual steady drift (ramp), B=Abrupt level shift (step), C=Temporary shock then fade (impulse), "
                f"D=Delayed turning point (inflection), E=No meaningful shift (stable).\nAnswer (A/B/C/D/E):"
                for fact in missing_facts
            ]
            p_unc = [
                f"Target: {target_def}\nReport fact: {fact[:900]}\n"
                f"Question: How much forecast uncertainty, volatility, or shock risk for the target does this report signal?\n"
                f"A=Calm/Low risk, B=Normal, C=Elevated uncertainty/volatility, D=Severe shock/extreme tail risk.\nAnswer (A/B/C/D):"
                for fact in missing_facts
            ]

            probs_near = self._score_prompts(p_near, n_options=5)
            probs_far = self._score_prompts(p_far, n_options=5)
            probs_shape = self._score_prompts(p_shape, n_options=5)
            probs_unc = self._score_prompts(p_unc, n_options=4)

            for key, pn, pf, ps, pu in zip(missing_keys, probs_near, probs_far, probs_shape, probs_unc):
                shape4 = ps[:4]
                shift_p = float(np.clip(1.0 - ps[4], 0.0, 1.0))
                shape4_norm = (shape4 / max(float(shape4.sum()), 1e-8)).tolist()
                cache[key] = {
                    "near_dir": float(np.dot(pn, _DIR_VALUES)),
                    "near_conf": _entropy_confidence(pn),
                    "far_dir": float(np.dot(pf, _DIR_VALUES)),
                    "far_conf": _entropy_confidence(pf),
                    "shape_probs": shape4_norm,
                    "shift_prob": shift_p,
                    "llm_unc": float(np.dot(pu, _UNC_VALUES)),
                }

            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=2) + "\n")

        return {
            fact: cache[_sha_key("report_v1", domain, target_def, fact)]
            for fact in unique_facts
        }

    def score_contextual_windows(
        self,
        domain: str,
        records: Sequence[tuple[str, str]],
        cache_path: Path | None = None,
    ) -> dict[tuple[str, str], dict]:
        """Score (history_summary, combined_fact) pairs with 2 contextual 1-token probes.

        Symmetrically evaluates BOTH real reports and matched stale donor reports against the
        same visible numeric history summary (zero future leakage).
        """
        spec = DOMAIN_SPECS.get(domain, {"unit_step": "steps", "target_def": f"Target series for {domain}."})
        target_def = spec["target_def"]
        unit = spec["unit_step"]

        cache: dict[str, dict] = {}
        if cache_path is not None and cache_path.exists():
            cache = json.loads(cache_path.read_text())

        unique_pairs = list(dict.fromkeys((h.strip(), f.strip()) for h, f in records if f.strip()))
        missing_keys, missing_pairs = [], []
        for hist_s, fact_s in unique_pairs:
            key = _sha_key("ctx_v1", domain, target_def, hist_s, fact_s)
            if key not in cache:
                missing_keys.append(key)
                missing_pairs.append((hist_s, fact_s))

        if missing_pairs:
            p_surp = [
                f"Target: {target_def}\n{hist_s}\nLatest report: {fact_s[:800]}\n"
                f"Question: RELATIVE to what the recent numeric trajectory already implies, does this report signal an "
                f"additional surprise over the next 1 to 6 {unit}?\n"
                f"A=Strong downward surprise below numeric trend, B=Mild downward surprise, "
                f"C=Already priced in / No surprise, D=Mild upward surprise, E=Strong upward surprise above numeric trend.\n"
                f"Answer (A/B/C/D/E):"
                for hist_s, fact_s in missing_pairs
            ]
            p_exp = [
                f"Target: {target_def}\n{hist_s}\nLatest report: {fact_s[:800]}\n"
                f"Question: Combining the numeric history AND this report, which forecast pattern is MOST appropriate for the next 1 to 6 {unit}?\n"
                f"A=Continue historical linear trend, B=Follow recurring seasonal cycle, "
                f"C=Stay flat near latest level (persistence), D=Mean-revert back toward historical average, "
                f"E=Short-term momentum shock then decay.\nAnswer (A/B/C/D/E):"
                for hist_s, fact_s in missing_pairs
            ]

            probs_surp = self._score_prompts(p_surp, n_options=5)
            probs_exp = self._score_prompts(p_exp, n_options=5)

            for key, ps, pe in zip(missing_keys, probs_surp, probs_exp):
                cache[key] = {
                    "ctx_surprise_dir": float(np.dot(ps, _DIR_VALUES)),
                    "ctx_surprise_conf": _entropy_confidence(ps),
                    "ctx_expert_probs": pe.tolist(),
                }

            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=2) + "\n")

        return {
            pair: cache[_sha_key("ctx_v1", domain, target_def, pair[0], pair[1])]
            for pair in unique_pairs
        }


def build_llm_window_signal(
    cur_facts: Sequence[str],
    prev_facts: Sequence[str],
    hist_summary: str,
    report_scores: Mapping[str, Mapping],
    ctx_scores: Mapping[tuple[str, str], Mapping],
    *,
    age_days: float = 0.0,
    tau_days: float = 30.0,
) -> LLMWindowSignal:
    """Aggregate cached Qwen3-8B report & contextual scores into an LLMWindowSignal (including LLM Delta-Text)."""
    valid_cur = [str(f).strip() for f in cur_facts if str(f).strip() and str(f).strip() in report_scores]
    if not valid_cur:
        return LLMWindowSignal(
            near_dir=0.0, near_conf=0.0, far_dir=0.0, far_conf=0.0,
            delta_near=0.0, delta_far=0.0,
            shape_probs=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            shift_prob=0.0, llm_unc=0.0, delta_unc=0.0,
            ctx_surprise_dir=0.0, ctx_surprise_conf=0.0,
            ctx_expert_probs=np.full(5, 0.2, dtype=np.float64),
            has_report=False, freshness=0.0,
        )

    weights = np.array([0.5 ** (len(valid_cur) - 1 - idx) for idx in range(len(valid_cur))], dtype=np.float64)
    weights /= weights.sum()

    near_dir = float(sum(w * report_scores[f]["near_dir"] for w, f in zip(weights, valid_cur)))
    near_conf = float(sum(w * report_scores[f]["near_conf"] for w, f in zip(weights, valid_cur)))
    far_dir = float(sum(w * report_scores[f]["far_dir"] for w, f in zip(weights, valid_cur)))
    far_conf = float(sum(w * report_scores[f]["far_conf"] for w, f in zip(weights, valid_cur)))
    shift_prob = float(sum(w * report_scores[f]["shift_prob"] for w, f in zip(weights, valid_cur)))
    llm_unc = float(sum(w * report_scores[f]["llm_unc"] for w, f in zip(weights, valid_cur)))
    shape_probs = sum(w * np.asarray(report_scores[f]["shape_probs"], dtype=np.float64) for w, f in zip(weights, valid_cur))
    shape_probs = shape_probs / max(float(shape_probs.sum()), 1e-8)

    # LLM Delta-Text: belief shift between newest report and preceding report!
    valid_prev = [str(f).strip() for f in prev_facts if str(f).strip() and str(f).strip() in report_scores]
    if not valid_prev and len(valid_cur) >= 2:
        valid_prev = valid_cur[:-1]
    latest = report_scores[valid_cur[-1]]
    if valid_prev:
        prior = report_scores[valid_prev[-1]]
        delta_near = float(np.clip(latest["near_dir"] - prior["near_dir"], -1.0, 1.0))
        delta_far = float(np.clip(latest["far_dir"] - prior["far_dir"], -1.0, 1.0))
        delta_unc = float(np.clip(latest["llm_unc"] - prior["llm_unc"], -1.0, 1.0))
    else:
        delta_near = float(latest["near_dir"])
        delta_far = float(latest["far_dir"])
        delta_unc = float(latest["llm_unc"])

    # Contextual window probe lookup using newest report text (matching how score_contextual_windows keys it).
    latest_fact = valid_cur[-1]
    ctx = ctx_scores.get((hist_summary.strip(), latest_fact))
    if ctx is not None:
        ctx_dir = float(ctx["ctx_surprise_dir"])
        ctx_conf = float(ctx["ctx_surprise_conf"])
        ctx_exp = np.asarray(ctx["ctx_expert_probs"], dtype=np.float64)
    else:
        ctx_dir, ctx_conf, ctx_exp = 0.0, 0.0, np.full(5, 0.2, dtype=np.float64)

    freshness = float(math.exp(-max(float(age_days), 0.0) / max(float(tau_days), 1.0)))
    return LLMWindowSignal(
        near_dir=near_dir, near_conf=near_conf,
        far_dir=far_dir, far_conf=far_conf,
        delta_near=delta_near, delta_far=delta_far,
        shape_probs=shape_probs, shift_prob=shift_prob,
        llm_unc=llm_unc, delta_unc=delta_unc,
        ctx_surprise_dir=ctx_dir, ctx_surprise_conf=ctx_conf,
        ctx_expert_probs=ctx_exp,
        has_report=True, freshness=freshness,
    )
