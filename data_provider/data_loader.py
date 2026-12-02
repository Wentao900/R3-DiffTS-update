import os
import re
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import warnings
from utils.timefeatures import time_features
from utils.trend_prior import build_trend_fields, trend_fields_to_vector

try:
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
except ImportError:
    class StandardScaler:  # minimal fallback
        def fit(self, X):
            self.mean_ = np.mean(X, axis=0, keepdims=True)
            self.scale_ = np.std(X, axis=0, ddof=0, keepdims=True)
            self.scale_[self.scale_ == 0] = 1.0
            return self

        def transform(self, X):
            return (X - self.mean_) / self.scale_

        def inverse_transform(self, X):
            return X * self.scale_ + self.mean_

    class MinMaxScaler:  # minimal fallback, feature_range=(-1, 1)
        def __init__(self, feature_range=(-1, 1)):
            self.feature_range = feature_range

        def fit(self, X):
            self.data_min_ = np.min(X, axis=0, keepdims=True)
            self.data_max_ = np.max(X, axis=0, keepdims=True)
            self.scale_ = self.data_max_ - self.data_min_
            self.scale_[self.scale_ == 0] = 1.0
            return self

        def transform(self, X):
            min_a, max_a = self.feature_range
            norm = (X - self.data_min_) / self.scale_
            return norm * (max_a - min_a) + min_a

        def inverse_transform(self, X):
            min_a, max_a = self.feature_range
            norm = (X - min_a) / (max_a - min_a)
            return norm * self.scale_ + self.data_min_

warnings.filterwarnings('ignore')


_REPORT_SOURCE = (
    r"(?:the|this|that) (?:(?:provided|given|source|original) )?"
    r"(?:excerpt|report|(?:news )?article|text|statement|press release|document|passage|source(?: material)?"
    r"|communiqu[eé](?: from the african high[–-]level ministerial consultation)?)"
)
_REPORT_LOCATION = rf"(?:in|from|by) {_REPORT_SOURCE}"
_MISSING_ITEM = (
    r"(?:(?:specific|direct|relevant|objective|requested|available) )*"
    r"(?:information|data(?: or information)?|facts?|details?|mention)"
)
_FLU_PROPORTION = r"(?:(?:the )?proportion of )?flu patients to (?:the )?total (?:number of )?patients"
# Explicit topic phrases keep the absence patterns from swallowing a factual clause.
_REPORT_TOPIC = (
    rf"(?:(?:flu patients or )?{_FLU_PROPORTION}"
    r"|flu patients(?: or (?:influenza|(?:the )?total (?:number of )?patients))?)"
    r"(?: in (?:the )?african region(?: each week)?)?"
    r"|(?:the )?(?:current )?(?:daily )?(?:new york city )?air quality index(?: situation)?(?: in new york city)?"
    r"|(?:the )?(?:(?:requested|required|target|relevant|weekly|historical) )*"
    r"(?:metric|measure|variable|value|indicator|figures|statistics|numbers|results|rate|data|information)"
    r"|(?:this|that|the (?:given|requested|current)) (?:date|day|week|month|period)"
)
_TOPIC_REFERENCE = rf"(?:about|on|of|related to|regarding|for) (?:{_REPORT_TOPIC})"
_MISSING_STATUS = (
    r"(?:(?:is|are|was|were) )?(?:available|provided|reported|mentioned|found|given|included|present)"
    r"|can be extracted|to report"
)
_NO_REPORT_INFO = (
    rf"(?:there (?:is|are|was|were) )?no {_MISSING_ITEM}"
    rf"(?: (?:{_MISSING_STATUS}))?(?: {_REPORT_LOCATION})?"
    rf"(?: {_TOPIC_REFERENCE}(?: (?:{_MISSING_STATUS}))?(?: {_REPORT_LOCATION})?)?"
)
_SOURCE_WITHOUT_INFO = (
    rf"{_REPORT_SOURCE} (?:does not (?:provide|contain|include|give|report|mention|specify) (?:(?:any|the) )?"
    rf"|(?:provides|contains|includes|gives|reports) no ){_MISSING_ITEM}(?: {_TOPIC_REFERENCE})?"
)
_NO_REPORT_FACT = re.compile(
    rf"(?:n/?a|not (?:available|applicable)|unavailable|missing"
    rf"|no report(?: (?:{_MISSING_STATUS}))?(?: {_TOPIC_REFERENCE})?"
    rf"|{_NO_REPORT_INFO}|{_SOURCE_WITHOUT_INFO}"
    rf"|(?:{_REPORT_TOPIC}) (?:is|are|was|were) not (?:{_MISSING_STATUS}) {_REPORT_LOCATION}"
    rf"|since {_SOURCE_WITHOUT_INFO}, {_NO_REPORT_INFO})",
    re.IGNORECASE,
)
_REPORT_MISSING_PREFIX = re.compile(r"^n/?a(?:\s*[:.\-–—]\s*|\s+|(?=\())", re.IGNORECASE)


def is_missing_report_fact(fact) -> bool:
    """Return whether a raw CSV fact is empty or contains only explicit absence markers."""
    if not isinstance(fact, str):
        return bool(pd.isna(fact))
    body = " ".join(fact.split()).rstrip(".!").strip()
    if not body:
        return True
    body = _REPORT_MISSING_PREFIX.sub("", body).strip()
    if body.startswith("(") and body.endswith(")"):
        body = body[1:-1].strip()
    body = body.rstrip(".!").strip()
    if not body:
        return True
    clauses = re.split(r"[.!?;]+\s+", body)
    return all(_NO_REPORT_FACT.fullmatch(clause) is not None for clause in clauses)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 text_len=1, scaler_type='standard',
                 use_all_numeric_features=False, covariate_columns=None, exclude_numeric_features=None,
                 max_text_tokens=256, text_drop_prob=0.0,
                 use_rag_cot=False, rag_topk=3, cot_model=None,
                 cot_max_new_tokens=96, cot_temperature=0.7,
                 cot_cache_size=1024, cot_cache_dir=None, cot_device=None, rag_use_retrieval=True,
                 cot_load_in_8bit=False, cot_load_in_4bit=False, trend_cfg=False,
                 use_two_stage_rag=False, rag_stage1_topk=-1, rag_stage2_topk=-1,
                 two_stage_gate=True, trend_slope_eps=1e-3,
                 aug_noise_std=0.0, aug_time_warp_prob=0.0,
                 aug_segment_scale_std=0.1, adaptive_noise_scale=0.0,
                 text_quality_coverage_mix=0.5,
                 text_recency_tau_days=14.0,
                 text_coverage_kappa=3.0,
                 text_quality_weights=None,
                 text_trust_ret=0.75,
                 text_trust_cot=0.5,
                 text_quality_drop_threshold=0.3,
                 text_quality_mid_threshold=0.6,
                 text_trend_ret_scale=0.5,
                 text_trend_cot_scale=0.3,
                 text_trend_raw_weight=1.0,
                 text_trend_ret_weight=0.35,
                 text_trend_cot_weight=0.15,
                 max_text_events=12, backbone_train_fraction=1.0,
                 allow_countertrend_text=True, compact_text_rendering=False):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.pred_len = size[-1]
        # init
        type_map = {'train': 0, 'valid': 1, 'test': 2, 'correction': 3}
        self.set_type = type_map[flag]
        self.backbone_train_fraction = float(backbone_train_fraction)
        if not 0 < self.backbone_train_fraction <= 1:
            raise ValueError("Backbone training fraction must be in (0, 1]")

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.use_all_numeric_features = bool(use_all_numeric_features)
        self.covariate_columns = list(covariate_columns) if covariate_columns else None
        self.exclude_numeric_features = set(exclude_numeric_features or [])
        self.text_len = text_len
        self.max_text_tokens = max_text_tokens
        self.text_drop_prob = text_drop_prob
        if use_rag_cot or use_two_stage_rag:
            raise ValueError("RAG and CoT have been removed from the experiment")
        self.use_rag_cot = False
        self.rag_topk = rag_topk
        self.cot_model = cot_model
        self.cot_max_new_tokens = cot_max_new_tokens
        self.cot_temperature = cot_temperature
        self.cot_cache_size = cot_cache_size
        self.cot_cache_dir = cot_cache_dir
        self.cot_device = cot_device
        self.cot_load_in_8bit = cot_load_in_8bit
        self.cot_load_in_4bit = cot_load_in_4bit
        self.rag_use_retrieval = rag_use_retrieval
        self.trend_cfg = trend_cfg
        self.use_two_stage_rag = use_two_stage_rag
        self.rag_stage1_topk = rag_stage1_topk
        self.rag_stage2_topk = rag_stage2_topk
        self.two_stage_gate = two_stage_gate
        self.trend_slope_eps = trend_slope_eps
        self.guidance_cache = {}
        self.aug_noise_std = float(aug_noise_std)
        self.aug_time_warp_prob = float(aug_time_warp_prob)
        self.aug_segment_scale_std = float(aug_segment_scale_std)
        self.adaptive_noise_scale = float(adaptive_noise_scale)
        self.text_quality_coverage_mix = float(text_quality_coverage_mix)
        self.text_recency_tau_days = float(max(text_recency_tau_days, 1e-6))
        self.text_coverage_kappa = float(max(text_coverage_kappa, 1e-6))
        source_weights = text_quality_weights if text_quality_weights is not None else [0.5, 0.3, 0.2]
        if len(source_weights) != 3:
            source_weights = [0.5, 0.3, 0.2]
        source_weights = np.asarray(source_weights, dtype=np.float32)
        source_weights = source_weights / max(float(np.sum(source_weights)), 1e-6)
        self.text_quality_weights = source_weights
        self.text_trust_ret = float(np.clip(text_trust_ret, 0.0, 1.0))
        self.text_trust_cot = float(np.clip(text_trust_cot, 0.0, self.text_trust_ret))
        self.text_quality_drop_threshold = float(np.clip(text_quality_drop_threshold, 0.0, 1.0))
        self.text_quality_mid_threshold = float(np.clip(text_quality_mid_threshold, self.text_quality_drop_threshold, 1.0))
        self.text_trend_ret_scale = float(max(text_trend_ret_scale, 0.0))
        self.text_trend_cot_scale = float(max(text_trend_cot_scale, 0.0))
        self.text_trend_raw_weight = float(max(text_trend_raw_weight, 0.0))
        self.text_trend_ret_weight = float(max(text_trend_ret_weight, 0.0))
        self.text_trend_cot_weight = float(max(text_trend_cot_weight, 0.0))
        self.max_text_events = int(max(max_text_events, 4))
        self.allow_countertrend_text = bool(allow_countertrend_text)
        self.compact_text_rendering = bool(compact_text_rendering)

        self.root_path = root_path
        self.data_path = data_path
        self.data_prefix = data_path.split('.')[0]
        
        if scale:
            if scaler_type == 'minmax':
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
            elif scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                scaler_type = 'minmax'
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
        else:
            self.scaler = None
        self.scaler_type = scaler_type
        self.__read_data__()
        self.domain = data_path.split('/')[0]
        from utils.prepare4llm import get_desc

        # Both health datasets describe the same weekly target.
        description_domain = "Health_US" if self.domain == "Health_AFR" else self.domain
        self.desc = get_desc(description_domain, self.seq_len, self.pred_len)
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def _normalize_feature_name(self, name):
        return str(name).strip().lower().replace("_", " ")

    def _is_metadata_like_numeric(self, name):
        normalized = self._normalize_feature_name(name)
        metadata_patterns = (
            "date", "start", "end", "code", "id", "cbsa", "areaofinterest",
            "statisticformat", "validstart", "validend", "mapdate", "defining",
            "category", "region type", "region", "year week", "year_week",
        )
        if normalized == self._normalize_feature_name(self.target):
            return False
        return any(pattern in normalized for pattern in metadata_patterns)

    def _is_calendar_like_numeric(self, name):
        normalized = self._normalize_feature_name(name)
        calendar_tokens = {"year", "week", "month", "quarter"}
        return normalized in calendar_tokens

    def _resolve_numeric_feature_columns(self, df_num):
        numeric_candidates = df_num.select_dtypes(include=[np.number]).columns.tolist()
        numeric_candidates = [col for col in numeric_candidates if col not in self.exclude_numeric_features]
        if self.target not in numeric_candidates:
            numeric_candidates = [self.target] + numeric_candidates
        if self.covariate_columns:
            aux_cols = [
                col for col in self.covariate_columns
                if col in numeric_candidates and col != self.target
            ]
        else:
            aux_cols = []
            for col in numeric_candidates:
                if col == self.target:
                    continue
                if self._is_metadata_like_numeric(col):
                    continue
                if self._is_calendar_like_numeric(col):
                    continue
                aux_cols.append(col)
        feature_cols = [self.target] + aux_cols
        dedup_feature_cols = []
        for col in feature_cols:
            if col not in dedup_feature_cols and col in df_num.columns:
                dedup_feature_cols.append(col)
        feature_cols = dedup_feature_cols or [self.target]
        feature_roles = ["target"] + ["covariate"] * max(len(feature_cols) - 1, 0)
        return feature_cols, feature_roles

    def _impute_numeric_frame(self, df_data, train_end_index):
        observed_mask = (~df_data.isna()).astype(np.float32)
        train_slice = df_data.iloc[:train_end_index].copy()
        train_fill_values = train_slice.mean(axis=0, skipna=True)
        train_fill_values = train_fill_values.fillna(0.0)
        imputed = df_data.copy()
        imputed = imputed.ffill()
        imputed = imputed.fillna(train_fill_values)
        imputed = imputed.fillna(0.0)
        return imputed.astype(np.float32), observed_mask.values.astype(np.float32)

    def _sample_training_windows(self, num_samples):
        total = len(self)
        if total <= 0:
            return np.asarray([], dtype=np.int64)
        sample_count = min(max(int(num_samples), 1), total)
        return np.linspace(0, total - 1, num=sample_count, dtype=np.int64)

    def estimate_horizon_statistics(
        self,
        drop_threshold=0.5,
        zero_threshold=0.1,
        max_lag=None,
        num_samples=128,
    ):
        if self.set_type != 0:
            raise RuntimeError("horizon statistics should be estimated from the training split")

        if len(self) <= 0:
            raise RuntimeError("empty training dataset")

        if max_lag is None:
            max_lag = min(self.seq_len - 1, max(self.pred_len * 2, self.pred_len))
        max_lag = int(max(1, min(max_lag, self.seq_len - 1)))

        feature_acf_sum = None
        feature_acf_count = None
        valid_count = 0
        for index in self._sample_training_windows(num_samples):
            window = np.asarray(self.data_x[index:index + self.seq_len], dtype=np.float64)
            if window.ndim == 1:
                window = window.reshape(-1, 1)
            if window.shape[0] <= 1:
                continue
            if feature_acf_sum is None:
                feature_acf_sum = np.zeros((window.shape[1], max_lag + 1), dtype=np.float64)
                feature_acf_count = np.zeros((window.shape[1],), dtype=np.float64)
            window_valid = False
            for feature_idx in range(window.shape[1]):
                series = window[:, feature_idx].reshape(-1)
                if series.size <= 1 or not np.isfinite(series).all():
                    continue
                series = series - np.mean(series)
                denom = float(np.dot(series, series))
                if denom <= 1e-12:
                    continue
                acf = np.ones(max_lag + 1, dtype=np.float64)
                for lag in range(1, max_lag + 1):
                    acf[lag] = float(np.dot(series[:-lag], series[lag:]) / denom)
                feature_acf_sum[feature_idx] += acf
                feature_acf_count[feature_idx] += 1.0
                window_valid = True
            if window_valid:
                valid_count += 1

        if valid_count <= 0 or feature_acf_sum is None:
            raise RuntimeError("failed to compute stable ACF statistics from training windows")

        safe_count = np.maximum(feature_acf_count[:, None], 1.0)
        per_feature_acf = feature_acf_sum / safe_count
        valid_features = feature_acf_count > 0
        if not np.any(valid_features):
            raise RuntimeError("failed to compute stable feature-wise ACF statistics from training windows")
        per_feature_acf = per_feature_acf[valid_features]
        robust_signed_acf = np.median(per_feature_acf, axis=0)
        robust_positive_acf = np.zeros(max_lag + 1, dtype=np.float64)
        robust_positive_acf[0] = 1.0
        robust_iqr = np.zeros(max_lag + 1, dtype=np.float64)
        for lag in range(1, max_lag + 1):
            positive = np.maximum(per_feature_acf[:, lag], 0.0)
            median = float(np.median(positive))
            q25 = float(np.quantile(positive, 0.25))
            q75 = float(np.quantile(positive, 0.75))
            iqr = max(q75 - q25, 0.0)
            lam = iqr / (abs(median) + iqr + 1e-8)
            robust_positive_acf[lag] = (1.0 - lam) * median + lam * q75
            robust_iqr[lag] = iqr
        avg_acf = robust_signed_acf

        drop_lag = None
        zero_lag = None
        peak_lag = None
        for lag in range(1, max_lag + 1):
            if drop_lag is None and robust_positive_acf[lag] <= float(drop_threshold):
                drop_lag = lag
            if zero_lag is None and abs(robust_signed_acf[lag]) <= float(zero_threshold):
                zero_lag = lag

        local_peaks = []
        for lag in range(2, max_lag):
            if robust_positive_acf[lag] >= robust_positive_acf[lag - 1] and robust_positive_acf[lag] >= robust_positive_acf[lag + 1] and robust_positive_acf[lag] > float(zero_threshold):
                local_peaks.append((float(robust_positive_acf[lag]), int(lag)))
        if local_peaks:
            local_peaks.sort(key=lambda item: (-item[0], item[1]))
            peak_lag = local_peaks[0][1]
        elif max_lag >= 2:
            peak_slice = robust_positive_acf[2:max_lag + 1]
            if peak_slice.size > 0 and float(np.max(peak_slice)) > float(zero_threshold):
                peak_lag = int(np.argmax(peak_slice)) + 2

        abs_signed = np.abs(robust_signed_acf)
        phase_threshold = float(np.median(abs_signed[1:])) if max_lag >= 1 else 0.0
        phase_anchors = []
        for lag in range(2, max_lag):
            if abs_signed[lag] >= abs_signed[lag - 1] and abs_signed[lag] >= abs_signed[lag + 1] and abs_signed[lag] > phase_threshold:
                phase_anchors.append(int(lag))

        return {
            "sample_count": int(valid_count),
            "feature_count": int(per_feature_acf.shape[0]),
            "max_lag": int(max_lag),
            "drop_threshold": float(drop_threshold),
            "zero_threshold": float(zero_threshold),
            "decay_lag": None if drop_lag is None else int(drop_lag),
            "zero_lag": None if zero_lag is None else int(zero_lag),
            "peak_lag": None if peak_lag is None else int(peak_lag),
            "peak_value": None if peak_lag is None else float(robust_positive_acf[peak_lag]),
            "phase_anchors": phase_anchors,
            "acf_head": [float(x) for x in avg_acf[: min(max_lag + 1, 16)]],
            "acf_values": [float(x) for x in avg_acf],
            "per_feature_acf": [[float(x) for x in row] for row in per_feature_acf],
            "robust_acf_values": [float(x) for x in robust_positive_acf],
            "robust_signed_acf_values": [float(x) for x in robust_signed_acf],
            "robust_acf_iqr": [float(x) for x in robust_iqr],
        }

    def _normalize_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.strip()
        if text.upper() == "NA":
            return ""
        return text

    def _tokenize_quality_text(self, text):
        normalized = self._normalize_text(text).lower()
        if not normalized:
            return []
        return re.findall(r"[a-zA-Z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", normalized)

    def _score_text_availability(self, text):
        token_count = len(self._tokenize_quality_text(text))
        if token_count <= 0:
            return 0.0
        return float(np.clip(token_count / 12.0, 0.0, 1.0))

    def _score_text_informativeness(self, text):
        tokens = self._tokenize_quality_text(text)
        if len(tokens) == 0:
            return 0.0
        stopwords = {
            "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "at", "by",
            "with", "from", "is", "are", "was", "were", "be", "been", "this", "that",
            "these", "those", "as", "it", "its", "their", "his", "her", "they", "we",
            "you", "our", "into", "over", "after", "before", "during", "about",
        }
        content_tokens = [token for token in tokens if token not in stopwords]
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        content_ratio = len(content_tokens) / max(len(tokens), 1)
        keyword_set = {
            "increase", "decrease", "rise", "fall", "growth", "decline", "stable",
            "volatility", "volatile", "demand", "supply", "price", "market", "output",
            "yield", "production", "inflation", "trade", "policy", "export", "import",
            "up", "down", "higher", "lower", "sharp", "slight", "strong", "weak",
        }
        keyword_hits = sum(1 for token in tokens if token in keyword_set or token.isdigit())
        keyword_ratio = min(keyword_hits / max(len(tokens), 1) * 3.0, 1.0)
        score = 0.4 * content_ratio + 0.3 * unique_ratio + 0.3 * keyword_ratio
        return float(np.clip(score, 0.0, 1.0))

    def _infer_numeric_trend_fields(self, seq_x):
        arr = np.asarray(seq_x, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        arr = arr.reshape(-1)
        if arr.size < 2:
            return {"direction": "flat", "strength": "moderate", "volatility": "medium"}
        slope = float((arr[-1] - arr[0]) / max(arr.size - 1, 1))
        std = float(np.std(arr))
        mean_abs = float(np.mean(np.abs(arr))) + 1e-6
        if slope > 1e-6:
            direction = "up"
        elif slope < -1e-6:
            direction = "down"
        else:
            direction = "flat"
        norm_slope = abs(slope) / (std + 1e-6)
        if norm_slope < 0.1:
            strength = "weak"
        elif norm_slope < 0.5:
            strength = "moderate"
        else:
            strength = "strong"
        vol_ratio = std / mean_abs
        if vol_ratio < 0.1:
            volatility = "low"
        elif vol_ratio < 0.3:
            volatility = "medium"
        else:
            volatility = "high"
        return {"direction": direction, "strength": strength, "volatility": volatility}

    def _infer_text_trend_fields(self, text):
        normalized = self._normalize_text(text).lower()
        if not normalized:
            return None
        direction = "flat"
        if any(keyword in normalized for keyword in ("increase", "rise", "rising", "upward", "higher", "bull")):
            direction = "up"
        elif any(keyword in normalized for keyword in ("decrease", "decline", "fall", "falling", "downward", "lower", "bear")):
            direction = "down"
        strength = "moderate"
        if any(keyword in normalized for keyword in ("slight", "mild", "small", "weak")):
            strength = "weak"
        elif any(keyword in normalized for keyword in ("sharp", "strong", "steep", "large")):
            strength = "strong"
        volatility = "medium"
        if any(keyword in normalized for keyword in ("stable", "steady", "smooth", "quiet", "low volatility")):
            volatility = "low"
        elif any(keyword in normalized for keyword in ("volatile", "volatility", "turbulent", "noisy", "uncertain")):
            volatility = "high"
        return {"direction": direction, "strength": strength, "volatility": volatility}

    def _score_text_alignment(self, text, seq_x):
        numeric_fields = self._infer_numeric_trend_fields(seq_x)
        text_fields = self._infer_text_trend_fields(text)
        if text_fields is None:
            return 0.0
        trend_match = 1.0 if text_fields["direction"] == numeric_fields["direction"] else 0.0
        if text_fields["direction"] == "flat" or numeric_fields["direction"] == "flat":
            trend_match = 0.5 if text_fields["direction"] != numeric_fields["direction"] else 1.0
        vol_match = 1.0 if text_fields["volatility"] == numeric_fields["volatility"] else 0.0
        if "medium" in (text_fields["volatility"], numeric_fields["volatility"]):
            vol_match = max(vol_match, 0.5)
        strength_match = 1.0 if text_fields["strength"] == numeric_fields["strength"] else 0.0
        if "moderate" in (text_fields["strength"], numeric_fields["strength"]):
            strength_match = max(strength_match, 0.5)
        if self.allow_countertrend_text:
            # Counter-trend text often carries regime-shift/turning information; do not cap it at 0.2.
            has_dir = 1.0 if text_fields["direction"] != "flat" else 0.6
            has_vol = 1.0 if text_fields["volatility"] != "medium" else 0.7
            has_str = 1.0 if text_fields["strength"] != "moderate" else 0.7
            cue_clarity = 0.5 * has_dir + 0.3 * has_vol + 0.2 * has_str
            directional_score = 0.5 * trend_match + 0.3 * vol_match + 0.2 * strength_match
            score = max(directional_score, 0.75 * cue_clarity)
        else:
            score = 0.5 * trend_match + 0.3 * vol_match + 0.2 * strength_match
            if trend_match <= 0.0:
                score = min(score, 0.2)
        return float(np.clip(score, 0.0, 1.0))

    def _get_source_trust(self, source_name):
        if source_name == "raw":
            return 1.0
        if source_name == "ret":
            return self.text_trust_ret
        if source_name == "cot":
            return self.text_trust_cot
        return 0.5

    def _compute_text_quality(self, text, source_name, seq_x):
        availability = self._score_text_availability(text)
        if availability <= 0.0:
            return 0.0
        informativeness = self._score_text_informativeness(text)
        alignment = self._score_text_alignment(text, seq_x)
        trust = self._get_source_trust(source_name)
        quality = availability * informativeness * alignment * trust
        return float(np.clip(quality, 0.0, 1.0))

    def _tokenize_text_simple(self, text):
        normalized = self._normalize_text(text).lower()
        if not normalized:
            return set()
        return set(re.findall(r"[a-z0-9]+", normalized))

    def _text_jaccard_distance(self, text_a, text_b):
        tokens_a = self._tokenize_text_simple(text_a)
        tokens_b = self._tokenize_text_simple(text_b)
        if not tokens_a and not tokens_b:
            return 0.0
        union = len(tokens_a | tokens_b)
        if union <= 0:
            return 0.0
        overlap = len(tokens_a & tokens_b) / float(union)
        return float(np.clip(1.0 - overlap, 0.0, 1.0))

    def _score_event_trigger(self, *texts):
        combined = " ".join(self._normalize_text(text).lower() for text in texts if self._normalize_text(text))
        if not combined:
            return 0.0
        event_keywords = (
            "increase", "rise", "rising", "up", "upward", "higher",
            "decrease", "decline", "drop", "fall", "down", "downward", "lower",
            "surge", "plunge", "jump", "slump", "shock", "risk", "policy",
            "recover", "recovery", "rebound", "slowdown", "acceleration", "volatile",
        )
        match_count = sum(1 for keyword in event_keywords if keyword in combined)
        score = match_count / 4.0
        return float(np.clip(score, 0.0, 1.0))

    def _score_regime_shift(self, seq_x):
        values = np.asarray(seq_x, dtype=np.float32)
        if values.ndim == 2:
            values = values.mean(axis=1)
        if values.size < 4:
            return 0.0
        mid = max(values.shape[0] // 2, 1)
        early = values[:mid]
        late = values[mid:]
        if late.size == 0:
            return 0.0
        early_mean = float(np.mean(early))
        late_mean = float(np.mean(late))
        early_std = float(np.std(early))
        late_std = float(np.std(late))
        scale = max(float(np.std(values)), 1e-6)
        mean_shift = abs(late_mean - early_mean) / scale
        std_shift = abs(late_std - early_std) / max(scale, 1e-6)
        score = 1.0 / (1.0 + np.exp(-(0.8 * mean_shift + 0.4 * std_shift - 1.0)))
        return float(np.clip(score, 0.0, 1.0))

    def _build_event_quality_features(self, text, source_name, seq_x, time_delta_days, raw_reference_text):
        q_src = float(np.clip(self._get_source_trust(source_name), 0.0, 1.0))
        q_time = float(np.exp(-float(max(time_delta_days, 0.0)) / self.text_recency_tau_days))
        q_info = float(np.clip(self._score_text_informativeness(text), 0.0, 1.0))
        if source_name == "raw":
            q_nov = 1.0
        else:
            q_nov = float(np.clip(self._text_jaccard_distance(raw_reference_text, text), 0.0, 1.0))
        q_agree = float(np.clip(self._score_text_alignment(text, seq_x), 0.0, 1.0))
        q_event = float(np.clip(self._score_event_trigger(text), 0.0, 1.0))
        return [
            q_src,
            q_time,
            q_info,
            q_nov,
            q_agree,
            q_event,
        ]

    def _pad_text_events(self, event_entries):
        padded_texts = ["NA"] * self.max_text_events
        padded_source_ids = np.zeros((self.max_text_events,), dtype=np.int64)
        padded_time_deltas = np.zeros((self.max_text_events,), dtype=np.float32)
        padded_quality_feats = np.zeros((self.max_text_events, 6), dtype=np.float32)
        padded_mask = np.zeros((self.max_text_events,), dtype=np.float32)
        for idx, entry in enumerate(event_entries[: self.max_text_events]):
            padded_texts[idx] = entry["text"]
            padded_source_ids[idx] = int(entry["source_id"])
            padded_time_deltas[idx] = float(entry["time_delta"])
            padded_quality_feats[idx] = np.asarray(entry["quality_feats"], dtype=np.float32)
            padded_mask[idx] = 1.0
        return padded_texts, padded_source_ids, padded_time_deltas, padded_quality_feats, padded_mask

    def _build_text_events(self, raw_events, retrieved_records, cot_text, seq_x, forecast_start_date, raw_text):
        source_to_id = {"raw": 0, "ret": 1, "cot": 2}
        forecast_anchor = pd.Timestamp(forecast_start_date)
        raw_entries = []
        for event in raw_events:
            event_end = pd.Timestamp(event.get("end_date", forecast_anchor))
            time_delta = float(max((forecast_anchor - event_end).days, 0))
            text = self._normalize_text(event.get("text", ""))
            if not text:
                continue
            raw_entries.append(
                {
                    "text": text,
                    "source_id": source_to_id["raw"],
                    "time_delta": time_delta,
                    "quality_feats": self._build_event_quality_features(text, "raw", seq_x, time_delta, raw_text),
                }
            )
        raw_entries = sorted(raw_entries, key=lambda item: item["time_delta"])[: self.max_text_events]

        ret_entries = []
        for record in retrieved_records:
            text = self._normalize_text(record.get("fact", ""))
            if not text:
                continue
            record_end = record.get("end_date", forecast_anchor)
            if pd.isna(record_end):
                record_end = forecast_anchor
            time_delta = float(max((forecast_anchor - pd.Timestamp(record_end)).days, 0))
            ret_entries.append(
                {
                    "text": text,
                    "source_id": source_to_id["ret"],
                    "time_delta": time_delta,
                    "quality_feats": self._build_event_quality_features(text, "ret", seq_x, time_delta, raw_text),
                }
            )

        cot_entries = []
        normalized_cot = self._normalize_text(cot_text)
        if normalized_cot:
            cot_entries.append(
                {
                    "text": normalized_cot,
                    "source_id": source_to_id["cot"],
                    "time_delta": 0.0,
                    "quality_feats": self._build_event_quality_features(normalized_cot, "cot", seq_x, 0.0, raw_text),
                }
            )

        reserved_slots = len(ret_entries) + len(cot_entries)
        raw_budget = max(self.max_text_events - reserved_slots, 0)
        selected_entries = raw_entries[:raw_budget] + ret_entries + cot_entries
        selected_entries = selected_entries[: self.max_text_events]
        return self._pad_text_events(selected_entries)

    def _build_text_quality_package(self, raw_text, ret_text, cot_text, seq_x):
        q_raw = self._compute_text_quality(raw_text, "raw", seq_x)
        q_ret = self._compute_text_quality(ret_text, "ret", seq_x)
        q_cot = self._compute_text_quality(cot_text, "cot", seq_x)
        q_all = float(
            self.text_quality_weights[0] * q_raw
            + self.text_quality_weights[1] * q_ret
            + self.text_quality_weights[2] * q_cot
        )
        g_raw = q_raw
        g_ret = min(q_ret, g_raw)
        g_cot = min(q_cot, g_ret)
        if q_all >= self.text_quality_mid_threshold:
            level = 2
        elif q_all >= self.text_quality_drop_threshold:
            level = 1
        else:
            level = 0
        if level < 2:
            g_cot = 0.0
        if level < 1:
            g_ret = 0.0
            g_cot = 0.0
        return {
            "quality_raw": float(np.clip(q_raw, 0.0, 1.0)),
            "quality_ret": float(np.clip(q_ret, 0.0, 1.0)),
            "quality_cot": float(np.clip(q_cot, 0.0, 1.0)),
            "quality_total": float(np.clip(q_all, 0.0, 1.0)),
            "gate_raw": float(np.clip(g_raw, 0.0, 1.0)),
            "gate_ret": float(np.clip(g_ret, 0.0, 1.0)),
            "gate_cot": float(np.clip(g_cot, 0.0, 1.0)),
            "level": int(level),
        }

    def _build_numeric_trend_prior(self, seq_x):
        return trend_fields_to_vector(self._infer_numeric_trend_fields(seq_x))

    def _build_text_trend_components(self, raw_text, ret_text, cot_text, quality_pkg, seq_x):
        source_fields = []
        source_weights = []
        base_prior = self._build_numeric_trend_prior(seq_x)
        source_vectors = {
            "raw": base_prior,
            "ret": base_prior,
            "cot": base_prior,
        }
        raw_score = float(np.clip(quality_pkg["quality_raw"], 0.0, 1.0))
        ret_score = min(float(np.clip(quality_pkg["quality_ret"], 0.0, 1.0)), self.text_trend_ret_scale * raw_score)
        cot_score = min(float(np.clip(quality_pkg["quality_cot"], 0.0, 1.0)), self.text_trend_cot_scale * ret_score)

        for source_name, text_value, evidence_score, source_weight in (
            ("raw", raw_text, raw_score, self.text_trend_raw_weight),
            ("ret", ret_text, ret_score, self.text_trend_ret_weight),
            ("cot", cot_text, cot_score, self.text_trend_cot_weight),
        ):
            if evidence_score <= 0 or source_weight <= 0:
                continue
            fields = self._infer_text_trend_fields(text_value)
            if fields is None:
                continue
            source_fields.append(fields)
            source_weights.append(float(evidence_score * source_weight))
            source_vectors[source_name] = trend_fields_to_vector(fields)
        if len(source_fields) == 0:
            return base_prior, source_vectors
        direction_map = {"down": -1.0, "flat": 0.0, "up": 1.0}
        strength_map = {"weak": 0.5, "moderate": 1.0, "strong": 1.5}
        volatility_map = {"low": 0.0, "medium": 0.5, "high": 1.0}
        total_weight = max(sum(source_weights), 1e-6)
        direction_value = 0.0
        strength_value = 0.0
        volatility_value = 0.0
        for fields, weight in zip(source_fields, source_weights):
            norm_weight = weight / total_weight
            direction_value += norm_weight * direction_map[fields["direction"]]
            strength_value += norm_weight * strength_map[fields["strength"]]
            volatility_value += norm_weight * volatility_map[fields["volatility"]]
        aggregate = np.array([direction_value, strength_value, volatility_value], dtype=np.float32)
        return aggregate, source_vectors

    def _build_text_trend_prior(self, raw_text, ret_text, cot_text, quality_pkg, seq_x):
        aggregate, _ = self._build_text_trend_components(raw_text, ret_text, cot_text, quality_pkg, seq_x)
        return aggregate

    def _build_window_evidence(self, raw_text, ret_text, cot_text, quality_pkg, source_priors, window_meta, seq_x):
        report_count = float(max(window_meta.get("report_count", 0), 0))
        recent_report_count = float(max(window_meta.get("recent_report_count", 0), 0))
        recent_density = recent_report_count / (report_count + self.text_coverage_kappa) if report_count > 0 else 0.0

        recency_days = window_meta.get("recency_days")
        if recency_days is None:
            freshness = 0.0
        else:
            freshness = float(np.exp(-float(max(recency_days, 0.0)) / self.text_recency_tau_days))

        directions = []
        for source_name, quality_key in (("raw", "quality_raw"), ("ret", "quality_ret"), ("cot", "quality_cot")):
            prior = source_priors.get(source_name)
            quality = float(np.clip(quality_pkg.get(quality_key, 0.0), 0.0, 1.0))
            if prior is None or quality <= 0:
                continue
            direction = int(np.sign(float(np.asarray(prior)[0])))
            directions.append(direction)
        if len(directions) <= 1:
            agreement = 1.0 if len(directions) == 1 else 0.0
        else:
            pair_matches = []
            for idx in range(len(directions)):
                for jdx in range(idx + 1, len(directions)):
                    pair_matches.append(1.0 if directions[idx] == directions[jdx] else 0.0)
            agreement = float(np.mean(pair_matches)) if pair_matches else 0.0

        novelty_ret = self._text_jaccard_distance(raw_text, ret_text)
        novelty_cot = self._text_jaccard_distance(raw_text, cot_text)
        novelty = 0.5 * novelty_ret + 0.5 * novelty_cot

        regime_shift = self._score_regime_shift(seq_x)
        event_score = self._score_event_trigger(raw_text, ret_text, cot_text)

        return np.asarray(
            [
                float(np.clip(quality_pkg.get("quality_total", 0.0), 0.0, 1.0)),
                float(np.clip(recent_density, 0.0, 1.0)),
                float(np.clip(freshness, 0.0, 1.0)),
                float(np.clip(novelty, 0.0, 1.0)),
                float(np.clip(agreement, 0.0, 1.0)),
                float(np.clip(regime_shift, 0.0, 1.0)),
                float(np.clip(event_score, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def _apply_lookback_augmentation(self, seq_x):
        augmented = np.array(seq_x, copy=True)
        if augmented.size == 0:
            return augmented.astype(np.float32, copy=False)

        base_std = float(self.aug_noise_std)
        if self.adaptive_noise_scale > 0:
            local_scale = float(np.std(augmented))
            base_std = base_std * (1.0 + self.adaptive_noise_scale * local_scale)
        if base_std > 0:
            noise = np.random.normal(loc=0.0, scale=base_std, size=augmented.shape)
            augmented = augmented + noise.astype(augmented.dtype, copy=False)

        # `aug_time_warp_prob` is kept for backward compatibility, but the augmentation is
        # local amplitude perturbation / segment scaling rather than strict time-axis warping.
        if self.aug_time_warp_prob > 0 and np.random.rand() < self.aug_time_warp_prob:
            length = augmented.shape[0]
            min_seg = min(length, max(2, length // 8))
            max_seg = min(length, max(min_seg, length // 3))
            if max_seg >= min_seg and max_seg > 0:
                seg_len = int(np.random.randint(min_seg, max_seg + 1))
                start = int(np.random.randint(0, length - seg_len + 1))
                scale = float(np.random.normal(loc=1.0, scale=max(self.aug_segment_scale_std, 1e-3)))
                scale = float(np.clip(scale, 0.5, 1.5))
                augmented[start:start + seg_len] = augmented[start:start + seg_len] * scale

        return augmented.astype(np.float32, copy=False)
        

    def __read_data__(self):
        df_num = pd.read_csv(os.path.join(self.root_path, 'numerical', self.data_path))
        df_report = pd.read_csv(os.path.join(self.root_path, 'textual', self.data_prefix + '_report.csv'),
                                dtype={'fact': str})
        df_search = pd.read_csv(os.path.join(self.root_path, 'textual', self.data_prefix + '_search.csv'))

        # Health_AFR's CSV labels its start-date column with a second "date" header.
        if 'start_date' not in df_num and 'date.1' in df_num:
            df_num = df_num.rename(columns={'date.1': 'start_date'})
        df_num = df_num.dropna(axis='index', how='any', subset=['OT'])
        df_report = df_report.loc[~df_report['fact'].map(is_missing_report_fact).astype(bool)]
        df_search = df_search.dropna(axis='index', how='any', subset=['fact'])

        df_num['date'], df_num['start_date'], df_num['end_date'] = pd.to_datetime(df_num['date']), pd.to_datetime(df_num['start_date']), pd.to_datetime(df_num['end_date'])
        df_report['start_date'], df_report['end_date'] = pd.to_datetime(df_report['start_date']), pd.to_datetime(df_report['end_date'])
        df_search['start_date'], df_search['end_date'] = pd.to_datetime(df_search['start_date']), pd.to_datetime(df_search['end_date'])

        df_num = df_num.sort_values('date', ascending=True).reset_index(drop=True)
        df_search = df_search.sort_values('start_date', ascending=True).reset_index(drop=True)
        num_train = int(len(df_num) * 0.7)
        num_test = int(len(df_num) * 0.2)
        num_vali = len(df_num) - num_train - num_test
        backbone_end = int(num_train * self.backbone_train_fraction)
        if self.backbone_train_fraction < 1:
            if backbone_end < self.seq_len + self.pred_len or num_train - backbone_end < self.pred_len:
                raise ValueError("Insufficient rows for backbone training and held-out correction horizons")
            # Prevent a period crossing a split boundary when rows overlap in time.
            for boundary in (backbone_end, num_train, num_train + num_vali):
                if df_num.end_date.iloc[:boundary].max() >= df_num.start_date.iloc[boundary:].min():
                    raise ValueError("Numeric observation periods overlap a correction split boundary")
        elif self.set_type == 3:
            raise ValueError("The correction split requires a reserved training tail")
        border1s = [0, num_train - self.seq_len, len(df_num) - num_test - self.seq_len,
                    backbone_end - self.seq_len]
        border2s = [backbone_end, num_train + num_vali, len(df_num), num_train]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        
        final_end_date = df_num.end_date[border2-1]

        if self.use_all_numeric_features:
            feature_cols, feature_roles = self._resolve_numeric_feature_columns(df_num)
            df_data = df_num[feature_cols]
            self.feature_names = feature_cols
            self.feature_roles = feature_roles
            self.target_index = feature_cols.index(self.target) if self.target in feature_cols else 0
        else:
            df_data = df_num[[self.target]]
            self.feature_names = [self.target]
            self.feature_roles = ["target"]
            self.target_index = 0
        self.covariate_indices = [idx for idx, role in enumerate(self.feature_roles) if role == "covariate"]

        imputed_df_data, observed_mask_all = self._impute_numeric_frame(df_data, border2s[0])

        if self.scale:
            train_data = imputed_df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(imputed_df_data.values).astype(np.float32)
            self.mean_data = self.scaler.mean_
            self.std_data = self.scaler.scale_
        else:
            data = imputed_df_data.values.astype(np.float32)

        df_stamp = df_num[['date']][border1:border2]
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['is_weekend'] = df_stamp.weekday.apply(lambda row: 1 if row >= 5 else 0, 1)
            df_stamp['is_month_end'] = df_stamp.date.apply(lambda row: 1 if row.is_month_end else 0, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
            weekend_flag = (df_stamp.date.dt.weekday >= 5).astype(np.float32).values.reshape(-1, 1)
            month_end_flag = df_stamp.date.dt.is_month_end.astype(np.float32).values.reshape(-1, 1)
            data_stamp = np.concatenate([data_stamp, weekend_flag, month_end_flag], axis=1)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_observed_mask = observed_mask_all[border1:border2].astype(np.float32)
        self.feature_dim = int(self.data_x.shape[1])


        self.data_stamp = data_stamp
        self.num_dates = df_num[['start_date', 'end_date']][border1:border2].reset_index(drop=True)
        report_columns = ['start_date', 'end_date', 'fact']
        self.report_archive = df_report[report_columns].sort_values('start_date', kind='stable')
        self.search_df = df_search[['start_date', 'end_date', 'fact']].loc[
            df_search.end_date <= final_end_date
        ].reset_index(drop=True)

    def _collect_window_reports(self, start_date, end_date, forecast_start=None):
        archive = self.report_archive
        return archive.loc[
            (archive.end_date >= start_date) & self._available_report_mask(archive, end_date, forecast_start)
        ]

    def _truncate_recent_text(self, segments):
        cleaned_segments = [str(segment).strip() for segment in segments if str(segment).strip()]
        if not cleaned_segments:
            return "NA"

        token_budget = max(int(self.max_text_tokens), 1)
        desc = cleaned_segments[0] if cleaned_segments and cleaned_segments[0] == self.desc else None
        desc_tokens = desc.split() if desc else []
        if len(desc_tokens) >= token_budget:
            return " ".join(desc_tokens[:token_budget])

        remaining_budget = token_budget - len(desc_tokens)
        source_segments = cleaned_segments[1:] if desc else cleaned_segments
        selected_recent = []
        used_tokens = 0
        for segment in reversed(source_segments):
            segment_tokens = segment.split()
            if not segment_tokens:
                continue
            if used_tokens + len(segment_tokens) > remaining_budget:
                if not selected_recent and remaining_budget > 0:
                    selected_recent.append(" ".join(segment_tokens[-remaining_budget:]))
                break
            selected_recent.append(segment)
            used_tokens += len(segment_tokens)

        selected_recent.reverse()
        final_segments = []
        if desc:
            final_segments.append(desc)
        final_segments.extend(selected_recent)
        if not final_segments:
            return " ".join(desc_tokens[:token_budget]) if desc_tokens else "NA"
        return " ".join(final_segments)

    def collect_text(self, start_date, end_date, forecast_start=None):
        report = self._collect_window_reports(start_date, end_date, forecast_start)
        return self._render_reports(report, end_date)

    def _render_reports(self, report, end_date):
        def add_datemark(row):
            return row['start_date'].strftime("%Y-%m-%d") + " to " + row['end_date'].strftime("%Y-%m-%d") + ": " + row['fact']
        recent_window_days = max(int(self.pred_len), 7)
        meta = {
            "report_count": int(len(report)),
            "recent_report_count": 0,
            "recency_days": None,
            "raw_events": [],
        }
        if not report.empty:
            report = report.sort_values('end_date', kind='stable')
            latest_end = report['end_date'].iloc[-1]
            meta["recency_days"] = float(max((pd.Timestamp(end_date) - latest_end).days, 0))
            recent_cutoff = pd.Timestamp(end_date) - pd.Timedelta(days=recent_window_days)
            recent_report = report.loc[report['end_date'] >= recent_cutoff]
            meta["recent_report_count"] = int(len(recent_report))
            meta["raw_events"] = [
                {
                    "text": add_datemark(row),
                    "start_date": row["start_date"],
                    "end_date": row["end_date"],
                }
                for _, row in report.iterrows()
            ]
        if report.empty:
            return "NA", 0, meta
        if self.compact_text_rendering:
            # Place newest report bodies first without boilerplate desc so right-truncating tokenizers retain fresh facts.
            bodies = [
                str(row["fact"]).strip()
                for _, row in report.iloc[::-1].iterrows()
                if str(row["fact"]).strip()
            ]
            # Keep prefix within token budget preserving newest facts at the front.
            token_budget = max(int(self.max_text_tokens), 1)
            selected, used = [], 0
            for body in dict.fromkeys(bodies):
                toks = body.split()
                if not toks:
                    continue
                if used + len(toks) > token_budget:
                    if not selected:
                        selected.append(" ".join(toks[:token_budget]))
                    break
                selected.append(body)
                used += len(toks)
            return (" ".join(selected) if selected else "NA"), 1, meta
        segments = [self.desc, *(event["text"] for event in meta["raw_events"])]
        return self._truncate_recent_text(dict.fromkeys(segments)), 1, meta
    
    def _replay_report_dates(self, index):
        history_stop = index + self.seq_len
        dates = self.num_dates
        text_start = dates.start_date.iloc[max(history_stop - self.text_len, 0)]
        history_end = dates.end_date.iloc[history_stop - 1]
        forecast_start = dates.start_date.iloc[history_stop]
        return text_start, history_end, forecast_start

    def _available_report_mask(self, reports, history_end, forecast_start):
        available = (
            (reports.start_date <= reports.end_date)
            & (reports.end_date <= history_end)
        )
        if forecast_start is not None:
            available &= reports.end_date < forecast_start
        return available

    def replay_report_sets(self, index):
        """Pick reports using period-end as the availability proxy in Time-MMD."""
        text_start, history_end, forecast_start = self._replay_report_dates(index)
        archive = self.report_archive
        eligible = archive.loc[self._available_report_mask(archive, history_end, forecast_start)]
        original = eligible.loc[eligible.end_date >= text_start]
        stale = eligible.loc[
            (eligible.end_date < text_start) & ~eligible.fact.isin(original.fact)
        ].sort_values('end_date', kind='stable').tail(len(original))
        return {
            'original': original,
            'stale': stale,
            'no_text': eligible.iloc[:0],
        }

    def __getitem__(self, index):
        return self._build_window(index)

    def replay_window(self, index, reports):
        """Rebuild every text feature from the selected records for this window."""
        _, history_end, forecast_start = self._replay_report_dates(index)
        if not self._available_report_mask(reports, history_end, forecast_start).all():
            raise ValueError(f"Replay window {index} contains a report outside the forecast cutoff")
        reports = reports.loc[~reports['fact'].map(is_missing_report_fact).astype(bool)]
        return self._build_window(index, reports=reports)

    def _build_window(self, index, reports=None):
        s_begin = index
        s_end = s_begin + self.seq_len

        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end, :]
        seq_x_observed_mask = self.data_observed_mask[s_begin:s_end, :]
        if reports is None and self.set_type == 0 and (self.aug_noise_std > 0 or self.aug_time_warp_prob > 0):
            seq_x = self._apply_lookback_augmentation(seq_x)
        seq_y = self.data_y[r_begin:r_end, :]
    
        seq_x_stamp = self.data_stamp[s_begin:s_end]
        seq_y_stamp = self.data_stamp[r_begin:r_end]

        text_start, history_end, forecast_start = self._replay_report_dates(index)

        if reports is None:
            reports = self._collect_window_reports(text_start, history_end, forecast_start)
            if (self.text_drop_prob > 0) and (np.random.rand() < self.text_drop_prob):
                reports = reports.iloc[:0]
        raw_text, txt_mark, text_meta = self._render_reports(reports, history_end)
        composed_text = raw_text
        rag_retrieved, cot_text = '', ''
        retrieved_records = []

        trend_prior_num = self._build_numeric_trend_prior(seq_x)
        quality_pkg = self._build_text_quality_package(raw_text, rag_retrieved, cot_text, seq_x)
        trend_prior_text, source_priors = self._build_text_trend_components(
            raw_text,
            rag_retrieved,
            cot_text,
            quality_pkg,
            seq_x,
        )
        text_evidence_vec = self._build_window_evidence(
            raw_text,
            rag_retrieved,
            cot_text,
            quality_pkg,
            source_priors,
            text_meta,
            seq_x,
        )
        text_event_texts, text_event_source_ids, text_event_time_deltas, text_event_quality_feats, text_event_mask = self._build_text_events(
            raw_events=text_meta.get("raw_events", []),
            retrieved_records=retrieved_records,
            cot_text=cot_text,
            seq_x=seq_x,
            forecast_start_date=forecast_start,
            raw_text=raw_text,
        )

        observed_data = np.concatenate([seq_x, seq_y], axis=0)
        if observed_data.shape[1] > 1:
            aux_feature_mask = np.ones((observed_data.shape[1],), dtype=bool)
            aux_feature_mask[self.target_index] = False
            observed_data[self.seq_len:, aux_feature_mask] = 0.0
        timesteps = np.concatenate([seq_x_stamp, seq_y_stamp], axis=0)
        future_observed_mask = np.zeros_like(seq_y, dtype=np.float32)
        future_observed_mask[:, self.target_index] = 1.0
        observed_mask = np.concatenate([seq_x_observed_mask.astype(np.float32), future_observed_mask], axis=0)
        gt_mask = np.concatenate([seq_x_observed_mask.astype(np.float32), np.zeros_like(future_observed_mask, dtype=np.float32)], axis=0)

        s = {
            'observed_data': observed_data,
            'observed_mask': observed_mask,
            'gt_mask': gt_mask,
            'timepoints': np.arange(self.seq_len + self.pred_len).astype(np.float32), 
            'feature_id': np.arange(seq_x.shape[1]).astype(np.float32),
            'timesteps': timesteps,
            'texts': composed_text,
            'text_composed': composed_text,
            'text_raw': raw_text,
            'text_ret': rag_retrieved,
            'text_cot': cot_text,
            'text_event_texts': text_event_texts,
            'text_event_source_ids': text_event_source_ids,
            'text_event_time_deltas': text_event_time_deltas,
            'text_event_quality_feats': text_event_quality_feats,
            'text_event_mask': text_event_mask,
            'text_mark': txt_mark,
            'cot_text': cot_text,
            'retrieved_text': rag_retrieved,
            'trend_prior': trend_prior_num,
            'trend_prior_num': trend_prior_num,
            'trend_prior_text': trend_prior_text,
            'text_evidence_vec': text_evidence_vec,
            'text_quality_raw': np.asarray(quality_pkg["quality_raw"], dtype=np.float32),
            'text_quality_ret': np.asarray(quality_pkg["quality_ret"], dtype=np.float32),
            'text_quality_cot': np.asarray(quality_pkg["quality_cot"], dtype=np.float32),
            'text_quality_total': np.asarray(quality_pkg["quality_total"], dtype=np.float32),
            'text_ret_mark': np.asarray(float(len(self._normalize_text(rag_retrieved)) > 0), dtype=np.float32),
            'text_cot_mark': np.asarray(float(len(self._normalize_text(cot_text)) > 0), dtype=np.float32),
            'target_feature_index': np.asarray(self.target_index, dtype=np.int64),
            'domain_text_coverage': np.asarray(
                min(text_meta["report_count"] / max(min(s_end, self.text_len), 1), 1.0),
                dtype=np.float32,
            ),
        }

        return s

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv', target='OT',
                 scale=True, timeenc=0, freq='h', text_len=None,
                 scaler_type='minmax'):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.pred_len = size[-1]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        if scale:
            if scaler_type == 'minmax':
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
            elif scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                scaler_type = 'minmax'
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
        else:
            self.scaler = None
        self.scaler_type = scaler_type

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values).astype(np.float32)
        else:
            data = df_data.values.astype(np.float32)

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv', target='OT',
                 scale=True, timeenc=0, freq='t', text_len=None,
                 scaler_type='minmax'):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.pred_len = size[-1]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        if scale:
            if scaler_type == 'minmax':
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
            elif scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                scaler_type = 'minmax'
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
        else:
            self.scaler = None
        self.scaler_type = scaler_type
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values).astype(np.float32)
        else:
            data = df_data.values.astype(np.float32)

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        observed_data = np.concatenate(seq_x, seq_y, axis=0)
        timesteps = np.concatenate(seq_x_mark, seq_y_mark, axis=0)
        observed_mask = np.ones_like(observed_data)
        gt_mask = np.concatenate(np.ones_like(seq_x), np.zeros_like(seq_y), axis=0)

        s = {
            'observed_data': observed_data,
            'observed_mask': observed_mask,
            'gt_mask': gt_mask,
            'timepoints': np.arange(self.seq_len + self.pred_len) * 1.0, 
            'feature_id': np.arange(self.seq_x.shape[1]) * 1.0,
            'timesteps': timesteps

        }

        return s

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
