"""Auditable syntax for optional target-specific segment control."""
import re

import numpy as np
from torch.utils.data import Dataset


CLAUSE = re.compile(r"Target: (.+); steps ([1-9]\d*)-([1-9]\d*); trend: (increase|decrease)\.", re.I)


def segment_ranges(ends):
    return tuple(zip((1, *(end + 1 for end in ends[:-1])), ends, strict=True))


def directions(text, target, ends):
    """Reject malformed, foreign, duplicate, overlapping or unsupported commands."""
    expected = segment_ranges(ends)
    controls = [0] * len(expected)
    for line in str(text).splitlines():
        if not line.strip():
            continue
        m = CLAUSE.fullmatch(line.strip())
        if m is None or m[1].strip().casefold() != target.casefold():
            return [0] * len(expected)
        limits = int(m[2]), int(m[3])
        if limits not in expected or controls[expected.index(limits)]:
            return [0] * len(expected)
        controls[expected.index(limits)] = 1 if m[4].lower() == "increase" else -1
    return controls


def describe(target, ends, signs):
    return "\n".join(
        f"Target: {target}; steps {first}-{last}; trend: {'increase' if sign > 0 else 'decrease'}."
        for (first, last), sign in zip(segment_ranges(ends), signs, strict=True) if sign
    )


def observed_directions(item, lookback, ends):
    index = int(item["target_feature_index"])
    values = np.asarray(item["observed_data"])[lookback:, index]
    mask = np.asarray(item["observed_mask"])[lookback:, index]
    return [int(np.sign(values[last - 1] - values[first - 1])) if mask[first - 1] and mask[last - 1] else 0
            for first, last in segment_ranges(ends)]


class SegmentTextDataset(Dataset):
    """Build controlled training text from labels or apply a supplied inference command."""

    def __init__(self, dataset, target, lookback, ends, *, build_templates=False, command=None):
        self.dataset = dataset
        self.target = target
        self.lookback = lookback
        self.ends = ends
        self.build_templates = build_templates
        self.command = command

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, index):
        item = self.dataset[index]
        command = self.command
        if self.build_templates:
            signs = observed_directions(item, self.lookback, self.ends)
            # Cycle through unconditional, first only, second only and both.
            signs = [sign if (index % 4) & (1 << i) else 0 for i, sign in enumerate(signs)]
            command = describe(self.target, self.ends, signs)
        if command is None:
            return item
        return {**item, "texts": command, "text_mark": np.float32(bool(command))}
