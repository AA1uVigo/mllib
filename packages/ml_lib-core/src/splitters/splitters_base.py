from typing import Tuple, Dict
from pandas import DataFrame

import numpy as np

from ..processor import BaseSplitter
from ..config import SplitConfig, SPLITTER_REGISTRY

@SPLITTER_REGISTRY.register()
class RandomSplitter(BaseSplitter):
    name = "random"
    def __init__(self, split_config: SplitConfig) -> None:
        super().__init__(split_config)

    def split(self, data: DataFrame) -> Tuple[Tuple[DataFrame, Dict[str, DataFrame]], Tuple[DataFrame, Dict[str, DataFrame]]]:
        dev_fraction = self.config.dev_split_fraction
        dev_data = data.sample(frac=dev_fraction, random_state=42)
        tst_data = data.drop(dev_data.index)

        dev_subsplits_data = self._generate_subsplits(dev_data, self.config.dev_subsplits)
        tst_subsplits_data = self._generate_subsplits(tst_data, self.config.tst_subsplits)

        return (dev_data, dev_subsplits_data), (tst_data, tst_subsplits_data)

    def _generate_subsplits(self, data: DataFrame, subsplits: Dict[str, float]) -> Dict[str, DataFrame]:
        names = list(subsplits)
        fracs = np.array([subsplits[name] for name in names], dtype=float)
        total = fracs.sum()
        if (fracs < 0).any() or total > 1 + 1e-9:
            raise ValueError(f"Subsplit fractions must be >= 0 and sum <= 1, got {subsplits}")

        n = len(data)
        exact = fracs * n
        counts = np.floor(exact).astype(int)
        remaining = min(round(total * n), n) - counts.sum()
        order = np.argsort(-(exact - counts), kind="stable")
        counts[order[:remaining]] += 1

        shuffled = data.sample(frac=1, random_state=42)
        ends = np.cumsum(counts)
        starts = ends - counts
        return {name: shuffled.iloc[start:end] for name, start, end in zip(names, starts, ends)}