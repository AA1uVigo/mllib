from typing import Tuple, Dict 
from pandas import DataFrame

from ..processor import BaseSplitter
from ..config import SplitConfig, SPLITTER_REGISTRY

@SPLITTER_REGISTRY.register()
class RandomSplitter(BaseSplitter):
    name = "random"
    def __init__(self, split_config: SplitConfig) -> None:
        super().__init__(split_config)

    def split(self, data: DataFrame) -> Tuple[Tuple[DataFrame, Dict[DataFrame]], Tuple[DataFrame, Dict[DataFrame]]]:
        dev_fraction = self.config.dev_split_fraction
        dev_data = data.sample(frac=dev_fraction, random_state=42)
        tst_data = data.drop(dev_data.index)

        dev_subsplits_data = self._generate_subsplits(dev_data, self.config.dev_subsplits)
        tst_subsplits_data = self._generate_subsplits(tst_data, self.config.tst_subsplits)

        return (dev_data, dev_subsplits_data), (tst_data, tst_subsplits_data)

    def _generate_subsplits(self, data: DataFrame, subsplits: Dict[float]) -> Dict[DataFrame]:
        aux_data = data.copy()
        acc = 1
        subsplits_data = {}
        for name, subsplit_fraction in subsplits.items():
            subsplits_data[name] = aux_data.sample(frac=subsplit_fraction/acc)
            acc -= subsplit_fraction
            aux_data = aux_data.drop(subsplits_data[name].index)
        return subsplits_data