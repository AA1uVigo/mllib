from abc import abstractmethod

from typing import Tuple, List, Dict

from pandas import DataFrame

from ..config import SplitConfig, SPLITTER_REGISTRY
from ..processor import ElementalProcessor

class BaseSplitter(ElementalProcessor):
    def __init__(self, config: SplitConfig) -> None:
        super().__init__(config)

    @abstractmethod
    def split(self, data: DataFrame) -> Tuple[Tuple[DataFrame, List[DataFrame]], Tuple[DataFrame, List[DataFrame]]]:
        pass

    @abstractmethod
    def _generate_subsplits(self, data: DataFrame, subsplits: Dict[str, float]) -> Dict[str, DataFrame]:
        pass

    def step(self, data: DataFrame) -> Tuple[Tuple[DataFrame, Dict[str, DataFrame]], Tuple[DataFrame, Dict[str, DataFrame]]]:
        return self.split(data)