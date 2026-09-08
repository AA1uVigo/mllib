from pandas import DataFrame
from abc import ABC, abstractmethod
from typing import Callable

from ..config import ModelConfig
from ..data import DatasetStructure


class BasePredictor(ABC):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def predict(self, X: DataFrame) -> DataFrame:
        raise NotImplementedError("The predict method must be implemented in the subclass.")
