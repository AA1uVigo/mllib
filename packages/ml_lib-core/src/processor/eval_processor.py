import pandas as pd

from abc import ABC, abstractmethod
from pandas import DataFrame

from .processor_base import ElementalProcessor

from ..registry import GENERAL_REGISTRY
from ..config import EvalConfig
from .model_processor import BasePredictor

@GENERAL_REGISTRY.register()
class ModelEvaluator(ElementalProcessor):
    name = "model_eval"

    def __init__(self, config: EvalConfig) -> None:
        super().__init__(config)
        with open(config.source.path, "r") as file:
            self.data = pd.read_csv(file)

    def step(self, predictor: BasePredictor):
        return predictor.predict(self.data)

class BaseMetricEvaluator(ElementalProcessor, ABC):

    def __init__(self, config: EvalConfig) -> None:
        super().__init__(config)

    @abstractmethod
    def measure_metric(self, data: DataFrame) -> float:
        raise NotImplementedError("The measure_metric method must be implemented in the subclass.")

    def step(self, data: DataFrame) -> float:
        return self.measure_metric(data)