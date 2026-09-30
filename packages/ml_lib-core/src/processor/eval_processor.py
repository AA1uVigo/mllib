import pandas as pd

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