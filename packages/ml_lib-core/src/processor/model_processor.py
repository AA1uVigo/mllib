from abc import ABC, abstractmethod
from pandas import DataFrame
from typing import Dict, Type, Any, ClassVar

import pandas as pd
import numpy as np

from .processor_base import ElementalProcessor
from ..config import ModelConfig, MODEL_REGISTRY
from ..models import BasePredictor, LinearRegressionPredictor, LinearClassificationPredictor

class BaseFitter(ElementalProcessor, ABC):
    name: ClassVar[Type]
    predictor: ClassVar[Type[BasePredictor]]

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def fit(self, data: DataFrame) -> BasePredictor:
        raise NotImplementedError("The fit method must be implemented in the subclass.")

    def get_predictor_from_recover_file(self, var_dict: Dict[str, Any]) -> BasePredictor:
        return self.predictor(self.config, *var_dict.values())
    
    def step(self, data: DataFrame) -> BasePredictor:
        return self.fit(data)


@MODEL_REGISTRY.register()
class LinearRegressionFitter(BaseFitter):
    name = "linear_regression"
    predictor = LinearRegressionPredictor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def fit(self, data: DataFrame) -> BasePredictor:
        x = data[self.config.input_variables].to_numpy()
        y = data[self.config.pred_variables].to_numpy()

        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        weights, _, _, _ = np.linalg.lstsq(x_bias, y)
        args = {"weights" : weights}

        return self.predictor(self.config, args)

@MODEL_REGISTRY.register()
class LinearClassificationFitter(BaseFitter):
    name = "linear_classification"
    predictor = LinearClassificationPredictor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def fit(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        y = pd.get_dummies(data[self.config.pred_variables], dtype=int, prefix=self.config.pred_variables).to_numpy() * 2 - 1

        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        weights, _, _, _ = np.linalg.lstsq(x_bias, y)
        class_names = {var : data[var].unique() for var in self.config.pred_variables}
        args = {
            "weights" : weights,
            "class_names": class_names
        }

        return self.predictor(self.config, args)

