from abc import abstractmethod
from typing import Dict, Tuple
from pandas import DataFrame

import pandas as pd
import numpy as np

from .processor_base import ElementalProcessor
from ..config import ModelConfig, MODEL_REGISTRY
from ..data import DatasetStructure
from ..models import BasePredictor, LinearRegressionPredictor, LinearClassificationPredictor

class BaseFitter(ElementalProcessor):
    def __init__(self, config: ModelConfig, dataset_structure: DatasetStructure) -> None:
        self.config = config
        self.dataset_structure = dataset_structure

    @abstractmethod
    def fit(self, data: DataFrame) -> BasePredictor:
        raise NotImplementedError("The fit method must be implemented in the subclass.")
    
    def step(self, data: Tuple[Tuple[DataFrame, Dict[DataFrame]], Tuple[DataFrame, Dict[DataFrame]]]) -> BasePredictor:
        input_dataset = pd.concat([data[0][1][subsplit] for subsplit in self.config.fit_sets])

        return self.fit(input_dataset)

@MODEL_REGISTRY.register
class LinearRegressionFitter(BaseFitter):
    name = "linear_regression"

    def __init__(self, config: ModelConfig, dataset_structure: DatasetStructure) -> None:
        super().__init__(config, dataset_structure)

    def fit(self, data: DataFrame) -> BasePredictor:
        x = data[self.config.input_variables].to_numpy()
        y = data[self.config.pred_variables].to_numpy().T

        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        weights, _, _, _ = np.linalg.lstsq(x_bias, y)

        return LinearRegressionPredictor(self.config, weights)

@MODEL_REGISTRY.register
class LinearClassificationFitter(BaseFitter):
    name = "linear_classification"

    def __init__(self, config: ModelConfig, dataset_structure: DatasetStructure) -> None:
        super().__init__(config, dataset_structure)

    def fit(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        y = pd.get_dummies(data[self.config.pred_variables], dtype=int, prefix=self.config.pred_variables).to_numpy().T * 2 - 1

        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        weights, _, _, _ = np.linalg.lstsq(x_bias, y)
        class_names = {var : data[var].unique() for var in self.config.pred_variables}

        return LinearClassificationPredictor(self.config, weights, class_names)
