from pandas import DataFrame
from abc import ABC, abstractmethod
from typing import Callable
from numpy.typing import NDArray

import numpy as np
import pandas as pd

from ..config import ModelConfig
from ..data import DatasetStructure


class BasePredictor(ABC):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def predict(self, data: DataFrame) -> DataFrame:
        raise NotImplementedError("The predict method must be implemented in the subclass.")

class LinearRegressionPredictor(BasePredictor):
    def __inti__(self, config: ModelConfig, weights: NDArray[np.floating]) -> None:
        super().__init__(config)
        self.weights = weights

    def predict(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        column_names = [name + "_prediction" for name in self.config.pred_variables]
        prediction = DataFrame(x_bias @ self.weights, columns=column_names)

        return pd.concat([data, prediction])