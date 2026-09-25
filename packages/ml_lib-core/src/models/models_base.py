from pandas import DataFrame
from abc import ABC, abstractmethod
from typing import Dict, List
from numpy.typing import NDArray

import numpy as np
import pandas as pd

from ..config import ModelConfig

class BasePredictor(ABC):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def predict(self, data: DataFrame) -> DataFrame:
        raise NotImplementedError("The predict method must be implemented in the subclass.")

class LinearRegressionPredictor(BasePredictor):
    def __init__(self, config: ModelConfig, weights: NDArray[np.floating]) -> None:
        super().__init__(config)
        self.weights = weights

    def predict(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        column_names = [name + "_prediction" for name in self.config.pred_variables]
        prediction = DataFrame(x_bias @ self.weights, columns=column_names)

        return pd.concat([data, prediction], axis=1)

class LinearClassificationPredictor(BasePredictor):
    def __init__(self, config: ModelConfig, weights: NDArray[np.floating], class_names: Dict[str, List[str]]) -> None:
        super().__init__(config)
        self.weights = weights
        self.class_names = class_names

    def predict(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        column_names_one_hot = [name + "_prediction" for names in self.class_names.values() for name in names]
        prediction_one_hot = DataFrame(x_bias @ self.weights, columns=column_names_one_hot)

        prediction_dict = {}

        for label, class_names in self.class_names.items():
            prediction_array = prediction_one_hot[class_names].to_numpy()
            prediction_dict[label + "_prediction"] = np.array(class_names)[np.argmax(prediction_array, axis=1).T].to_list()

        prediction_class_name = DataFrame(prediction_dict)
       
        return pd.concat([data, prediction_one_hot, prediction_class_name], axis=1)