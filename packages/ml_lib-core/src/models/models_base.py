from pandas import DataFrame
from typing import Dict, Any

import numpy as np
import pandas as pd

from ..config import ModelConfig, MODEL_REGISTRY
from ..processor import BasePredictor, BaseFitter

class LinearRegressionPredictor(BasePredictor):
    def __init__(self, config: ModelConfig, args_dict: Dict[str, Any]) -> None:
        super().__init__(config, args_dict)
        self._weights = args_dict["weights"]

    def predict(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        column_names = [name + "_prediction" for name in self.config.pred_variables]
        prediction = DataFrame(x_bias @ self._weights, columns=column_names)

        return pd.concat([data, prediction], axis=1)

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


class LinearClassificationPredictor(BasePredictor):
    def __init__(self, config: ModelConfig, args_dict: Dict[str, Any]) -> None:
        super().__init__(config, args_dict)
        self._weights = args_dict["weights"]
        self._class_names = args_dict["class_names"]

    def predict(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        column_names_one_hot = [name + "_prediction" for names in self._class_names.values() for name in names]
        prediction_one_hot = DataFrame(x_bias @ self._weights, columns=column_names_one_hot)

        prediction_dict = {}

        for label, class_names in self._class_names.items():
            aux_class_names = [name + "_prediction" for name in class_names]
            prediction_array = prediction_one_hot[aux_class_names].to_numpy()
            prediction_dict[label + "_prediction"] = np.array(class_names)[np.argmax(prediction_array, axis=1).T].tolist()

        prediction_class_name = DataFrame(prediction_dict)
       
        return pd.concat([data, prediction_one_hot, prediction_class_name], axis=1)

@MODEL_REGISTRY.register()
class LinearClassificationFitter(BaseFitter):
    name = "linear_classification"
    predictor = LinearClassificationPredictor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def fit(self, data: DataFrame) -> DataFrame:
        x = data[self.config.input_variables].to_numpy()
        class_names = {var : data[var].unique() for var in self.config.pred_variables}
        y_df = pd.DataFrame({
            var: pd.Categorical(data[var], categories=class_names[var])
            for var in self.config.pred_variables
        })
        y = pd.get_dummies(y_df, dtype=int, prefix=self.config.pred_variables).to_numpy() * 2 - 1
        x_bias = np.hstack((np.ones((x.shape[0], 1)), x))

        weights, _, _, _ = np.linalg.lstsq(x_bias, y)
        args = {
            "weights" : weights,
            "class_names": class_names
        }

        return self.predictor(self.config, args)