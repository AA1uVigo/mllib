from pandas import DataFrame

import numpy as np
import pandas as pd

from ..config import MetricConfig, METRIC_REGISTRY
from ..processor import BaseMetricEvaluator

@METRIC_REGISTRY.register()
class AccuracyEvaluator(BaseMetricEvaluator):
    name = "accuracy"

    def __init__(self, config: MetricConfig) -> None:
        super().__init__(config)

    def measure_metric(self, data: DataFrame) -> float:
        var = self.config.eval_variable
        y_true = data[var].to_numpy()
        y_pred = data[var + "_prediction"].to_numpy()

        return np.mean(y_true == y_pred)