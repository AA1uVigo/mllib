from abc import abstractmethod
from typing import Dict, Tuple
from pandas import DataFrame

import pandas as pd
import numpy as np

from .processor_base import ElementalProcessor
from ..config import ModelConfig
from ..data import DatasetStructure
from ..models import BasePredictor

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
