from abc import ABC, abstractmethod
from pandas import DataFrame
from typing import Dict, Type, Any, ClassVar

from .processor_base import ElementalProcessor
from ..config import ModelConfig

class BasePredictor(ABC):
    def __init__(self, config: ModelConfig, args_dict: Dict[str, Any]) -> None:
        self.config = config
        self.args_dict = args_dict

    @abstractmethod
    def predict(self, data: DataFrame) -> DataFrame:
        raise NotImplementedError("The predict method must be implemented in the subclass.")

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