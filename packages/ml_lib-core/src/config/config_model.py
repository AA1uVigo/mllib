from dataclasses import dataclass
from typing import Any, Dict, List, ClassVar

from .config_schema import BaseConfig, Source
from ..registry import Registry, InstanceGenerator

MODEL_REGISTRY = Registry("models")
InstanceGenerator().add_registry(MODEL_REGISTRY)

@dataclass
class ModelConfig(BaseConfig):
    model_params: Dict[str, Any]
    input_variables: List[str]
    pred_variables: List[str]
    fit_sets: List[str]
    family_name: ClassVar[str] = "models"

@dataclass
class SourceModel(Source):
    pass