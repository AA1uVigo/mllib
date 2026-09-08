from dataclasses import dataclass
from typing import Any, Dict, List, ClassVar

from .config_schema import BaseConfig
from ..registry import Registry, InstanceGenerator

MODEL_REGISTRY = Registry("models")
InstanceGenerator().add_registry(MODEL_REGISTRY)

@dataclass
class ModelConfig(BaseConfig):
    model_type: str
    model_params: Dict[str, Any]
    input_variables: List[str]
    pred_variables: List[str]
    fit_sets: List[str]
    family_name: ClassVar[str] = "models"