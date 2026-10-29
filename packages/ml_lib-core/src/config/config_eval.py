from dataclasses import dataclass
from typing import ClassVar 

from .config_schema import BaseConfig, SourceData

from ..registry import Registry, InstanceGenerator

METRIC_REGISTRY = Registry("metrics")
InstanceGenerator().add_registry(METRIC_REGISTRY)

@dataclass
class EvalConfig(BaseConfig):
    source : SourceData
    name : ClassVar[str] = "model_eval"
    family_name : ClassVar[str] = "general"

@dataclass
class MetricConfig(BaseConfig):
    eval_variable : str
    family_name : ClassVar[str] = "metrics"