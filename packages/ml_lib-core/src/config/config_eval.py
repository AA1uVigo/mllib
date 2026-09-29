from dataclasses import dataclass

from .config_schema import BaseConfig, SourceData

@dataclass
class EvalConfig(BaseConfig):
    source : SourceData
    name = "model_eval"
    family_name = "general"
