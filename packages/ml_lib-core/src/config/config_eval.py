from dataclasses import dataclass
from typing import ClassVar

from .config_schema import BaseConfig, SourceData

@dataclass
class EvalConfig(BaseConfig):
    source : SourceData
    name : ClassVar[str] = "model_eval"
    family_name : ClassVar[str] = "general"
