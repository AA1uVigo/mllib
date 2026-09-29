
from dataclasses import dataclass
from typing import Tuple, List, ClassVar

from .config_schema import BaseConfig, Source


@dataclass
class InputConfig(BaseConfig):
    source_data: Source
    name: ClassVar[str] = "input_config"
    family_name: ClassVar[str] = "input_config"

@dataclass
class StepConfig:
    name: str
    process_config: BaseConfig
    discard_after: bool = True

@dataclass
class ProcessConfig:
    name: str
    description: str
    source_data: List[Source]
    objectives_config: List[Tuple[StepConfig, StepConfig]]