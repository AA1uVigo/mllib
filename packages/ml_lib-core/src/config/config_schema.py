from dataclasses import dataclass
from typing import List, Dict

@dataclass
class Source:
    path: str
    name: str
    description: str

@dataclass
class SourceData(Source):
    data_types: Dict[str, str]
    labels: List[str]
    features: List[str]

@dataclass
class BaseConfig:
    family_name: str
    name: str | None = None
