from typing import Dict, List
from dataclasses import dataclass, field

from .dataset_structure import DatasetStructure

@dataclass
class MetadataStructure:
    name       : str
    description: str
    source     : str
    structure  : DatasetStructure
    last_update: str
    variables  : Dict[str, str]
    labels     : List[str]
    features   : List[str] = field(init=False)

    def __post_init__(self) -> None:
        self.features = [var for var in self.variables if var not in self.labels]