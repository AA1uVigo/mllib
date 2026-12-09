from typing import Dict, List
from dataclasses import dataclass, field

from .dataset_structure import DatasetStructure

@dataclass
class MetadataStructure:
    name       : str
    description: str
    source     : str
    config_file: str
    structure  : DatasetStructure
    dev_subsplit_fraction: float
    dev_subsplits: Dict[str, float]
    tst_subsplits: Dict[str, float]
    transforms : Dict[str, List[str]]
    predictions: Dict[str, List[str]]
    variables  : Dict[str, str]
    labels     : List[str]
    features   : List[str]
    fitted_models: List[str] = field(default_factory=list)
    last_update: str = "Not created yet"

#    def __post_init__(self) -> None:
#        self.features = [var for var in self.variables if var not in self.labels]