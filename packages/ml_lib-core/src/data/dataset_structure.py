import os

from dataclasses import dataclass, field
from typing import Dict

@dataclass
class DatasetStructure:
    root_dir         : str
    original_data    : str | None = None
    dev_split        : str | None = None
    tst_split        : str | None = None
    dev_subsplit     : str | None = None
    tst_subsplit     : str | None = None
    metadata         : str | None = None
    fitted_models    : str | None = None
    metrics          : str | None = None
    dev_subsplit_list: Dict[str, str] = field(default_factory=dict)
    tst_subsplit_list: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.original_data = os.path.join(self.root_dir, "original") if self.original_data is None else self.original_data
        self.dev_split     = os.path.join(self.root_dir, "dev_split") if self.dev_split is None else self.dev_split
        self.tst_split     = os.path.join(self.root_dir, "tst_split") if self.tst_split is None else self.tst_split
        self.dev_subsplit  = os.path.join(self.dev_split, "subsplits") if self.dev_subsplit is None else self.dev_subsplit
        self.tst_subsplit  = os.path.join(self.tst_split, "subsplits") if self.tst_subsplit is None else self.tst_subsplit
        self.metadata      = os.path.join(self.root_dir, "metadata") if self.metadata is None else self.metadata
        self.fitted_models = os.path.join(self.root_dir, "models") if self.fitted_models is None else self.fitted_models
        self.metrics       = os.path.join(self.root_dir, "metrics") if self.metrics is None else self.metrics

    def add_subsplits(self, splits_dev: dict, splits_tst: dict) -> None:
        self.dev_subsplit_list = {name: os.path.join(self.dev_subsplit, name) for name in splits_dev.keys()}
        self.tst_subsplit_list = {name: os.path.join(self.tst_subsplit, name) for name in splits_tst.keys()}
