import os
import json

from datetime import datetime
from dataclasses import asdict

from ..config import ConfigLoader
from .metadata_loader import MetadataLoader
from .dataset_structure import DatasetStructure

class MetadataManager:
    def __init__(self, config_path: str, dataset_structure: DatasetStructure | None = None) -> None:
        with open(config_path, "r") as file:
            input_type = list(json.load(file).keys())[0]

        if input_type == "general_config":
            self.metadata = ConfigLoader.get_metadata(config_path, dataset_structure)

        elif input_type == "metadata":
            self.metadata = MetadataLoader.get_metadata(config_path)

    def save_metadata(self):
        self.time_update()
        metadata_dict = {"metadata": asdict(self.metadata)}
        with open(self.metadata.structure.metadata + "/metadata.json", "w") as file:
            json.dump(metadata_dict, file, indent=4, ensure_ascii=False)

    def time_update(self):
        self.metadata.last_update = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def get_config_file(self) -> str:
        return self.metadata.config_file

    def get_dataset_name(self) -> str:
        return self.metadata.name

    def get_dataset_description(self) -> str:
        return self.metadata.description