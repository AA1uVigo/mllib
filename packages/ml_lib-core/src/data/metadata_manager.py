import os
import json

from datetime import datetime
from dataclasses import asdict

from ..config import ConfigLoader
from .metadata_loader import MetadataLoader

class MetadataManager:
    def __init__(self, config_path: str) -> None:
        with open(config_path, "r") as file:
            input_type = json.load(file).keys()[0]

        if input_type == "general_config":
            self.metadata = ConfigLoader.get_metadata(config_path)

        elif input_type == "metadata":
            self.metadata = MetadataLoader.get_metadata(config_path)

    def save_metadata(self):
        self.time_update()
        metadata_dict = {"metadata": asdict(self.metadata)}
        with open(self.structure.metadata + "/metadata.json") as file:
            json.dump(metadata_dict, file)

    def time_update(self):
        self.metadata.last_update = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def get_config_file(self) -> str:
        return self.metadata.config_file