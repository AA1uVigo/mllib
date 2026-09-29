import json

from datetime import datetime
from dataclasses import asdict

from .metadata_loader import MetadataLoader
from .dataset_manager import DatasetManager

class MetadataManager:
    def __init__(self, metadata_file : str | None = None, dataset_manager : DatasetManager | None = None) -> None:
        if metadata_file:
            self.metadata = MetadataLoader.get_metadata(metadata_file)

        elif dataset_manager:
            self.metadata = dataset_manager.get_metadata()

        else:
            print("No input selected for metadata initialization")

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