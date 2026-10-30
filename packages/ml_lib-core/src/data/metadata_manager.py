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

    def add_fitted_model(self, model_name: str) -> None:
        if model_name not in self.metadata.fitted_models:
            self.metadata.fitted_models.append(model_name)

    def add_prediction(self, subset: str, prediction_name: str) -> None:
        self.metadata.predictions[subset].append(prediction_name)

    def string_subsplit(self, string: str) -> str:
        for subsplit in self.metadata.dev_subsplits:
            if subsplit in string:
                return subsplit
        for subsplit in self.metadata.tst_subsplits:
            if subsplit in string:
                return subsplit

    def string_model_name(self, string: str) -> str:
        for model in self.metadata.fitted_models:
            if model in string:
                return model

    def string_transform(self, string: str) -> str:
        for split, transforms in self.metadata.transforms.items():
            for transform in transforms:
                if transform in string:
                    return split, transform