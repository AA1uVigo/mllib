import os
import json
import numpy as np
import pandas as pd

from typing import Tuple, List, Dict
from dataclasses import asdict
from pandas import DataFrame

from ..config import ConfigLoader, SourceData, InputConfig
from .dataset_structure import DatasetStructure
from ..processor import LinearProcessor
from ..models import BasePredictor

class DatasetManager:
    def __init__(self, config_path: str, output_dir: str) -> None:
        self.config_path = config_path
        self.source_config = ConfigLoader.get_source_config(config_path)
        self.split_config = ConfigLoader.get_split_config(config_path)
        self.dataset_structure = DatasetStructure(output_dir)
        self.dataset_structure.add_subsplits(self.split_config.dev_subsplits, self.split_config.tst_subsplits)
        self.create_dirs()

    def create_dirs(self) -> None:
        os.makedirs(self.dataset_structure.original_data, exist_ok=True)
        os.makedirs(self.dataset_structure.dev_split, exist_ok=True)
        os.makedirs(self.dataset_structure.tst_split, exist_ok=True)
        for subsplit_dir in self.dataset_structure.dev_subsplit_list.values():
            os.makedirs(subsplit_dir, exist_ok=True)
        for subsplit_dir in self.dataset_structure.tst_subsplit_list.values():
            os.makedirs(subsplit_dir, exist_ok=True)
        os.makedirs(self.dataset_structure.metadata, exist_ok=True)
        os.makedirs(self.dataset_structure.fitted_models, exist_ok=True)

    def link_dataset(self) -> None:
        file_name = os.path.basename(self.source_config.path)
        new_path = os.path.join(self.dataset_structure.original_data, file_name)
        if not os.path.exists(new_path):
            os.link(self.source_config.path, new_path)

    def create_dataset(self) -> None:
        process_config = ConfigLoader.get_split_process_config(self.config_path)
        split_processor = LinearProcessor(process_config)
        self.save_splits(split_processor.process())

    def get_subsplit_source(self, subsplit_name: str, transform: str) -> SourceData:
        if subsplit_name == "dev":
            return SourceData(
                path=self.dataset_structure.dev_split + f"/{transform}.csv",
                name="dev",
                description=f"dev set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

        elif subsplit_name == "test":
            return SourceData(
                path=self.dataset_structure.tst_split + f"/{transform}.csv",
                name="test",
                description=f"test set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

        elif subsplit_name in self.dataset_structure.dev_subsplit_list.keys():
            return SourceData(
                path=self.dataset_structure.dev_subsplit_list[subsplit_name] + f"/{transform}.csv",
                name=subsplit_name,
                description=f"{subsplit_name} set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

        elif subsplit_name in self.dataset_structure.tst_subsplit_list.keys():
            return SourceData(
                path=self.dataset_structure.tst_subsplit_list[subsplit_name] + f"/{transform}.csv",
                name=subsplit_name,
                description=f"{subsplit_name} set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

    def get_input_config(self, subsplit_name: str, transform:str) -> InputConfig:
        return InputConfig(
            source_data=self.get_subsplit_source(
                subsplit_name=subsplit_name,
                transform=transform,
            ),
        )

    def get_dataset_structure(self) -> DatasetStructure:
        return self.dataset_structure

    def get_dataset_name(self) -> str:
        return self.source_config.name

    def get_dataset_description(self) -> str:
        return self.source_config.description

    def get_dev_split_fraction(self) -> float:
        return self.split_config.dev_split_fraction

    def save_splits(self, splits: Tuple[Tuple[DataFrame, Dict[DataFrame]], Tuple[DataFrame, Dict[DataFrame]]]):
        with open(self.dataset_structure.dev_split + "/base.csv", "w") as file:
            splits[0][0].to_csv(file, index=False)
        with open(self.dataset_structure.tst_split + "/base.csv", "w") as file:
            splits[1][0].to_csv(file, index=False)

        for name, subsplit_data in splits[0][1].items():
            with open(self.dataset_structure.dev_subsplit_list[name] + "/base.csv", "w") as file:
                subsplit_data.to_csv(file)
        for name, subsplit_data in splits[1][1].items():
            with open(self.dataset_structure.tst_subsplit_list[name] + "/base.csv", "w") as file:
                subsplit_data.to_csv(file)

    def save_model(self, predictor: BasePredictor, id: str) -> None:
        predictor_attributes = {
            "config" : asdict(predictor.config),
            "args"   : convert_arrays_to_lists(predictor.args_dict)
        }
        save_structure = {"fitted_model" : predictor_attributes}

        with open(os.path.join(self.dataset_structure.fitted_models, id), "w") as file:
            json.dump(save_structure, file, indent=4, ensure_ascii=True)

def convert_arrays_to_lists(data):
    if isinstance(data, dict):
        return {k: convert_arrays_to_lists(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [convert_arrays_to_lists(item) for item in data]
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, pd.arrays.StringArray):
        return data.tolist()
    else:
        return data