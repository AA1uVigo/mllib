import os
import json

import pandas as pd

from typing import Tuple, Dict
from pandas import DataFrame
from datetime import datetime

from ..config import ConfigLoader, SourceData, SourceModel, InputConfig, SplitConfig
from .dataset_structure import DatasetStructure
from .metadata_schema import MetadataStructure

class DatasetManager:
    def __init__(self, config_path: str, output_dir: str) -> None:
        self.config_path      : str = config_path
        self.source_config    : SourceData = ConfigLoader.get_source_config(config_path)
        self.split_config     : SplitConfig = ConfigLoader.get_split_config(config_path)
        self.dataset_structure: DatasetStructure = DatasetStructure(output_dir)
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
        os.makedirs(self.dataset_structure.metrics, exist_ok=True)

    def link_dataset(self) -> None:
        file_name = os.path.basename(self.source_config.path)
        new_path = os.path.join(self.dataset_structure.original_data, file_name)
        if not os.path.exists(new_path):
            os.link(self.source_config.path, new_path)


    def get_subsplit_source(self, subsplit_name: str, transform: str) -> SourceData:
        if subsplit_name == "full_dev":
            return SourceData(
                path=self.dataset_structure.dev_split + f"/{transform}.csv",
                name="dev",
                description=f"dev set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

        elif subsplit_name == "full_test":
            return SourceData(
                path=self.dataset_structure.tst_split + f"/{transform}.csv",
                name="test",
                description=f"test set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

        else:
            path = self.get_subplit_path(subsplit_name)
            return SourceData(
                path=path + f"/{transform}.csv",
                name=subsplit_name,
                description=f"{subsplit_name} set of {self.source_config.name}",
                data_types=self.source_config.data_types,
                labels=self.source_config.labels,
                features=self.source_config.features
            )

    def get_model_source(self, fitted_model: str) -> SourceModel:
            return SourceModel(
                path=self.dataset_structure.fitted_models + f"/{fitted_model}.json",
                name=fitted_model,
                description=f"{fitted_model} predictor",
            )


    def get_input_config(self, subsplit_name: str, transform:str) -> InputConfig:
        return InputConfig(
            source_data=self.get_subsplit_source(
                subsplit_name=subsplit_name,
                transform=transform,
            ),
        )

    def get_metadata(self) -> MetadataStructure:
        with open(self.config_path, 'r') as file:
            data_config_dict = json.load(file)["general_config"]["data_config"]

        source_dict = data_config_dict["source"]
        split_dict = data_config_dict["splits"]

        subsplits = list(split_dict["dev_subsplits"]) + list(split_dict["tst_subsplits"]) + ["full_dev", "full_test"]

        try:
            return MetadataStructure(
                name = source_dict["name"],
                description = source_dict["description"],
                source = source_dict["path"],
                config_file = self.config_path,
                structure = self.dataset_structure,
                dev_subsplit_fraction = split_dict["dev_split_fraction"],
                dev_subsplits = split_dict["dev_subsplits"],
                tst_subsplits = split_dict["tst_subsplits"],
                transforms = {split : ["base"] for split in subsplits},
                predictions = {split : [] for split in subsplits},
                variables=source_dict["data_types"],
                labels=source_dict["labels"],
                features=source_dict["features"],
                last_update = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            )

        except:
           print("Error loading metadata configuration from file:", self.config_path)

    def get_dataset_structure(self) -> DatasetStructure:
        return self.dataset_structure

    def get_dataset_name(self) -> str:
        return self.source_config.name

    def get_dataset_description(self) -> str:
        return self.source_config.description

    def get_dev_split_fraction(self) -> float:
        return self.split_config.dev_split_fraction

    def has_metadata(self) -> bool:
        return os.path.exists(self.dataset_structure.metadata + "/metadata.json")

    def get_metadata_file(self) -> str:
        return self.dataset_structure.metadata + "/metadata.json"

    def get_subplit_path(self, subsplit: str) -> str:
        if subsplit == "full_dev":
            return self.dataset_structure.dev_split

        elif subsplit == "full_test":
            return self.dataset_structure.tst_split

        elif subsplit in self.dataset_structure.dev_subsplit_list.keys():
            return self.dataset_structure.dev_subsplit_list[subsplit]

        elif subsplit in self.dataset_structure.tst_subsplit_list.keys():
            return self.dataset_structure.tst_subsplit_list[subsplit]


    def save_splits(self, splits: Tuple[Tuple[DataFrame, Dict[str, DataFrame]], Tuple[DataFrame, Dict[str, DataFrame]]]):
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

    def save_transform(self, subsplit: str, dataframe: DataFrame, name: str) -> None:
        if subsplit == "full_dev":
            path=self.dataset_structure.dev_split + f"/{name}.csv"
        elif subsplit == "full_test":
            path=self.dataset_structure.tst_split + f"/{name}.csv"
        else:
            path = self.get_subplit_path(subsplit) + f"/{name}.csv"

        with open(path, "w") as file:
            dataframe.to_csv(file)

    def save_metric(self, model_name: str, metric_name: str, set_name: str, transform_name: str, metric_value) -> None:

        path = self.get_metrics_file()

        if os.path.exists(path):
            metrics_data = pd.read_csv(path, index_col=[0, 1], header=[0, 1])
        else:
            metrics_data = DataFrame(
                index=pd.MultiIndex.from_tuples([], names=["set", "metric"]),
                columns=pd.MultiIndex.from_tuples([], names=["transform", "model"]),
                dtype=float,
            )

        metrics_data.loc[(set_name, metric_name), (transform_name, model_name)] = metric_value

        with open(path, "w") as file:
            metrics_data.to_csv(file)

    def get_metrics_file(self) -> str:
        return self.dataset_structure.metrics + "/metrics.csv"