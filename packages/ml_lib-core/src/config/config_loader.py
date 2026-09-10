from typing import Dict
from datetime import datetime

import json

from .config_schema import SourceData
from .config_process import InputConfig, ProcessConfig, StepConfig
from .config_spliter import SplitConfig
from .config_model import ModelConfig

from ..data import DatasetStructure, MetadataStructure

class ConfigLoader:
    def get_split_config(config_path: str) -> SplitConfig:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["data_config"]

        try:

            split_dict = config_dict["splits"]
            return SplitConfig(
                name = split_dict["name"],
                dev_split_fraction = split_dict["dev_split_fraction"],
                dev_subsplits = split_dict["dev_subsplits"],
                tst_subsplits = split_dict["tst_subsplits"],
            )

        except:
           print("Error loading split configuration from file:", config_path) 

    def get_source_config(config_path: str) -> SourceData:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["data_config"]

        try:
            source_dict = config_dict["source"]
            return SourceData(
                path = source_dict["path"],
                name = source_dict["name"],
                description = source_dict["description"],
                data_types = source_dict["data_types"]
            )

        except:
           print("Error loading source configuration from file:", config_path)

    def get_input_config(config_path: str) -> InputConfig:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["data_config"]

        try:
            source_dict = config_dict["source"]
            source_data = SourceData(
                path = source_dict["path"],
                name = source_dict["name"],
                description = source_dict["description"],
                data_types = source_dict["data_types"]
            )

            return InputConfig(
                name = config_dict["name"],
                source_data = source_data,
                labels = config_dict["labels"],
                features = config_dict["features"]
            )

        except:
            print("Error loading input configuration from file:", config_path)

    def get_split_process_config(config_path: str) -> ProcessConfig:
        input_config = ConfigLoader.get_input_config(config_path)
        split_config = ConfigLoader.get_split_config(config_path)

        return ProcessConfig(
            name = "Initial Split Process",
            description = "Process to split the dataset into dev and test sets and smaller subsplits for each set.",
            source_data = [input_config.source_data],
            objectives_config = [
                (
                    StepConfig(
                        name = "Input Original Dataset",
                        process_config = input_config
                    ),
                    StepConfig(
                        name = "Split Original Dataset",
                        process_config = split_config,
                        discard_after = False
                    )
                )
            ]
        )

    def get_models_config(config_path: str) -> Dict[ModelConfig]:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["model_config"]

        try:
            return {config_key :
                ModelConfig(
                    model_type = config_value["model_type"],
                    model_params = config_value["model_params"],
                    input_variables = config_value["input_variables"],
                    prediction_variables = config_value["prediction_variables"],
                    fit_sets = config_value["fit_sets"]
                )
                for config_key, config_value in config_dict.items()}
        except:
            print("Error loading model configuration from file:", config_path)

    def get_metadata(config_path: str, dataset_structure: DatasetStructure) -> MetadataStructure:
        with open(config_path, 'r') as file:
            source_dict = json.load(file)["data_config"]["source"]

        try:
            return MetadataStructure(
                name = source_dict["name"],
                description = source_dict["description"],
                source = source_dict["path"],
                structure = dataset_structure,
                last_update = datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                variables=source_dict["data_types"],
                labels=source_dict["labels"],
                features=source_dict["features"]
            )

        except:
           print("Error loading source configuration from file:", config_path)
