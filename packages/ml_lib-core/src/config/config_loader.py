from typing import Dict
from datetime import datetime

import json

from .config_schema import SourceData
from .config_process import InputConfig, ProcessConfig, StepConfig
from .config_spliter import SplitConfig
from .config_model import ModelConfig

from ..data import DatasetStructure, MetadataStructure
from ..models import BasePredictor
from ..registry import InstanceGenerator

class ConfigLoader:
    def get_split_config(config_path: str) -> SplitConfig:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["data_config"]

        try:

            split_dict = config_dict["splits"]
            return SplitConfig(**split_dict)

        except:
           print("Error loading split configuration from file:", config_path) 

    def get_source_config(config_path: str) -> SourceData:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["data_config"]

        try:
            source_dict = config_dict["source"]
            return SourceData(**source_dict)

        except:
           print("Error loading source configuration from file:", config_path)

    def get_input_data_config(config_path: str) -> InputConfig:
        with open(config_path, 'r') as file:
            source_dict = json.load(file)["general_config"]["data_config"]["source"]

        try:
            return InputConfig(
                source_data = SourceData(**source_dict),
            )

        except:
            print("Error loading input configuration from file:", config_path)

    def get_split_process_config(config_path: str) -> ProcessConfig:
        input_config = ConfigLoader.get_input_data_config(config_path)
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

    def get_models_config(config_path: str) -> Dict[str, ModelConfig]:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["model_config"]
        try:
            return {config_key: ModelConfig(**config_value) for config_key, config_value in config_dict.items()}
        except:
            print("Error loading model configuration from file:", config_path)

    def recover_model_predictor(recover_path: str) -> BasePredictor:
        with open(recover_path, "r") as file:
            configs = json.load(file)["fitted_model"]

        model_config = ModelConfig(**configs["config"])
        predictor = InstanceGenerator.create_instance(model_config).predictor
        return predictor(model_config, configs["args"])


    def get_metadata(config_path: str, dataset_structure: DatasetStructure) -> MetadataStructure:
        with open(config_path, 'r') as file:
            data_config_dict = json.load(file)["general_config"]["data_config"]

        source_dict = data_config_dict["source"]
        split_dict = data_config_dict["splits"]

        try:
            return MetadataStructure(
                name = source_dict["name"],
                description = source_dict["description"],
                source = source_dict["path"],
                config_file = config_path,
                structure = dataset_structure,
                dev_subsplit_fraction = split_dict["dev_split_fraction"],
                dev_subsplits = split_dict["dev_subsplits"],
                tst_subsplits = split_dict["tst_subsplits"],
                variables=source_dict["data_types"],
                labels=data_config_dict["labels"],
                features=data_config_dict["features"],
                last_update = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            )

        except:
           print("Error loading source configuration from file:", config_path)
