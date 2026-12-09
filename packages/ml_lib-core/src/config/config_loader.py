from typing import Dict

import json

from .config_schema import SourceData
from .config_process import InputConfig, ProcessConfig, StepConfig
from .config_spliter import SplitConfig
from .config_model import ModelConfig
from .config_eval import MetricConfig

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

    def recover_model_config(recover_path: str) -> ModelConfig:
        with open(recover_path, "r") as file:
            configs = json.load(file)["fitted_model"]

        return ModelConfig(**configs["config"]), configs["args"]

    def get_metric_config(config_path: str) -> Dict[str, MetricConfig]:
        with open(config_path, 'r') as file:
            config_dict = json.load(file)["general_config"]["evaluation_config"]

        try:
            return {config_key: MetricConfig(**config_value) for config_key, config_value in config_dict.items()}
        except:
            print("Error loading metric configuration from file:", config_path)
