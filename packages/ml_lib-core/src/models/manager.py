import os
import json
import numpy as np
import pandas as pd

from dataclasses import asdict

from ..config import ConfigLoader, ProcessConfig, StepConfig, SourceData, SourceModel, InputConfig, ModelConfig, EvalConfig
from ..processor import LinearProcessor, BasePredictor
from ..data import DatasetManager

class ModelManager:
    def __init__(self, config_path: str, dataset_manager: DatasetManager) -> None:
        self.config_path = config_path
        self.dataset_manager = dataset_manager
        self.model_config = ConfigLoader.get_models_config(config_path)

    def get_model_config(self, model_name: str) -> ModelConfig:
        try:
            return self.model_config[model_name]
        except:
            print("Requested model configuration not defined")

    def get_model_process_config(self, source_data: SourceData, model_name: str) -> ProcessConfig:
        return ProcessConfig(
            name = "Basic model fit",
            description = f"Process to fit the model {model_name} with source data {source_data.name}.",
            source_data = [source_data],
            objectives_config = [
                (
                    StepConfig(
                        name = f"Input for {source_data.name} dataset",
                        process_config = InputConfig(
                            source_data=source_data
                        )
                    ),
                    StepConfig(
                        name = f"Model {model_name} fitter",
                        process_config = self.get_model_config(model_name),
                        discard_after = False
                    )
                )
            ]
        )

    def get_fitter_processor(self, source_data: SourceData, model_name: str) -> LinearProcessor:
        return LinearProcessor(
            self.get_model_process_config(
                source_data=source_data,
                model_name=model_name
                )
        )

    def get_predictor_process_config(self, source_data: SourceData, source_model: SourceModel) -> ProcessConfig:
        return ProcessConfig(
            name = "Basic model predictor",
            description = f"Process to obtain predictions from {source_data.name} source using the prefitted model {source_model.name}.",
            source_data = [source_model],
            objectives_config = [
                (
                    StepConfig(
                        name = f"Input for {source_data.name} dataset",
                        process_config = InputConfig(
                            source_data=source_model
                        )
                    ),
                    StepConfig(
                        name = f"Model {source_model.name} fitter",
                        process_config = EvalConfig(source=source_data),
                        discard_after = False
                    )
                )
            ]
        )


    def get_predictor_processor(self, source_data: SourceData, source_model: SourceModel) -> LinearProcessor:
        return LinearProcessor(
            self.get_predictor_process_config(
                source_data=source_data,
                source_model=source_model
            )
        )


    def save_model(self, predictor: BasePredictor, id: str) -> None:
        predictor_attributes = {
            "config" : asdict(predictor.config),
            "args"   : convert_arrays_to_lists(predictor.args_dict)
        }
        save_structure = {"fitted_model" : predictor_attributes}

        with open(os.path.join(self.dataset_manager.dataset_structure.fitted_models, id), "w") as file:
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