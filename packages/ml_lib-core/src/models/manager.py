from ..data import DatasetStructure
from ..config import ConfigLoader, ProcessConfig, StepConfig, SourceData, InputConfig
from ..processor import LinearProcessor

class ModelManager:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.model_config = ConfigLoader.get_models_config(config_path)

    def get_model_config(self, model_name: str):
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