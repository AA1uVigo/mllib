from .evaluation_base import MetricConfig

from ..config import ConfigLoader, ProcessConfig, StepConfig, SourceData, InputConfig
from ..data import DatasetManager
from ..processor import LinearProcessor

class MetricManager:
    def __init__(self, config_path: str, dataset_manager: DatasetManager) -> None:
        self.config_path = config_path
        self.dataset_manager = dataset_manager
        self.metric_config = ConfigLoader.get_metric_config(config_path)

    def get_metric_config(self, metric_name: str) -> MetricConfig:
        if metric_name not in self.metric_config:
            raise KeyError(f"Metric '{metric_name}' is not defined in the evaluation configuration")
        return self.metric_config[metric_name]

    def get_metric_process_config(self, source_data: SourceData, metric_name: str) -> ProcessConfig:
        return ProcessConfig(
            name = "Basic metric evaluation",
            description = f"Process to evaluate the metric {metric_name} with source data {source_data.name}.",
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
                        name = f"Metric {metric_name} evaluator",
                        process_config = self.get_metric_config(metric_name),
                        discard_after = False
                    )
                )
            ]
        )

    def get_metric_evaluator(self, source_data: SourceData, metric_name: str) -> LinearProcessor:
        return LinearProcessor(
            self.get_metric_process_config(
                source_data=source_data,
                metric_name=metric_name
                )
        )

    def save_metric(self, model_name: str, metric_name: str, set_name: str, transform_name: str, metric_value) -> None:
        self.dataset_manager.save_metric(model_name, metric_name, set_name, transform_name, metric_value)