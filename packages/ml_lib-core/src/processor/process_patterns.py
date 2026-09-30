import pandas as pd

from typing import Any

from .processor_base import Processor
from ..config import ProcessConfig, SourceModel, SourceData, InputConfig, ConfigLoader
from ..registry import InstanceGenerator

class LinearProcessor(Processor):
    def __init__(self, process_config: ProcessConfig):
        super().__init__(process_config)

    def _lazy_execute(self):
        aux = self.data.copy()
        for step in self.linear_process:
            aux = step.step(aux)

        return aux

    def _subprocess(self):
        pass

    def process(self, lazy=False) -> Any:
        if lazy and not self.started:
            return self._lazy_execute()

        process_config = self.process_config.objectives_config

        for i, step_config in enumerate(process_config):
            if isinstance(step_config[0].process_config, InputConfig):
                input_file = step_config[0].process_config.source_data.path
                output_config = step_config[1]
                self.linear_process = [InstanceGenerator().create_instance(output_config.process_config)]

                if isinstance(step_config[0].process_config.source_data, SourceData):
                    with open(input_file, 'r') as file:
                        self.data = pd.read_csv(file)

                elif isinstance(step_config[0].process_config.source_data, SourceModel):
                    model_config, args = ConfigLoader.recover_model_config(input_file)
                    predictor = InstanceGenerator().create_instance(model_config).predictor
                    self.data = predictor(model_config, args)

                output = self.linear_process[-1].step(self.data)
                process_config.pop(i)
                
                break

        while process_config:
            for i, step_config in enumerate(process_config):
                input_config = step_config[0]
                new_output_config = step_config[1]

                if input_config.name == new_output_config.name:
                    self.linear_process.append(InstanceGenerator().create_instance(new_output_config.process_config))
                    output = self.linear_process[-1].step(output)
                    process_config.pop(i)
                    break

        if lazy:
            self.started = True

        return output