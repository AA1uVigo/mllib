from ..config import ConfigLoader
from ..processor import LinearProcessor
from ..data import DatasetManager

class SplitterManager:
    def __init__(self, dataset_manager : DatasetManager) -> None:
        self.dataset_manager = dataset_manager
        self.process_config = ConfigLoader.get_split_process_config(self.dataset_manager.config_path)

    def create_dataset(self) -> None:
        process_config = ConfigLoader.get_split_process_config(self.dataset_manager.config_path)
        split_processor = LinearProcessor(process_config)
        self.dataset_manager.save_splits(split_processor.process())