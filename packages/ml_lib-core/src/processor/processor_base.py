from abc import ABC, abstractmethod
import multiprocessing as mp

from ..config import BaseConfig, ProcessConfig

class ElementalProcessor(ABC):
    def __init__(self, config: BaseConfig):
        self.config = config

    @abstractmethod
    def step(self):
        raise NotImplementedError("Subclasses must implement the process method.")

class Processor():
    def __init__(self, process_config: ProcessConfig):
        self.process_config = process_config
        self.started = False

    @abstractmethod
    def _subprocess(self):
        raise NotImplementedError("Subclasses must implement the subprocess method for mutithread processing.")

    @classmethod
    def _worker(cls, payload: dict):
        instance = payload["instance"]
        args     = payload["args"]
        kwargs   = payload["kwargs"]
        return instance._subprocess(*args, **kwargs)

    @abstractmethod
    def _lazy_execute(self):
        raise NotImplementedError("Subclasses must implement the process method.")

    @abstractmethod
    def process(self, multithread=False, num_workers=mp.cpu_count, lazy=True):
        raise NotImplementedError("Subclasses must implement the process method.")