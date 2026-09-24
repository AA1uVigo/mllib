import json

from .dataset_structure import DatasetStructure
from .metadata_schema import MetadataStructure

class MetadataLoader:
    def get_datastructure(metadata_path: str) -> DatasetStructure:
        with open(metadata_path, "r") as file:
            metadata = json.load(file)["metadata"]["structure"]
        try:
            return DatasetStructure(**metadata)
        except:
           print("Error loading dataset structure from metadata file:", metadata_path) 

    def get_metadata(metadata_path: str) -> MetadataStructure:
        dataset_structure = MetadataLoader.get_datastructure(metadata_path)

        with open(metadata_path, "r") as file:
            metadata = json.load(file)["metadata"]

        metadata["structure"] = dataset_structure
        try:
            return MetadataStructure(**metadata)
        except:
           print("Error loading metadata from metadata file:", metadata_path) 