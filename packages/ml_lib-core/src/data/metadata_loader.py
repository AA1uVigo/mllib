import json

from .dataset_structure import DatasetStructure
from .metadata_schema import MetadataStructure

class MetadataLoader:
    def get_datastructure(metadata_path: str) -> DatasetStructure:
        with open(metadata_path, "r") as file:
            metadata = json.load(file)["metadata"]["structure"]
        try:
            return DatasetStructure(
                root_dir = metadata["root_dir"],
                original_data = metadata["original_data"],
                dev_split = metadata["dev_split"],
                tst_split = metadata["tst_split"],
                dev_subsplit = metadata["dev_subsplit"],
                tst_subsplit = metadata["tst_subsplit"],
                metadata = metadata["metadata"],
                dev_subsplit_list = metadata["dev_subsplit_list"],
                tst_subsplit_list = metadata["tst_subsplit_list"]
            )
        except:
           print("Error loading dataset structure from metadata file:", metadata_path) 

    def get_metadata(metadata_path: str) -> MetadataStructure:
        dataset_structure = MetadataLoader.get_datastructure(metadata_path)

        with open(metadata_path, "r") as file:
            metadata = json.load(file)["metadata"]
        try:
            return MetadataStructure(
                name = metadata["name"],
                description = metadata["description"],
                source = metadata["path"],
                structure = dataset_structure,
                last_update = metadata["last_update"],
                variables = metadata["data_types"],
                labels = metadata["labels"],
                features = metadata["features"]
            )
        except:
           print("Error loading metadata from metadata file:", metadata_path) 