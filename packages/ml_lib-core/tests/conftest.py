import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from src.cli import cli

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / ".vscode"
EXAMPLE_CSV = EXAMPLE_DIR / "dataset.csv"
EXAMPLE_CONFIG = EXAMPLE_DIR / "dataset_config.example.json"

MODEL_NAME = "linear_classification_ex"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def source_csv(tmp_path: Path) -> Path:
    path = tmp_path / "source" / "dataset.csv"
    path.parent.mkdir(parents=True)
    shutil.copy(EXAMPLE_CSV, path)
    return path


@pytest.fixture
def config_dict(source_csv: Path) -> dict:
    with open(EXAMPLE_CONFIG) as file:
        config = json.load(file)
    config["general_config"]["data_config"]["source"]["path"] = str(source_csv)
    return config


@pytest.fixture
def config_file(tmp_path: Path, config_dict: dict) -> Path:
    path = tmp_path / "dataset_config.json"
    with open(path, "w") as file:
        json.dump(config_dict, file, indent=4)
    return path


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "dataset"


@pytest.fixture
def created_dataset(runner: CliRunner, config_file: Path, output_dir: Path) -> Path:
    result = runner.invoke(cli, ["create", str(config_file), str(output_dir)])
    assert result.exit_code == 0, result.output
    return output_dir


def read_metadata(dataset_dir: Path) -> dict:
    with open(dataset_dir / "metadata" / "metadata.json") as file:
        return json.load(file)["metadata"]
