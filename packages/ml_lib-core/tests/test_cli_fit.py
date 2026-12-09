import json

import pytest

from src.cli import cli
from src.config import ConfigLoader
from src.processor import BasePredictor
from src.registry import InstanceGenerator

from .conftest import MODEL_NAME, read_metadata

FEATURES = ["band_450nm", "band_550nm", "band_650nm", "band_750nm", "band_850nm"]
CLASSES = {"Class1", "Class2", "Class3"}


def fitted_models(dataset_dir):
    return sorted((dataset_dir / "models").iterdir())


def load_fitted_model(path) -> dict:
    with open(path) as file:
        return json.load(file)["fitted_model"]


def run_fit(runner, dataset_dir, *args):
    return runner.invoke(cli, ["fit", str(dataset_dir), *args])


def test_fit_requires_dataset_dir(runner):
    result = runner.invoke(cli, ["fit"])

    assert result.exit_code == 2


def test_fit_fails_with_missing_dataset_dir(runner, tmp_path):
    result = run_fit(runner, tmp_path / "missing", "-m", MODEL_NAME)

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_fit_fails_with_missing_model_config(runner, created_dataset, tmp_path):
    result = run_fit(runner, created_dataset, "-m", MODEL_NAME, "-c", str(tmp_path / "missing.json"))

    assert result.exit_code == 2


def test_fit_fails_without_model(runner, created_dataset):
    result = run_fit(runner, created_dataset, "-s", "train")

    assert result.exit_code != 0
    assert fitted_models(created_dataset) == []


def test_fit_fails_with_unknown_model(runner, created_dataset):
    result = run_fit(runner, created_dataset, "-s", "train", "-m", "not_a_model")

    assert result.exit_code != 0
    assert fitted_models(created_dataset) == []


def test_fit_prints_dataset_info(runner, created_dataset):
    result = run_fit(runner, created_dataset, "-s", "train", "-m", MODEL_NAME)

    assert result.exit_code == 0, result.output
    assert "metadata/metadata.json" in result.output
    assert "Dataset: HSI Crop Dataset" in result.output
    assert "Description: Hyperspectral imaging samples of crop leaves" in result.output


@pytest.mark.parametrize("subset", ["full_dev", "train", "validation", "test", "full_test"])
def test_fit_saves_model_for_each_subset(runner, created_dataset, subset):
    result = run_fit(runner, created_dataset, "-s", subset, "-m", MODEL_NAME)

    assert result.exit_code == 0, result.output
    models = fitted_models(created_dataset)
    assert len(models) == 1
    assert models[0].name.startswith(f"{MODEL_NAME}_")
    assert models[0].suffix == ".json"


def test_fit_default_subset_is_full_dev(runner, created_dataset):
    result = run_fit(runner, created_dataset, "-m", MODEL_NAME)

    assert result.exit_code == 0, result.output
    assert len(fitted_models(created_dataset)) == 1


def test_fit_saved_model_config(runner, created_dataset):
    run_fit(runner, created_dataset, "-s", "train", "-m", MODEL_NAME)
    model = load_fitted_model(fitted_models(created_dataset)[0])

    assert model["config"]["name"] == "linear_classification"
    assert model["config"]["input_variables"] == FEATURES
    assert model["config"]["pred_variables"] == ["label"]
    assert model["config"]["fit_sets"] == ["train"]


def test_fit_saved_model_args(runner, created_dataset):
    run_fit(runner, created_dataset, "-s", "train", "-m", MODEL_NAME)
    args = load_fitted_model(fitted_models(created_dataset)[0])["args"]

    assert len(args["weights"]) == len(FEATURES) + 1
    assert all(len(row) == len(CLASSES) for row in args["weights"])
    assert set(args["class_names"]["label"]) == CLASSES


def test_fit_saved_model_can_be_recovered(runner, created_dataset):
    run_fit(runner, created_dataset, "-s", "train", "-m", MODEL_NAME)
    model_config, args = ConfigLoader.recover_model_config(str(fitted_models(created_dataset)[0]))

    predictor = InstanceGenerator().create_instance(model_config).predictor(model_config, args)

    assert isinstance(predictor, BasePredictor)


def test_fit_with_external_model_config(runner, created_dataset, config_dict, tmp_path):
    model_config = dict(config_dict)
    model_config["general_config"]["model_config"] = {
        "external_model": {
            **config_dict["general_config"]["model_config"][MODEL_NAME],
            "input_variables": FEATURES[:2],
        }
    }
    model_config_file = tmp_path / "model_config.json"
    with open(model_config_file, "w") as file:
        json.dump(model_config, file)

    result = run_fit(runner, created_dataset, "-s", "train", "-m", "external_model", "-c", str(model_config_file))

    assert result.exit_code == 0, result.output
    models = fitted_models(created_dataset)
    assert len(models) == 1
    assert models[0].name.startswith("external_model_")
    assert load_fitted_model(models[0])["config"]["input_variables"] == FEATURES[:2]


def test_fit_updates_metadata(runner, created_dataset):
    before = read_metadata(created_dataset)

    result = run_fit(runner, created_dataset, "-s", "train", "-m", MODEL_NAME)

    assert result.exit_code == 0, result.output
    after = read_metadata(created_dataset)
    assert after["last_update"] >= before["last_update"]
    assert after["name"] == before["name"]
    assert after["structure"] == before["structure"]
