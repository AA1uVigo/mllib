import pandas as pd
import pytest

from src.cli import cli

from .conftest import MODEL_NAME

CLASSES = {"Class1", "Class2", "Class3"}
SUBSET_ROWS = {"full_dev": 24, "train": 15, "validation": 9, "test": 6, "full_test": 6}
SUBSET_DIRS = {
    "full_dev": "dev_split",
    "train": "dev_split/subsplits/train",
    "validation": "dev_split/subsplits/validation",
    "test": "tst_split/subsplits/test",
    "full_test": "tst_split",
}


@pytest.fixture
def fitted_model(runner, created_dataset) -> str:
    result = runner.invoke(cli, ["fit", str(created_dataset), "-s", "train", "-m", MODEL_NAME])
    assert result.exit_code == 0, result.output
    return next((created_dataset / "models").iterdir()).stem


def run_predict(runner, dataset_dir, *args):
    return runner.invoke(cli, ["predict", str(dataset_dir), *args])


def prediction_file(dataset_dir, subset, model, transform="base"):
    return dataset_dir / SUBSET_DIRS[subset] / f"prediction_{transform}_{model}.csv"


def prediction_files(dataset_dir):
    return sorted(dataset_dir.rglob("prediction_*.csv"))


def read_predictions(path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def test_cli_help_lists_predict(runner):
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "predict" in result.output


def test_predict_requires_dataset_dir(runner):
    result = runner.invoke(cli, ["predict"])

    assert result.exit_code == 2


def test_predict_fails_with_missing_dataset_dir(runner, tmp_path):
    result = run_predict(runner, tmp_path / "missing", "-m", MODEL_NAME)

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_predict_fails_without_model(runner, created_dataset):
    result = run_predict(runner, created_dataset, "-s", "train")

    assert result.exit_code != 0
    assert prediction_files(created_dataset) == []


def test_predict_fails_with_unknown_model(runner, created_dataset):
    result = run_predict(runner, created_dataset, "-s", "train", "-m", "not_a_model")

    assert result.exit_code != 0
    assert prediction_files(created_dataset) == []


def test_predict_fails_with_unknown_transform(runner, created_dataset, fitted_model):
    result = run_predict(runner, created_dataset, "-s", "train", "-t", "not_a_transform", "-m", fitted_model)

    assert result.exit_code != 0
    assert prediction_files(created_dataset) == []


def test_predict_prints_dataset_info(runner, created_dataset, fitted_model):
    result = run_predict(runner, created_dataset, "-s", "train", "-m", fitted_model)

    assert result.exit_code == 0, result.output
    assert "metadata/metadata.json" in result.output
    assert "Dataset: HSI Crop Dataset" in result.output
    assert "Description: Hyperspectral imaging samples of crop leaves" in result.output


@pytest.mark.parametrize("subset", ["full_dev", "train", "validation", "test", "full_test"])
def test_predict_saves_predictions_for_each_subset(runner, created_dataset, fitted_model, subset):
    result = run_predict(runner, created_dataset, "-s", subset, "-m", fitted_model)

    assert result.exit_code == 0, result.output
    assert prediction_file(created_dataset, subset, fitted_model).is_file()
    assert len(prediction_files(created_dataset)) == 1


def test_predict_default_subset_is_full_dev(runner, created_dataset, fitted_model):
    result = run_predict(runner, created_dataset, "-m", fitted_model)

    assert result.exit_code == 0, result.output
    assert prediction_file(created_dataset, "full_dev", fitted_model).is_file()


def test_predict_dev_and_test_do_not_overwrite_each_other(runner, created_dataset, fitted_model):
    run_predict(runner, created_dataset, "-s", "full_dev", "-m", fitted_model)
    run_predict(runner, created_dataset, "-s", "full_test", "-m", fitted_model)

    assert len(read_predictions(prediction_file(created_dataset, "full_dev", fitted_model))) == SUBSET_ROWS["full_dev"]
    assert len(read_predictions(prediction_file(created_dataset, "full_test", fitted_model))) == SUBSET_ROWS["full_test"]


@pytest.mark.parametrize("subset", ["full_dev", "train", "validation", "test", "full_test"])
def test_predict_keeps_one_row_per_sample(runner, created_dataset, fitted_model, subset):
    run_predict(runner, created_dataset, "-s", subset, "-m", fitted_model)

    predictions = read_predictions(prediction_file(created_dataset, subset, fitted_model))

    assert len(predictions) == SUBSET_ROWS[subset]


def test_predict_saved_columns(runner, created_dataset, fitted_model):
    run_predict(runner, created_dataset, "-s", "validation", "-m", fitted_model)

    predictions = read_predictions(prediction_file(created_dataset, "validation", fitted_model))

    assert "label" in predictions.columns
    assert "label_prediction" in predictions.columns
    assert {f"{name}_prediction" for name in CLASSES} <= set(predictions.columns)


def test_predict_saved_labels_are_known_classes(runner, created_dataset, fitted_model):
    run_predict(runner, created_dataset, "-s", "validation", "-m", fitted_model)

    predictions = read_predictions(prediction_file(created_dataset, "validation", fitted_model))

    assert set(predictions["label_prediction"]) <= CLASSES


def test_predict_label_matches_highest_score(runner, created_dataset, fitted_model):
    run_predict(runner, created_dataset, "-s", "validation", "-m", fitted_model)

    predictions = read_predictions(prediction_file(created_dataset, "validation", fitted_model))
    scores = predictions[[f"{name}_prediction" for name in CLASSES]]
    expected = scores.idxmax(axis=1).str.removesuffix("_prediction")

    assert (predictions["label_prediction"] == expected).all()


def test_predict_does_not_modify_models(runner, created_dataset, fitted_model):
    before = sorted((created_dataset / "models").iterdir())

    run_predict(runner, created_dataset, "-s", "train", "-m", fitted_model)

    assert sorted((created_dataset / "models").iterdir()) == before
