import pandas as pd
import pytest

from src.cli import cli

from .conftest import MODEL_NAME

METRIC_NAME = "accuracy_metric"
SUBSETS = ["full_dev", "train", "validation", "test", "full_test"]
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


def run_predict(runner, dataset_dir, subset, model):
    result = runner.invoke(cli, ["predict", str(dataset_dir), "-s", subset, "-m", model])
    assert result.exit_code == 0, result.output
    return f"prediction_base_{model}"


@pytest.fixture
def predicted(runner, created_dataset, fitted_model):
    """Predictions for every subset; returns the transform name to evaluate."""
    for subset in SUBSETS:
        transform = run_predict(runner, created_dataset, subset, fitted_model)
    return transform


def run_evaluate(runner, dataset_dir, *args):
    return runner.invoke(cli, ["evaluate", str(dataset_dir), *args])


def metrics_file(dataset_dir):
    return dataset_dir / "metrics" / "metrics.csv"


def read_metrics(dataset_dir) -> pd.DataFrame:
    return pd.read_csv(metrics_file(dataset_dir), index_col=[0, 1], header=[0, 1])


def expected_accuracy(dataset_dir, subset, transform) -> float:
    data = pd.read_csv(dataset_dir / SUBSET_DIRS[subset] / f"{transform}.csv")
    return float((data["label"] == data["label_prediction"]).mean())


# --- argument handling -------------------------------------------------------

def test_cli_help_lists_evaluate(runner):
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "evaluate" in result.output


def test_evaluate_requires_dataset_dir(runner):
    result = runner.invoke(cli, ["evaluate"])

    assert result.exit_code == 2


def test_evaluate_fails_with_missing_dataset_dir(runner, tmp_path):
    result = run_evaluate(runner, tmp_path / "missing", "-t", "base", "-m", METRIC_NAME)

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_evaluate_requires_transform(runner, created_dataset):
    result = run_evaluate(runner, created_dataset, "-m", METRIC_NAME)

    assert result.exit_code == 2
    assert "--transform" in result.output
    assert not metrics_file(created_dataset).exists()


def test_evaluate_requires_metric(runner, created_dataset, predicted):
    result = run_evaluate(runner, created_dataset, "-t", predicted)

    assert result.exit_code == 2
    assert "--metric" in result.output
    assert not metrics_file(created_dataset).exists()


# --- error cases -------------------------------------------------------------

def test_evaluate_fails_with_unknown_metric(runner, created_dataset, predicted):
    result = run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", "not_a_metric")

    assert result.exit_code != 0
    assert isinstance(result.exception, KeyError)
    assert "not_a_metric" in str(result.exception)
    assert not metrics_file(created_dataset).exists()


def test_evaluate_fails_with_unknown_transform(runner, created_dataset, predicted):
    result = run_evaluate(runner, created_dataset, "-s", "validation", "-t", "not_a_transform", "-m", METRIC_NAME)

    assert result.exit_code != 0
    assert not metrics_file(created_dataset).exists()


def test_evaluate_fails_on_transform_without_predictions(runner, created_dataset):
    result = run_evaluate(runner, created_dataset, "-s", "validation", "-t", "base", "-m", METRIC_NAME)

    assert result.exit_code != 0
    assert not metrics_file(created_dataset).exists()


def test_evaluate_fails_when_subset_has_no_predictions(runner, created_dataset, fitted_model):
    transform = run_predict(runner, created_dataset, "validation", fitted_model)

    result = run_evaluate(runner, created_dataset, "-s", "train", "-t", transform, "-m", METRIC_NAME)

    assert result.exit_code != 0
    assert not metrics_file(created_dataset).exists()


# --- output ------------------------------------------------------------------

def test_evaluate_prints_dataset_info_and_metric(runner, created_dataset, predicted):
    result = run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)

    assert result.exit_code == 0, result.output
    assert "metadata/metadata.json" in result.output
    assert "Dataset: HSI Crop Dataset" in result.output
    assert "Description: Hyperspectral imaging samples of crop leaves" in result.output
    assert f"Metric {METRIC_NAME} value:" in result.output


@pytest.mark.parametrize("subset", SUBSETS)
def test_evaluate_prints_correct_accuracy(runner, created_dataset, predicted, subset):
    result = run_evaluate(runner, created_dataset, "-s", subset, "-t", predicted, "-m", METRIC_NAME)

    assert result.exit_code == 0, result.output
    value = float(result.output.strip().splitlines()[-1].split(":")[-1])
    assert value == pytest.approx(expected_accuracy(created_dataset, subset, predicted))
    assert 0.0 <= value <= 1.0


def test_evaluate_default_subset_is_full_dev(runner, created_dataset, predicted):
    result = run_evaluate(runner, created_dataset, "-t", predicted, "-m", METRIC_NAME)

    assert result.exit_code == 0, result.output
    assert ("full_dev", METRIC_NAME) in read_metrics(created_dataset).index


# --- persisted metrics -------------------------------------------------------

def test_evaluate_creates_metrics_file(runner, created_dataset, predicted):
    assert not metrics_file(created_dataset).exists()

    run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)

    assert metrics_file(created_dataset).is_file()


def test_evaluate_metrics_file_layout(runner, created_dataset, predicted, fitted_model):
    run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)

    metrics = read_metrics(created_dataset)

    assert metrics.index.names == ["set", "metric"]
    assert metrics.columns.names == ["transform", "model"]
    assert list(metrics.index) == [("validation", METRIC_NAME)]
    assert list(metrics.columns) == [(predicted, fitted_model)]


@pytest.mark.parametrize("subset", SUBSETS)
def test_evaluate_saves_metric_under_requested_subset(runner, created_dataset, predicted, fitted_model, subset):
    run_evaluate(runner, created_dataset, "-s", subset, "-t", predicted, "-m", METRIC_NAME)

    metrics = read_metrics(created_dataset)

    assert metrics.loc[(subset, METRIC_NAME), (predicted, fitted_model)] == pytest.approx(
        expected_accuracy(created_dataset, subset, predicted)
    )


def test_evaluate_accumulates_metrics_across_runs(runner, created_dataset, predicted, fitted_model):
    for subset in SUBSETS:
        result = run_evaluate(runner, created_dataset, "-s", subset, "-t", predicted, "-m", METRIC_NAME)
        assert result.exit_code == 0, result.output

    metrics = read_metrics(created_dataset)

    assert set(metrics.index) == {(subset, METRIC_NAME) for subset in SUBSETS}
    for subset in SUBSETS:
        assert metrics.loc[(subset, METRIC_NAME), (predicted, fitted_model)] == pytest.approx(
            expected_accuracy(created_dataset, subset, predicted)
        )


def test_evaluate_reevaluation_overwrites_same_cell(runner, created_dataset, predicted):
    run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)
    run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)

    metrics = read_metrics(created_dataset)

    assert metrics.shape == (1, 1)


def test_evaluate_keeps_models_separate(runner, created_dataset, monkeypatch):
    # Two fits in the same second would share a name, so freeze distinct timestamps.
    import src.cli as cli_module
    from datetime import datetime as real_datetime

    stamps = iter([real_datetime(2026, 1, 1, 0, 0, 0), real_datetime(2026, 1, 1, 0, 0, 1)])

    class FakeDatetime:
        @staticmethod
        def now():
            return next(stamps)

    monkeypatch.setattr(cli_module, "datetime", FakeDatetime)
    runner.invoke(cli, ["fit", str(created_dataset), "-s", "train", "-m", MODEL_NAME])
    runner.invoke(cli, ["fit", str(created_dataset), "-s", "validation", "-m", MODEL_NAME])
    models = sorted(path.stem for path in (created_dataset / "models").iterdir())
    assert len(models) == 2

    transforms = [run_predict(runner, created_dataset, "full_test", model) for model in models]
    for transform in transforms:
        result = run_evaluate(runner, created_dataset, "-s", "full_test", "-t", transform, "-m", METRIC_NAME)
        assert result.exit_code == 0, result.output

    metrics = read_metrics(created_dataset)

    assert set(metrics.columns) == set(zip(transforms, models))
    assert list(metrics.index) == [("full_test", METRIC_NAME)]


def test_evaluate_does_not_modify_predictions(runner, created_dataset, predicted):
    path = created_dataset / SUBSET_DIRS["validation"] / f"{predicted}.csv"
    before = path.read_bytes()

    run_evaluate(runner, created_dataset, "-s", "validation", "-t", predicted, "-m", METRIC_NAME)

    assert path.read_bytes() == before
