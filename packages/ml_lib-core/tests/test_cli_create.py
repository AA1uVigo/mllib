import os

import pandas as pd
import pytest

from src.cli import cli

from .conftest import EXAMPLE_CSV, read_metadata

SOURCE_COLUMNS = ["label", "band_450nm", "band_550nm", "band_650nm", "band_750nm", "band_850nm"]
N_ROWS = 30
N_DEV = 24     # 0.8 * 30
N_TST = 6
N_TRAIN = 15   # 0.625 * 24
N_VAL = 9      # 0.375 * 24


def read_split(path) -> pd.DataFrame:
    return pd.read_csv(path)


def test_cli_help_lists_commands(runner):
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "create" in result.output
    assert "fit" in result.output


def test_create_requires_arguments(runner):
    result = runner.invoke(cli, ["create"])

    assert result.exit_code == 2


def test_create_fails_with_missing_config(runner, tmp_path):
    result = runner.invoke(cli, ["create", str(tmp_path / "missing.json"), str(tmp_path / "out")])

    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_create_prints_dataset_info(runner, config_file, output_dir):
    result = runner.invoke(cli, ["create", str(config_file), str(output_dir)])

    assert result.exit_code == 0, result.output
    assert f"Loading configuration from: {config_file}" in result.output
    assert "Dataset: HSI Crop Dataset" in result.output
    assert "Description: Hyperspectral imaging samples of crop leaves" in result.output
    assert "Developer set fraction: 0.8" in result.output


@pytest.mark.parametrize("subdir", [
    "original",
    "dev_split",
    "tst_split",
    "dev_split/subsplits/train",
    "dev_split/subsplits/validation",
    "tst_split/subsplits/test",
    "metadata",
    "models",
])
def test_create_builds_directory_structure(created_dataset, subdir):
    assert (created_dataset / subdir).is_dir()


def test_create_links_original_dataset(created_dataset, source_csv):
    linked = created_dataset / "original" / "dataset.csv"

    assert linked.is_file()
    assert os.path.samefile(linked, source_csv)


def test_create_is_idempotent(runner, config_file, created_dataset):
    result = runner.invoke(cli, ["create", str(config_file), str(created_dataset)])

    assert result.exit_code == 0, result.output


def test_create_writes_metadata(created_dataset, config_file, source_csv):
    metadata = read_metadata(created_dataset)

    assert metadata["name"] == "HSI Crop Dataset"
    assert metadata["description"].startswith("Hyperspectral imaging samples")
    assert metadata["source"] == str(source_csv)
    assert metadata["config_file"] == str(config_file)
    assert metadata["dev_subsplit_fraction"] == 0.8
    assert metadata["dev_subsplits"] == {"train": 0.625, "validation": 0.375}
    assert metadata["tst_subsplits"] == {"test": 1.0}
    assert metadata["labels"] == ["label"]
    assert metadata["features"] == SOURCE_COLUMNS[1:]
    assert metadata["variables"]["label"] == "string"
    assert metadata["last_update"]


def test_create_metadata_structure_points_to_output(created_dataset):
    structure = read_metadata(created_dataset)["structure"]

    assert os.path.samefile(structure["root_dir"], created_dataset)
    assert set(structure["dev_subsplit_list"]) == {"train", "validation"}
    assert set(structure["tst_subsplit_list"]) == {"test"}
    for path in [*structure["dev_subsplit_list"].values(), *structure["tst_subsplit_list"].values()]:
        assert os.path.isdir(path)


def test_create_split_sizes(created_dataset):
    dev = read_split(created_dataset / "dev_split" / "base.csv")
    tst = read_split(created_dataset / "tst_split" / "base.csv")

    assert len(dev) == N_DEV
    assert len(tst) == N_TST


def test_create_subsplit_sizes(created_dataset):
    train = read_split(created_dataset / "dev_split/subsplits/train/base.csv")
    validation = read_split(created_dataset / "dev_split/subsplits/validation/base.csv")
    test = read_split(created_dataset / "tst_split/subsplits/test/base.csv")

    assert len(train) == N_TRAIN
    assert len(validation) == N_VAL
    assert len(test) == N_TST


@pytest.mark.parametrize("split", [
    "dev_split/base.csv",
    "tst_split/base.csv",
    "dev_split/subsplits/train/base.csv",
    "dev_split/subsplits/validation/base.csv",
    "tst_split/subsplits/test/base.csv",
])
def test_create_splits_keep_source_columns(created_dataset, split):
    data = read_split(created_dataset / split)

    assert set(SOURCE_COLUMNS).issubset(data.columns)


def test_create_dev_and_tst_partition_source(created_dataset):
    # band_450nm es único por fila en el dataset de ejemplo: sirve como identificador.
    source = set(pd.read_csv(EXAMPLE_CSV)["band_450nm"])
    dev = set(read_split(created_dataset / "dev_split" / "base.csv")["band_450nm"])
    tst = set(read_split(created_dataset / "tst_split" / "base.csv")["band_450nm"])

    assert dev.isdisjoint(tst)
    assert dev | tst == source


def test_create_dev_subsplits_partition_dev(created_dataset):
    dev = set(read_split(created_dataset / "dev_split" / "base.csv")["band_450nm"])
    train = set(read_split(created_dataset / "dev_split/subsplits/train/base.csv")["band_450nm"])
    validation = set(read_split(created_dataset / "dev_split/subsplits/validation/base.csv")["band_450nm"])

    assert train.isdisjoint(validation)
    assert train | validation == dev


def test_create_tst_subsplit_equals_tst(created_dataset):
    tst = set(read_split(created_dataset / "tst_split" / "base.csv")["band_450nm"])
    test = set(read_split(created_dataset / "tst_split/subsplits/test/base.csv")["band_450nm"])

    assert test == tst


def test_create_preserves_rows(created_dataset):
    source = pd.read_csv(EXAMPLE_CSV).set_index("band_450nm").sort_index()
    dev = read_split(created_dataset / "dev_split" / "base.csv")
    tst = read_split(created_dataset / "tst_split" / "base.csv")
    rebuilt = pd.concat([dev, tst])[SOURCE_COLUMNS].set_index("band_450nm").sort_index()

    assert len(source) == N_ROWS
    pd.testing.assert_frame_equal(rebuilt, source, check_like=True, check_dtype=False)
