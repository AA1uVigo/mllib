# mllib core

**Reproducible, config-driven machine-learning experiments on tabular datasets, from the command line.**

`mllib` takes a CSV file and a JSON configuration and turns them into a self-describing
*dataset directory*: the data is split into development and test sets, models are fitted and
stored as plain JSON, predictions are saved next to the data they come from, and every metric is
recorded in a single table. Every step is a short `mllib` command, and the dataset directory
keeps track of everything that has been done to it.

> **Status:** early development (0.0.x). The command line and the file formats may still change
> between versions.

## Features

- **One configuration file** describes the data, the splits, the models and the metrics.
- **Reproducible splits:** a development/test split plus any number of named subsplits
  (for example `train` / `validation` / `test`), always generated with a fixed random seed.
- **Built-in models:** linear regression and linear (one-vs-rest least-squares) classification.
- **Built-in metrics:** accuracy.
- **Plain-file outputs:** CSV for data, predictions and metrics, JSON for models and metadata.
  Nothing is hidden in a database or a pickle.
- **Metadata tracking:** `metadata/metadata.json` records the configuration, the splits, the
  fitted models and the predictions of each dataset.
- **Extensible by design:** models, splitters and metrics are looked up in registries, so new
  ones can be added without touching the core.

## Installation

Python 3.11 or newer is required.

```bash
pip install aa1mllib-core
```

The package is published on PyPI as `aa1mllib-core`. Once installed, you use it as `mllib`:
the command is `mllib` and the Python package is `mllib.core`.

Until the first release is on PyPI, install it straight from GitHub:

```bash
pip install "git+https://github.com/AA1uVigo/mllib.git#subdirectory=packages/ml_lib-core/pypi"
```

Check the installation:

```bash
mllib --version
mllib --help
```

## Quick start

The repository ships a small example in
[`packages/ml_lib-core/examples/`](https://github.com/AA1uVigo/mllib/tree/main/packages/ml_lib-core/examples):

- `dataset.csv`: 30 samples, five spectral bands (`band_450nm` … `band_850nm`) and a `label`
  column with three classes (`Class1`, `Class2`, `Class3`, ten samples each).
- `dataset_config.example.json`: the configuration used in every example below.

Run the commands from `packages/ml_lib-core/`, because the example configuration refers to the CSV with
the relative path `examples/dataset.csv`.

```bash
# 1. Create the dataset directory and its splits
mllib create examples/dataset_config.example.json my_dataset

# 2. Fit the classifier defined in the configuration on the "train" subsplit
mllib fit my_dataset -m linear_classification_ex -s train

# 3. Predict the "validation" subsplit with the fitted model
#    (fitted models are named <model>_<YYYY-MM-DD_HH:MM:SS>; list them with: ls my_dataset/models)
mllib predict my_dataset -m linear_classification_ex_2026-12-09_20:19:52 -s validation

# 4. Measure the accuracy of those predictions
mllib evaluate my_dataset -s validation \
    -t prediction_base_linear_classification_ex_2026-12-09_20:19:52 \
    -m accuracy_metric
```

The last command prints `Metric accuracy_metric value: 0.7777777777777778` and records the
value in `my_dataset/metrics/metrics.csv`.

## Commands

| Command | What it does |
|---|---|
| `mllib create CONFIG_FILE OUTPUT_DIR` | Creates the dataset directory, links the source CSV into it, generates all splits and writes the metadata. |
| `mllib fit DATASET_DIR -m MODEL [-s SUBSET] [-t TRANSFORM] [-c MODEL_CONFIG]` | Fits the model `MODEL` (a key of `model_config`) on `SUBSET/TRANSFORM.csv` and saves it in `models/`. `-c` reads the model definitions from a different configuration file. |
| `mllib predict DATASET_DIR -m FITTED_MODEL [-s SUBSET] [-t TRANSFORM]` | Applies a fitted model to `SUBSET/TRANSFORM.csv` and saves `prediction_<TRANSFORM>_<FITTED_MODEL>.csv` in the same folder. |
| `mllib evaluate DATASET_DIR -t TRANSFORM -m METRIC [-s SUBSET]` | Computes the metric `METRIC` (a key of `evaluation_config`) on `SUBSET/TRANSFORM.csv` and stores it in `metrics/metrics.csv`. |

Shared options:

- `-s, --subset`: `full_dev`, `full_test` or the name of any subsplit (`train`, `validation`
  and `test` in the example). Default: `full_dev`.
- `-t, --transform`: the name of a data file inside the subset folder, without `.csv`.
  `base` is the data produced by `create`; predictions are named `prediction_…`.
  Default for `fit` and `predict`: `base`.

Use `mllib COMMAND --help` for the full list of options.

## Configuration file

All the settings live under `general_config`, in three blocks. These are the values used in
`examples/dataset_config.example.json`.

### `data_config`: the data and how to split it

```json
"data_config": {
    "name": "hsi_crop_dataset",
    "source": {
        "path": "examples/dataset.csv",
        "name": "HSI Crop Dataset",
        "description": "Hyperspectral imaging samples of crop leaves used for disease classification.",
        "data_types": {
            "band_450nm": "float", "band_550nm": "float", "band_650nm": "float",
            "band_750nm": "float", "band_850nm": "float", "label": "string"
        },
        "labels": ["label"],
        "features": ["band_450nm", "band_550nm", "band_650nm", "band_750nm", "band_850nm"]
    },
    "splits": {
        "name": "random",
        "dev_split_fraction": 0.8,
        "dev_subsplits": { "train": 0.625, "validation": 0.375 },
        "tst_subsplits": { "test": 1.0 }
    }
}
```

- `source.path`: the CSV file, absolute or relative to the directory you run `mllib` from.
- `labels` / `features`: the target columns and the input columns.
- `splits.name`: the splitter to use. `random` is the built-in one.
- `dev_split_fraction`: the share of rows that goes to the development set. The rest is the test set.
- `dev_subsplits` / `tst_subsplits`: named partitions of each set, as fractions of that set.
  The fractions must add up to 1 or less.

With the 30 example rows this gives 24 development rows (15 `train`, 9 `validation`) and
6 test rows (6 `test`).

### `model_config`: models you can fit

```json
"model_config": {
    "linear_classification_ex": {
        "name": "linear_classification",
        "model_params": {},
        "input_variables": ["band_450nm", "band_550nm", "band_650nm", "band_750nm", "band_850nm"],
        "pred_variables": ["label"],
        "fit_sets": ["train"]
    }
}
```

Each key (`linear_classification_ex`) is the name you pass to `mllib fit -m`. `name` chooses the
implementation:

| `name` | Model | Output columns |
|---|---|---|
| `linear_regression` | Least-squares linear regression with an intercept. | `<variable>_prediction` for each variable in `pred_variables`. |
| `linear_classification` | One-vs-rest least-squares classifier: one score per class, and the class with the highest score wins. | One `<class>_prediction` score per class, plus `<label>_prediction` with the predicted class. |

### `evaluation_config`: metrics you can compute

```json
"evaluation_config": {
    "accuracy_metric": {
        "name": "accuracy",
        "eval_variable": "label"
    }
}
```

Each key (`accuracy_metric`) is the name you pass to `mllib evaluate -m`. `accuracy` compares
`<eval_variable>` with `<eval_variable>_prediction`, so it has to be computed on a predictions
file.

## The dataset directory

After running the quick start, `my_dataset/` looks like this:

```text
my_dataset/
├── original/
│   └── dataset.csv
├── dev_split/
│   ├── base.csv 
│   └── subsplits/
│       ├── train/
│       │   └── base.csv
│       └── validation/
│           └── base.csv
├── tst_split/
│   ├── base.csv
│   └── subsplits/
│       └── test/
│           └── base.csv
├── models/
├── metrics/
│   └── metrics.csv
└── metadata/
    └── metadata.json
```

The subset names used by the commands map to these folders:

| Subset | Folder |
|---|---|
| `full_dev` | `dev_split/` |
| `full_test` | `tst_split/` |
| `<dev subsplit>` (`train`, `validation`) | `dev_split/subsplits/<name>/` |
| `<test subsplit>` (`test`) | `tst_split/subsplits/<name>/` |

### Data and prediction files

Each subset folder contains `base.csv` (the original columns) and one
`prediction_<transform>_<model>.csv` for each prediction made on it. A prediction file keeps
all the input columns and adds the model outputs. For the example classifier:

```text
,Unnamed: 0,label,band_450nm,…,band_850nm,Class2_prediction,Class1_prediction,Class3_prediction,label_prediction
0,18,Class2,19,…,190000,-0.3333,-0.6425,-0.0241,Class3
1,2,Class1,3,…,30000,-0.3333,0.8125,-1.4792,Class1
```

### Fitted models: `models/<model>_<timestamp>.json`

Each fitted model is stored as plain JSON: the configuration it was fitted with and its learned
parameters. That is enough to rebuild the predictor without retraining.

```json
{
    "fitted_model": {
        "config": {
            "name": "linear_classification",
            "model_params": {},
            "input_variables": ["band_450nm", "band_550nm", "band_650nm", "band_750nm", "band_850nm"],
            "pred_variables": ["label"],
            "fit_sets": ["train"]
        },
        "args": {
            "weights": [[-0.333, 1.085, -1.752], "…"],
            "class_names": { "label": ["Class2", "Class1", "Class3"] }
        }
    }
}
```

### Metrics: `metrics/metrics.csv`

A single table per dataset. The rows are `(set, metric)` and the columns are
`(transform, model)`, so the same table collects every evaluation you run:

```text
transform,,prediction_base_linear_classification_ex_2026-12-09_20:19:52
model,,linear_classification_ex_2026-12-09_20:19:52
set,metric,
validation,accuracy_metric,0.7777777777777778
```

Load it with pandas:

```python
import pandas as pd
metrics = pd.read_csv("my_dataset/metrics/metrics.csv", index_col=[0, 1], header=[0, 1])
```

### Metadata: `metadata/metadata.json`

This file describes the dataset. `fit`, `predict` and `evaluate` read it to find the
configuration and the folders, and update it after each step:

| Field | Content in the example |
|---|---|
| `name`, `description`, `source` | Taken from `data_config.source`. |
| `config_file` | `examples/dataset_config.example.json` |
| `structure` | The path of every folder shown above. |
| `dev_subsplit_fraction`, `dev_subsplits`, `tst_subsplits` | The split settings. |
| `transforms` | Data files available in each subset (`base` in all of them). |
| `predictions` | Prediction files made in each subset (`validation` has one). |
| `variables`, `labels`, `features` | The column definitions. |
| `fitted_models` | `["linear_classification_ex_2026-12-09_20:19:52"]` |
| `last_update` | Date and time of the last change. |

## Using it from Python

The command line is a thin layer over the Python API, which you can import directly:

```python
from mllib.core.data import DatasetManager, MetadataManager
from mllib.core.models import ModelManager

dataset = DatasetManager("examples/dataset_config.example.json", "my_dataset")
models = ModelManager("examples/dataset_config.example.json", dataset)

source = dataset.get_subsplit_source("train", "base")
predictor = models.get_fitter_processor(source, "linear_classification_ex").process()
```

## Extending mllib

Models, splitters and metrics live in registries. A new implementation only needs to subclass
the matching base class and register itself under a `name`, which you then use in the
configuration file:

```python
from mllib.core.config import MODEL_REGISTRY
from mllib.core.processor import BaseFitter, BasePredictor

class MyPredictor(BasePredictor):
    def predict(self, data):
        ...

@MODEL_REGISTRY.register()
class MyFitter(BaseFitter):
    name = "my_model"
    predictor = MyPredictor

    def fit(self, data):
        ...
        return self.predictor(self.config, {"weights": ...})
```

| Registry | Base class | Configuration block |
|---|---|---|
| `MODEL_REGISTRY` | `BaseFitter` / `BasePredictor` | `model_config.<key>.name` |
| `SPLITTER_REGISTRY` | `BaseSplitter` | `data_config.splits.name` |
| `METRIC_REGISTRY` | `BaseMetricEvaluator` | `evaluation_config.<key>.name` |

A class registered this way is available from the Python API as soon as its module is
imported. Loading extensions automatically in the `mllib` command line, as installable plugins,
is planned.

## Current limitations

- Paths in `metadata.json` are stored as you typed them. If they are relative, run every command
  from the same directory as `mllib create`.
- `fit_sets` in the model configuration is not used yet: the subset is always the one passed
  with `-s`.
- Subsplit and prediction files keep the original row index as an extra first column
  (`Unnamed: 0`).
- Model names contain `:` (from the timestamp), which is not a valid file-name character on
  Windows.

## Development

The source code lives in `packages/ml_lib-core/src/` and is developed and tested from there:

```bash
git clone https://github.com/AA1uVigo/mllib.git
cd mllib/packages/ml_lib-core
conda env create -f environment.yml
conda activate mllibenv
pytest
```

The installable package is defined in `packages/ml_lib-core/pypi/`. That folder holds no code
of its own: `pypi/src/mllib/core` is a symbolic link to `../src`, and `README.md` and
`LICENSE` are links to the files next to it. This is how `src/` gets installed as
`mllib.core`. To work on the installed form or build the distribution files:

```bash
pip install -e packages/ml_lib-core/pypi   # editable install with the `mllib` command
python -m build packages/ml_lib-core/pypi  # sdist and wheel in packages/ml_lib-core/pypi/dist/
```

Building needs a system that supports symbolic links (Linux, macOS, or Windows with symlinks
enabled in Git). The published sdist and wheel contain regular files, so installing them works
everywhere.

## License

BSD 3-Clause. See [LICENSE](https://github.com/AA1uVigo/mllib/blob/main/packages/ml_lib-core/LICENSE).
