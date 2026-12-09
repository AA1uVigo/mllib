import click

from datetime import datetime

from .data import DatasetManager, MetadataManager
from .models import ModelManager
from .splitters import SplitterManager
from .evaluation import MetricManager

def recover_dataset_and_metadata_manager(path):
    metadata_path = path + "/metadata/metadata.json"
    click.echo(f"Loading configuration from: {metadata_path}")
    metadata_manager = MetadataManager(metadata_file=metadata_path)
    dataset_manager = DatasetManager(metadata_manager.get_config_file(), path)

    return dataset_manager, metadata_manager


@click.group()
@click.version_option(package_name="aa1mllib-core", prog_name="mllib")
def cli():
    """mllib: config-driven machine-learning experiments on tabular datasets."""
    pass

@cli.command()
@click.argument("config-file", type=click.Path(exists=True))
@click.argument("output-dir", type=click.Path())
def create(config_file, output_dir):
    """Create a dataset directory from CONFIG_FILE: link the source data and generate the splits."""
    click.echo(f"Loading configuration from: {config_file}")
    dataset_manager = DatasetManager(config_file, output_dir)
    dataset_manager.create_dirs()
    metadata_manager = MetadataManager(dataset_manager=dataset_manager)

    click.echo(f"Dataset: {dataset_manager.get_dataset_name()}")
    click.echo(f"Description: {dataset_manager.get_dataset_description()}")
    click.echo(f"Developer set fraction: {dataset_manager.get_dev_split_fraction()}")

    dataset_manager.link_dataset()
    splitter_manager = SplitterManager(dataset_manager)
    splitter_manager.create_dataset()
    metadata_manager.save_metadata()

@cli.command()
@click.argument("dataset-dir", type=click.Path(exists=True))
@click.option("-c", "--model-config", type=click.Path(exists=True), default=None)
@click.option("-s", "--subset", default="full_dev")
@click.option("-t", "--transform", default="base")
@click.option("-m", "--model")
def fit(dataset_dir, model_config, subset, transform, model):
    """Fit MODEL on a subset of DATASET_DIR and save it under models/."""
    dataset_manager, metadata_manager = recover_dataset_and_metadata_manager(dataset_dir)

    if model_config:
        model_manager = ModelManager(model_config, dataset_manager)

    else:
        model_manager = ModelManager(metadata_manager.get_config_file(), dataset_manager)

    click.echo(f"Dataset: {metadata_manager.get_dataset_name()}")
    click.echo(f"Description: {metadata_manager.get_dataset_description()}")

    source = dataset_manager.get_subsplit_source(subset, transform)
    fitter = model_manager.get_fitter_processor(source, model)
    fitted_model = fitter.process()
    name = model + "_" + datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    model_manager.save_model(fitted_model, name + ".json")
    metadata_manager.add_fitted_model(name)
    metadata_manager.save_metadata()

@cli.command()
@click.argument("dataset-dir", type=click.Path(exists=True))
@click.option("-s", "--subset", default="full_dev")
@click.option("-t", "--transform", default="base")
@click.option("-m", "--model")
def predict(dataset_dir, subset, transform, model):
    """Predict a subset of DATASET_DIR with a fitted MODEL and save the predictions."""
    dataset_manager, metadata_manager = recover_dataset_and_metadata_manager(dataset_dir)
    model_manager = ModelManager(metadata_manager.get_config_file(), dataset_manager)

    click.echo(f"Dataset: {metadata_manager.get_dataset_name()}")
    click.echo(f"Description: {metadata_manager.get_dataset_description()}")

    source_data = dataset_manager.get_subsplit_source(subset, transform)
    source_model = dataset_manager.get_model_source(model)
    predictor = model_manager.get_predictor_processor(source_data, source_model)
    predictions = predictor.process()
    name = f"prediction_{transform}_{model}"
    dataset_manager.save_transform(subset, predictions, name)
    metadata_manager.add_prediction(subset, name)
    metadata_manager.save_metadata()

@cli.command()
@click.argument("dataset-dir", type=click.Path(exists=True))
@click.option("-s", "--subset", default="full_dev")
@click.option("-t", "--transform", required=True)
@click.option("-m", "--metric", required=True)
def evaluate(dataset_dir, subset, transform, metric):
    """Evaluate METRIC on a predictions file and record it in metrics/metrics.csv."""
    dataset_manager, metadata_manager = recover_dataset_and_metadata_manager(dataset_dir)
    metric_manager = MetricManager(metadata_manager.get_config_file(), dataset_manager)

    click.echo(f"Dataset: {metadata_manager.get_dataset_name()}")
    click.echo(f"Description: {metadata_manager.get_dataset_description()}")

    source_data = dataset_manager.get_subsplit_source(subset, transform)
    metric_evaluator = metric_manager.get_metric_evaluator(source_data, metric)
    metric_value = metric_evaluator.process()
    click.echo(f"Metric {metric} value: {metric_value}")

    name_model = metadata_manager.string_model_name(transform)
    metric_manager.save_metric(name_model, metric, subset, transform, metric_value)