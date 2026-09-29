import click

from datetime import datetime

from .data import DatasetManager, MetadataManager
from .models import ModelManager
from .splitters import SplitterManager

@click.group()
def cli():
    pass

@cli.command()
@click.argument("config-file", type=click.Path(exists=True))
@click.argument("output-dir", type=click.Path())
def create(config_file, output_dir):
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
@click.option("-s", "--subset", default="dev")
@click.option("-t", "--transform", default="base")
@click.option("-m", "--model")
def fit(dataset_dir, model_config, subset, transform, model):
    metadata_path = dataset_dir + "/metadata/metadata.json"
    click.echo(f"Loading configuration from: {metadata_path}")
    metadata_manager = MetadataManager(metadata_file=metadata_path)
    dataset_manager = DatasetManager(metadata_manager.get_config_file(), dataset_dir)
    if model_config:
        model_manager = ModelManager(model_config, dataset_manager)

    else:
        model_manager = ModelManager(metadata_manager.get_config_file(), dataset_manager)

    click.echo(f"Dataset: {metadata_manager.get_dataset_name()}")
    click.echo(f"Description: {metadata_manager.get_dataset_description()}")

    source = dataset_manager.get_subsplit_source(subset, transform)
    fitter = model_manager.get_fitter_processor(source, model)
    fitted_model = fitter.process()
    model_manager.save_model(fitted_model, model + "_" + datetime.now().strftime('%Y-%m-%d_%H:%M:%S'))
    metadata_manager.save_metadata()