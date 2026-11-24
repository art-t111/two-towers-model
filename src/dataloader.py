import polars as pl
import datasets

class Dataloader():
    def __init__(self, dataset_config: dict) -> None:
        self.paths = dataset_config['paths']
        self.filter_config = dataset_config['filters']
    
    def _filter(self, lazy: pl.LazyFrame, filter_config: dict) -> pl.LazyFrame:
        locales = filter_config['locale']
        return lazy.filter(pl.col('product_locale').is_in(locales))

    def _