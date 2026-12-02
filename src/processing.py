import polars as pl

from functools import reduce
from typing import Literal

class Dataloader():
    def __init__(self, dataset_config: dict) -> None:
        self.dataset_config = dataset_config
        self.filter_config = dataset_config['filters']

    def load_split_lazy(
        self,
        split: Literal['trian', 'test']
    ) -> pl.LazyFrame:
        return pl.scan_parquet(
            self.dataset_config[split]
        )

    def apply_filters(self, lazy: pl.LazyFrame) -> pl.LazyFrame:
        filters = [
            self._locale_filter,
        ]

        return reduce(
            lambda f, x: f(x),
            filters,
            lazy
        )
    
    def _locale_filter(self, lazy: pl.LazyFrame) -> pl.LazyFrame:
        filter_config = self.dataset_config['filters']
        locales = filter_config['locales']
        return lazy.filter(pl.col('product_locale').is_in(locales))
