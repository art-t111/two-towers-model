import polars as pl

from functools import reduce
from typing import Literal

class SplitLoader():
    def __init__(self, dataset_config: dict) -> None:
        self.dataset_config = dataset_config
        self.filter_config = dataset_config['filters']

    def load_split_lazy(
        self,
        split: Literal['train', 'test']
    ) -> pl.LazyFrame:
        lazy = pl.scan_parquet(
            self.dataset_config[split]
        )
        return self.apply_filters(lazy)

    def apply_filters(self, lazy: pl.LazyFrame) -> pl.LazyFrame:
        filters = [
            self._locale_filter,
        ]

        return reduce(
            lambda x, f: f(x),
            filters,
            lazy
        )

    def _locale_filter(self, lazy: pl.LazyFrame) -> pl.LazyFrame:
        filter_config = self.dataset_config['filters']
        locales = filter_config['locales']
        return lazy.filter(pl.col('product_locale').is_in(locales))

    def label_transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(
            pl.col('esci_label')
            .replace_strict(
                {'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0},
                default=None,
                return_dtype=pl.Float32,
            )
            .alias('labels')
        ).drop_nulls('labels')
