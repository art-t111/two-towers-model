from dotenv import load_dotenv
import os
import logging

import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format=("%(asctime)s | %(levelname)s | %(message)s")
)
logger = logging.getLogger(__name__)

HF_DATASET_PATH_ROOT = "hf://datasets/milistu/amazon-esci-data"
SUBSETS = ('products', 'queries')
SPLITS = ('test', 'train')
OUTPUT_DIR = "dataset"

def build_paths(root: str) -> dict:
    split_paths = {}
    for split in SPLITS:
        split_paths[split] = []

    for subset in SUBSETS:
        for split in SPLITS:
            split_paths[split].append(root + f"/{subset}/{split}-*.parquet")

    return split_paths

def process_dataset(split_paths: dict) -> None:
    for split in split_paths:
        logger.info(f"Started download {split} dataset into {OUTPUT_DIR}")        
        res = pl.scan_parquet(split_paths[split][0])
        for path in split_paths[split][1:]:
            df = pl.scan_parquet(path)
            res = res.join(
                        df,
                        on=["product_id", "product_locale"],
                        how="inner",
                    )
        res.sink_parquet(f"{OUTPUT_DIR}/{split}_df.parquet")
        logger.info(f"{split} dataset downloaded into {OUTPUT_DIR}")

if __name__ == '__main__':
    load_dotenv()

    if not os.getenv('HF_TOKEN'):
        print('You should put HF_TOKEN into .env file')
        exit()

    split_paths = build_paths(root=HF_DATASET_PATH_ROOT)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    process_dataset(split_paths)



