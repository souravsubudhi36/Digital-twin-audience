import pandas as pd
import pytest

from twin.config import load_data_config


@pytest.fixture(scope="session")
def cfg():
    return load_data_config()


@pytest.fixture(scope="session")
def processed(cfg):
    d = cfg.processed_dir
    if not (d / "pricing.parquet").exists():
        pytest.skip("processed tables missing; run `make data` first")
    return {f.stem: f for f in d.glob("*.parquet")}


@pytest.fixture(scope="session")
def load(processed):
    cache = {}

    def _load(name):
        if name not in cache:
            cache[name] = pd.read_parquet(processed[name])
        return cache[name]

    return _load
