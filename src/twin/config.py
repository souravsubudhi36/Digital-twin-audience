"""Config loading and shared paths."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    results_dir: Path
    seed: int
    n_person_folds: int
    n_product_folds: int
    smoke_n_persons: int

    @property
    def catalog_dir(self) -> Path:
        return self.raw_dir / "question_catalog_and_human_response_csv"

    @property
    def wave_split_dir(self) -> Path:
        return self.raw_dir / "wave_split" / "chunks"


def load_yaml(path: str | Path) -> dict:
    with open(ROOT / path if not Path(path).is_absolute() else path) as f:
        return yaml.safe_load(f)


def load_data_config(path: str | Path = "configs/data.yaml") -> DataConfig:
    c = load_yaml(path)
    return DataConfig(
        raw_dir=ROOT / c["raw_dir"],
        processed_dir=ROOT / c["processed_dir"],
        results_dir=ROOT / c["results_dir"],
        seed=int(c["seed"]),
        n_person_folds=int(c["n_person_folds"]),
        n_product_folds=int(c["n_product_folds"]),
        smoke_n_persons=int(c["smoke_n_persons"]),
    )
