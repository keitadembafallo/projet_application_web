"""Generate reproducible CSV datasets used by the application.

Run from the repository root with:
    py -3 scripts/generate_datasets.py

Remote datasets are never replaced with synthetic data: a clear message is
printed when California Housing or Titanic cannot be downloaded.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    load_diabetes,
    load_iris,
    load_wine,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
CLEAN_DIR = DATASETS_DIR / "clean"
RAW_DIR = DATASETS_DIR / "raw"
RANDOM_SEED = 2026
TITANIC_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def dataframe_from_sklearn(dataset, target_name: str) -> pd.DataFrame:
    """Return a DataFrame with feature names and an explicit target column."""
    frame = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    frame[target_name] = dataset.target
    return frame


def create_dirty_iris() -> pd.DataFrame:
    """Create the same intentionally imperfect Iris dataset on every run."""
    iris = load_iris()
    frame = dataframe_from_sklearn(iris, "target")
    rng = np.random.default_rng(RANDOM_SEED)

    # Missing feature values: no target is removed, so supervised cleaning can
    # be demonstrated without changing the classification labels.
    missing_rows = rng.choice(frame.index.to_numpy(), size=8, replace=False)
    missing_columns = rng.integers(0, len(iris.feature_names), size=8)
    for row, column in zip(missing_rows, missing_columns):
        frame.iat[row, column] = np.nan

    # Three clearly implausible measurements (in cm), selected deterministically.
    outlier_rows = rng.choice(frame.index.to_numpy(), size=3, replace=False)
    frame.loc[outlier_rows[0], "sepal length (cm)"] = 25.0
    frame.loc[outlier_rows[1], "petal width (cm)"] = 12.0
    frame.loc[outlier_rows[2], "sepal width (cm)"] = -3.0

    # Append exact duplicates only after the other defects have been inserted.
    duplicate_rows = rng.choice(frame.index.to_numpy(), size=5, replace=False)
    return pd.concat([frame, frame.loc[duplicate_rows]], ignore_index=True)


def download_titanic() -> pd.DataFrame:
    """Download Titanic from seaborn-data with a finite timeout."""
    request = Request(TITANIC_URL, headers={"User-Agent": "dataset-generator/1.0"})
    with urlopen(request, timeout=30) as response:
        return pd.read_csv(BytesIO(response.read()))


def save_and_verify(frame: pd.DataFrame, path: Path) -> tuple[int, int, int]:
    """Write a CSV and prove it can be read again by pandas."""
    frame.to_csv(path, index=False)
    verified = pd.read_csv(path)
    if verified.shape != frame.shape:
        raise RuntimeError(
            f"Verification failed for {path.name}: expected {frame.shape}, got {verified.shape}."
        )
    return len(verified), len(verified.columns), int(verified.isna().sum().sum())


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    datasets: list[tuple[Path, pd.DataFrame]] = [
        (CLEAN_DIR / "iris.csv", dataframe_from_sklearn(load_iris(), "target")),
        (CLEAN_DIR / "wine.csv", dataframe_from_sklearn(load_wine(), "target")),
        (CLEAN_DIR / "diabetes.csv", dataframe_from_sklearn(load_diabetes(), "target")),
        (RAW_DIR / "iris_dirty.csv", create_dirty_iris()),
    ]
    errors: list[tuple[str, str]] = []

    try:
        california = fetch_california_housing(as_frame=True)
        california_frame = california.frame.rename(columns={"MedHouseVal": "median_house_value"})
        datasets.append((CLEAN_DIR / "california_housing.csv", california_frame))
    except Exception as error:  # Network/cache errors differ by platform.
        errors.append(
            (
                "california_housing.csv",
                "Impossible de télécharger California Housing depuis scikit-learn "
                f"({error}). Aucun jeu de données fictif n'a été créé.",
            )
        )

    try:
        datasets.append((RAW_DIR / "titanic.csv", download_titanic()))
    except (OSError, URLError, ValueError, pd.errors.ParserError) as error:
        errors.append(
            (
                "titanic.csv",
                f"Impossible de télécharger Titanic depuis {TITANIC_URL} ({error}). "
                "Aucun jeu de données fictif n'a été créé.",
            )
        )

    summaries: list[tuple[str, int, int, int]] = []
    for path, frame in datasets:
        summaries.append((path.relative_to(DATASETS_DIR).as_posix(), *save_and_verify(frame, path)))

    print("\nRésumé des fichiers générés et vérifiés avec pd.read_csv():")
    print(f"{'Fichier':<34} {'Lignes':>8} {'Colonnes':>10} {'Manquantes':>12}")
    print("-" * 70)
    for filename, rows, columns, missing in summaries:
        print(f"{filename:<34} {rows:>8} {columns:>10} {missing:>12}")

    for filename, message in errors:
        print(f"\nAVERTISSEMENT — {filename}: {message}")


if __name__ == "__main__":
    main()
