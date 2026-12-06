from pathlib import Path
import pandas as pd

from configs.config import RAW_DATA_PATH


def load_data(
    file_path: str | Path = RAW_DATA_PATH
) -> pd.DataFrame:
    """
    Load a CSV dataset into a pandas DataFrame.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df