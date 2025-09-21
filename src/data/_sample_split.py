import hashlib

import numpy as np
import pandas as pd


def sample_split(
    df: pd.DataFrame, id_column: str, training_frac: float = 0.8
) -> pd.DataFrame:
    """
    Split a dataset into train and test subsets based on an ID column.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing the data to split.
    id_column : str
        The name of the column containing unique IDs for each record.
    training_frac : float, optional
        The proportion of data to include in the training subset (default is 0.8).
    Returns
    -------
    pd.DataFrame
    """
    if df[id_column].dtype == np.int64:
        modulo = df[id_column] % 100
    else:
        modulo = df[id_column].apply(
            lambda x: int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 100
        )

    df["sample"] = np.where(modulo < training_frac * 100, "train", "test")

    return df