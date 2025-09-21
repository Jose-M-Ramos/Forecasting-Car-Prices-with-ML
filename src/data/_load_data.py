from pathlib import Path
import polars as pl


def load_data(dataset_name: str) -> pl.DataFrame:
    """
    Load the specified CSV file from the 'raw_data' directory.

    Args:
        dataset_name (str): The name of the CSV file to load (e.g., "CIS_Automotive_Kaggle_Sample.csv").

    Returns:
        pl.DataFrame: The loaded dataset.

    Raises:
        FileNotFoundError: If the file is not found at the expected path.
    """
    # Construct the file path relative to the script's location
    path = (
        Path(__file__).parent.parent.parent
        / "raw_data"
        / dataset_name
    )

    # Check if the file exists, otherwise raise an error
    if not path.exists():
        raise FileNotFoundError(f"File not found at local path: {path}")

    # Print the file path for debugging
    print(f"Loading data from local path: {path}")

    # Load the CSV file into a DataFrame
    df = pl.read_csv(
        path, 
        infer_schema_length=10000,  # Increase schema inference sample size
        schema_overrides={"vf_MakeID": pl.Utf8},  # Treat vf_MakeID as string
        ignore_errors=False
    )
    
    return df
