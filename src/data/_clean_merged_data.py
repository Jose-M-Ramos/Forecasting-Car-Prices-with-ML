import polars as pl
import hashlib
from typing import List
from data._load_data import load_data



def clean_merged_data() -> pl.DataFrame:
    """
    Load and clean the car dataset by removing unnecessary columns,
    handling missing values, consolidating categorical variables,
    and creating a unique hash-based row ID.
    """
    try:
        df = load_data("merged_dataset.csv")
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {str(e)}")


    df = df.with_columns(
    pl.when(pl.col("model_engine_type").str.contains("(?i)null|not available"))
      .then(pl.lit(None))
    .when(pl.col("model_engine_type").str.contains(r"(?i)in[- ]?line"))
      .then(pl.lit("inline"))
    .when(pl.col("model_engine_type").str.contains("(?i)rotary"))
      .then(pl.lit("rotary"))
    .otherwise(pl.col("model_engine_type"))
    .alias("model_engine_type")
)
    df = df.with_columns(
    pl.when(pl.col("model_drive").str.contains("(?i)null|not available"))
      .then(pl.lit(None))
    .when(pl.col("model_drive").str.contains("(?i)^awd$|all wheel drive"))
      .then(pl.lit("awd"))
    .when(pl.col("model_drive").str.contains("(?i)^4wd$|four wheel drive"))
      .then(pl.lit("4wd"))
    .when(pl.col("model_drive").str.contains("(?i)^front$|front wheel driv"))
      .then(pl.lit("fwd"))
    .when(pl.col("model_drive").str.contains("(?i)^rear$|rear wheel drive"))
      .then(pl.lit("rwd"))
    .otherwise(pl.col("model_drive").str.to_lowercase())
    .alias("model_drive")
)
    df = df.with_columns(
    (pl.col("model_engine_power_ps") / pl.col("engine_displacement_cc")).alias("power_density")
)

    # Fix negative vehicle_age values before dropping model_year
    if "vehicle_age" in df.columns and "model_year" in df.columns:
        df = df.with_columns([
            pl.when((pl.col("vehicle_age") < 0) & (pl.col("model_year") == 2019)).then(1)
            .when((pl.col("vehicle_age") < 0) & (pl.col("model_year") == 2020)).then(0)
            .otherwise(pl.col("vehicle_age"))
            .alias("vehicle_age")
        ])

    # Drop unnecessary columns (after vehicle_age fix)
    columns_to_drop = [
        "trim", "spec_model_id", "brand_right",
        "model_make_id", "model_name", "model_trim", "model_year_right",
        "model_body", "model_engine_cc", "model_transmission_type",
        "model_wheelbase_mm", "model_engine_compression", "model_engine_power_ps"
        "engine_displacement_cc", "model_engine_cyl", "model_engine_torque_nm", "model_year", "msrp",
        "model_engine_valves_per_cyl", "model_engine_position"
    ]
    columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    df_clean = df.drop(columns_to_drop)

    # Consolidate body_class
    if "body_class" in df_clean.columns:
        df_clean = df_clean.with_columns([pl.when(pl.col("body_class").is_in(["other", "sports / convertible", "van / minivan"]))
      .then(pl.lit("other"))
      .otherwise(pl.col("body_class"))
      .alias("body_class")
        ])



    # Consolidate model_drive
    if "model_drive" in df_clean.columns:
        df_clean = df_clean.with_columns([
           pl.when(pl.col("model_drive").is_in(["4wd", "awd", "rwd"]))
      .then(pl.lit("other"))
      .otherwise(pl.col("model_drive"))
      .alias("model_drive")
      ])


    #  Consolidate fuel_type
    if "fuel_type" in df_clean.columns:
        df_clean = df_clean.with_columns([
            pl.when(pl.col("fuel_type").is_in([
        "flexible fuel vehicle (ffv)",
        "hybrid/electric",
        "other"
    ])).then(pl.lit("other"))
    .otherwise(pl.col("fuel_type"))
    .alias("fuel_type")])

    # Drop rows with missing values
    before_na = df_clean.height
    # Drop rows where there are missing values in any column except model_weight_kg
    df_clean = df_clean[df_clean.drop(columns='model_weight_kg').notna().all(axis=1)]
    after_na = df_clean.height
    print(f"Dropped {before_na - after_na} rows with missing values")

    #  Drop exact duplicates
    before = df_clean.height
    # List of columns to check for duplicates (excluding 'market_model_id')
    columns_to_check = [col for col in df_clean.columns if col != "market_model_id"]

    # Drop duplicates based on all columns except 'market_model_id'
    df_clean = df_clean.unique(subset=columns_to_check)
    after = df_clean.height
    print(f"Dropped {before - after} duplicate rows")
    df=df_clean.to_pandas()
    return df

def main():
    """Example usage of the clean_merged_data function."""
    try:
        cleaned_df = clean_merged_data()
        print(f"Cleaned dataset shape: {cleaned_df.shape}")
        cleaned_df.write_csv("final_dataset.csv")
        print("Cleaned dataset saved to 'final_dataset.csv'")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
