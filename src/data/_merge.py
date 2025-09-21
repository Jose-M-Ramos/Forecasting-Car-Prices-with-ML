import polars as pl
import pandas as pd
import pyarrow as pa
import os

from src.data._load_data import load_data
from rapidfuzz import fuzz, process
from data._matching import robust_model_match_minimal


def prepare_specifications():
    """Load and prepare the specifications dataset."""
    specifications = load_data("Carquery_API_2003-2020.csv")
    
    # Identify columns with string data type (Utf8 in Polars)
    string_columns = [name for name, dtype in specifications.schema.items() if dtype == pl.Utf8]
    
    # Convert each string column to lowercase
    specifications = specifications.with_columns([
        pl.col(col).str.to_lowercase() for col in string_columns
    ])
    
    # Trim whitespace from all string columns
    specifications = specifications.with_columns([
        pl.col(col).str.strip_chars() for col, dtype in zip(specifications.columns, specifications.dtypes) if dtype == pl.Utf8
    ])
    
    columns_to_drop = [
        "model_engine_bore_mm", "model_engine_stroke_mm", "model_engine_power_rpm",
        "model_engine_torque_rpm", "model_top_speed_kph", "model_0_to_100_kph",
        "model_co2", "model_seats", "model_length_mm", "model_width_mm",
        "model_height_mm","model_engine_fuel","model_doors", "model_sold_in_us",
        "model_make_display", "make_display", "make_country",
        "model_lkm_hwy", "model_lkm_mixed", "model_lkm_city"
    ]
    return specifications.drop(columns_to_drop)


def prepare_markets():
    """Load and prepare the markets dataset."""
    markets = pl.read_csv("cleaned_dataset.csv")
    
    markets = markets.with_columns(
        pl.arange(1, markets.height + 1).alias("market_model_id")
    )
    
    # Trim whitespace from all string columns
    markets = markets.with_columns([
        pl.col(col).str.strip_chars() for col, dtype in zip(markets.columns, markets.dtypes) if dtype == pl.Utf8
    ])
    
    return markets


def create_matched_pairs(markets, specifications):
    """Create matched pairs between markets and specifications datasets."""
    brands = ["bmw", "chevrolet", "dodge", "ford", "honda", "hyundai", "jeep", "nissan", "subaru", "toyota", "volkswagen"]
    matched_list = []
    
    for brand in brands:
        print(f"\n Processing brand: {brand}")
        
        matched, _, _ = robust_model_match_minimal(
            markets,
            specifications,
            brand=brand,
            start_year=2003,
            end_year=2020
        )
        
        matched = matched.with_columns(pl.lit(brand).alias("brand"))  # optional: track brand
        matched_list.append(matched)
    
    # Combine all ID pairs into a single DataFrame
    return pl.concat(matched_list)


def merge():
    """
    Merge the markets, specifications, and matched pairs DataFrames.
    
    Returns:
        pl.DataFrame: The merged dataset
    """
    # Prepare datasets
    specifications = prepare_specifications()
    markets = prepare_markets()
    
    # Create matched pairs
    matched_pairs_df = create_matched_pairs(markets, specifications)
    
    # Preview the result
    print("\nAll matched ID pairs:")
    print(matched_pairs_df.head())
    print(f"Matched pairs: {matched_pairs_df.height}")
    
    # Merge market info
    markets_matched = markets.join(matched_pairs_df, on="market_model_id", how="inner")
    
    # Merge spec info
    final_df = markets_matched.join(specifications, left_on="spec_model_id", right_on="model_id", how="inner")
    
    return final_df


if __name__ == "__main__":
    # Example usage of the merge function
    final_df = merge()
    
    # Create raw_data directory if it doesn't exist
    raw_data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "raw_data")
    os.makedirs(raw_data_dir, exist_ok=True)
    
    # Save the final result as CSV in the raw_data directory
    output_path = os.path.join(raw_data_dir, "merged_dataset.csv")
    final_df.write_csv(output_path)
    print(f"\nFinal DataFrame saved to '{output_path}'")

