import polars as pl
from pathlib import Path


def _initial_setup_and_basic_cleaning(df: pl.DataFrame) -> pl.DataFrame:
    """Performs initial setup: lowercase conversion, missing value standardization, and null column removal."""
    print("Step 1: Performing initial setup and basic cleaning...")
    # Convert string columns to lowercase
    string_columns = [name for name, dtype in df.schema.items() if dtype == pl.Utf8]
    df = df.with_columns([pl.col(col).str.to_lowercase() for col in string_columns])
    print("  - Converted string columns to lowercase.")

    # Define and handle various missing value representations
    missing_values = ["n/a", "n.a.", "na", "nan", "null", "-", "--", "missing", "none"]
    df = df.with_columns([
        pl.when(pl.col(col).str.strip().is_in(missing_values))
        .then(pl.lit(None).cast(pl.Utf8))
        .otherwise(pl.col(col))
        .alias(col)
        for col in string_columns
    ])
    print(f"  - Standardized missing values using: {missing_values}")

    # Drop columns that are 100% null
    num_rows = df.height
    df_null_counts = df.select([pl.col(c).is_null().sum().alias(c) for c in df.columns])
    null_counts = dict(zip(df.columns, df_null_counts.row(0)))
    empty_cols = [col for col, cnt in null_counts.items() if cnt == num_rows]
    if empty_cols:
        df = df.drop(empty_cols)
        print(f"  - Dropped {len(empty_cols)} columns that were 100% null: {empty_cols}")
    else:
        print("  - No columns found to be 100% null.")
    return df

def _remove_irrelevant_redundant_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Removes predefined irrelevant, low-variance, or redundant columns."""
    print("Step 2: Removing irrelevant and redundant columns...")
    # Drop specified non-relevant columns (as defined in the previous version)
    columns_to_drop_initial = [
        'vf_ABS', 'vf_ActiveSafetySysNote', 'vf_AdaptiveCruiseControl',
        'vf_AdaptiveDrivingBeam', 'vf_AdaptiveHeadlights', 'vf_AdditionalErrorText',
        'vf_AirBagLocCurtain', 'vf_AirBagLocFront', 'vf_AirBagLocKnee',
        'vf_AirBagLocSeatCushion', 'vf_AirBagLocSide', 'vf_AutoReverseSystem',
        'vf_AutomaticPedestrianAlertingSound', 'vf_Axles', 'vf_AxleConfiguration',
        'vf_BasePrice', 'vf_BatteryA', 'vf_BatteryCells', 'vf_BatteryInfo', 'vf_BatteryKWh',
        'vf_BatteryKWh_to', 'vf_BatteryPacks', 'vf_BatteryType', 'vf_BatteryV', 'vf_BedLengthIN',
        'vf_BedType', 'vf_BlindSpotMon', 'vf_BodyCabType', 'vf_BrakeSystemDesc',
        'vf_BrakeSystemType', 'vf_CAN_AACN', 'vf_CIB', 'vf_CoolingType', 'vf_CurbWeightLB',
        'vf_DaytimeRunningLight', 'vf_DestinationMarket', 'vf_ChargerLevel',
        'vf_ChargerPowerKW', 'vf_Doors', 'vf_DriverAssist', 'vf_DriveType', 'vf_DynamicBrakeSupport',
        'vf_EDR', 'vf_ESC', 'vf_EngineConfiguration', 'vf_EngineCycles', 'vf_EngineHP', 'vf_EngineKW',
        'vf_EngineModel', 'vf_EntertainmentSystem', 'vf_EVDriveUnit', 'vf_ForwardCollisionWarning',
        'vf_FuelInjectionType', 'vf_GVWR', 'interiorColor', 'vf_KeylessIgnition',
        'vf_LaneDepartureWarning', 'vf_LaneKeepSystem', 'vf_LowerBeamHeadlampLightSource', 'vf_MakeID',
        'vf_Manufacturer', 'vf_ManufacturerId', 'vf_ModelID', 'vf_NCSANote',
        'vf_Note', 'vf_OtherEngineInfo', 'vf_OtherRestraintSystemInfo',
        'vf_ParkAssist', 'vf_PedestrianAutomaticEmergencyBraking', 'vf_PlantCity',
        'vf_PlantCompanyName', 'vf_PlantState', 'vf_PossibleValues', 'vf_Pretensioner',
        'vf_RearCrossTrafficAlert', 'vf_RearVisibilitySystem', 'vf_SAEAutomationLevel',
        'vf_SeatBeltsAll', 'vf_SeatRows', 'vf_Seats', 'vf_SemiautomaticHeadlampBeamSwitching',
        'vf_Series', 'vf_Series2', 'vf_SteeringLocation', 'stockNum', 'vf_SuggestedVIN',
        'vf_TPMS', 'vf_TopSpeedMPH', 'vf_TrackWidth', 'vf_TractionControl', 'vf_TransmissionSpeeds',
        'vf_TransmissionStyle', 'vf_Trim2', 'vf_Turbo', 'vf_ValveTrainDesign', 'vf_WheelBaseLong',
        'vf_WheelBaseShort', 'vf_WheelBaseType', 'vf_WheelSizeFront', 'vf_WheelSizeRear',
        'vf_Wheels', 'vf_Windows',
        'vf_EngineCylinders' # Keep EngineCylinders drop here based on original notebook logic
    ]
    existing_cols_to_drop = [col for col in columns_to_drop_initial if col in df.columns]
    df = df.drop(existing_cols_to_drop)
    print(f"  - Dropped {len(existing_cols_to_drop)} specified non-relevant columns.")

    # Drop redundant VIN, Make, Model columns if they exist
    redundant_cols = ['vf_VIN', 'vf_Make', 'vf_Model']
    existing_redundant = [col for col in redundant_cols if col in df.columns]
    if existing_redundant:
        df = df.drop(existing_redundant)
        print(f"  - Dropped redundant check columns: {existing_redundant}")
    return df

def _filter_by_vehicle_type(df: pl.DataFrame) -> pl.DataFrame:
    """Filters out unwanted vehicle types and drops related columns."""
    print("Step 3: Filtering by vehicle type...")
    rows_before_veh_filter = df.height
    vehicle_types_to_exclude = ["incomplete vehicle", "bus", "null", "motorcycle", "trailer", "low speed vehicle (lsv)", "truck "]

    if 'vf_VehicleType' in df.columns:
        df = df.filter(
            ~pl.col("vf_VehicleType").str.to_lowercase().is_in(vehicle_types_to_exclude) &
            pl.col("vf_VehicleType").is_not_null()
        )
        rows_dropped = rows_before_veh_filter - df.height
        print(f"  - Filtered out vehicle types: {vehicle_types_to_exclude}. Dropped {rows_dropped} rows.")

        # Drop vehicle-type specific columns
        vehicle_specific_cols_to_drop = [
            'vf_BusFloorConfigType', 'vf_BusType', 'vf_MotorcycleSuspensionType',
            'vf_CustomMotorcycleType', 'vf_MotorcycleChassisType', 'vf_OtherMotorcycleInfo',
            'vf_TrailerBodyType', 'vf_TrailerType', 'vf_TrailerLength',
            'vf_OtherTrailerInfo', 'vf_VehicleType'
        ]
        existing_veh_specific_cols = [col for col in vehicle_specific_cols_to_drop if col in df.columns]
        df = df.drop(existing_veh_specific_cols)
        print(f"  - Dropped vehicle-type specific columns: {existing_veh_specific_cols}")
    else:
        print("  - Column 'vf_VehicleType' not found, skipping vehicle type filtering.")
    return df

def _filter_by_brand_and_year(df: pl.DataFrame) -> pl.DataFrame:
    """Filters out rare brands and years outside the desired range."""
    print("Step 4: Filtering by brand and year...")
    # Remove rare brands (keep >= 3% observation count)
    if 'brandName' in df.columns:
        rows_before_brand_filter = df.height
        total_obs = df.height
        if total_obs > 0:
             brand_counts = (
                 df.group_by("brandName")
                 .agg(pl.count().alias("count"))
                 .with_columns((pl.col("count") * 100 / total_obs).alias("pct_obs"))
             )
             brands_to_keep = brand_counts.filter(pl.col("pct_obs") >= 3.0)["brandName"].to_list()
             df = df.filter(pl.col("brandName").is_in(brands_to_keep))
             rows_dropped = rows_before_brand_filter - df.height
             print(f"  - Kept {len(brands_to_keep)} brands with >= 3% observations. Dropped {rows_dropped} rows.")
        else:
            print("  - Skipping brand filtering due to zero observations.")
    else:
        print("  - Column 'brandName' not found, skipping brand filtering.")

    # Keep only years 2003 through 2021
    if 'vf_ModelYear' in df.columns:
        rows_before_year_filter = df.height
        df = df.filter(
            (pl.col("vf_ModelYear") >= 2003) & (pl.col("vf_ModelYear") <= 2021)
        )
        rows_dropped = rows_before_year_filter - df.height
        print(f"  - Kept model years between 2003 and 2021. Dropped {rows_dropped} rows.")
    else:
        print("  - Column 'vf_ModelYear' not found, skipping year filtering.")
    return df

def _clean_vehicle_color(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans, standardizes, and imputes the 'color' column."""
    if 'color' not in df.columns:
        print("Step 5: Skipping color cleaning ('color' column not found).")
        return df

    print("Step 5: Cleaning and imputing 'color' column...")
    # --- Standardization ---
    df = df.with_columns(
        pl.when(pl.col("color").str.to_lowercase().str.contains("black")).then(pl.lit("black"))
        .when(pl.col("color").str.to_lowercase().str.contains("white")).then(pl.lit("white"))
        .when(pl.col("color").str.to_lowercase().str.contains("blue")).then(pl.lit("blue"))
        .when(pl.col("color").str.to_lowercase().str.contains("red")).then(pl.lit("red"))
        .when(pl.col("color").str.to_lowercase().str.contains("gray|silver")).then(pl.lit("gray/silver")) # Combined gray/silver
        .otherwise(pl.col("color"))
        .alias("color")
    )
    # Specific detailed colors (combined mapping)
    black_list = ["ebony twilight metallic", "obsidian", "ebony twilight", "caviar", "charcoal", "nightfall mica", "ebony", "java", "java metallic", "kona coffee metallic", "kona coffee", "dark charcoal pearlcoat", "midnight"]
    white_list = ["blizzard pearl", "fresh powder", "pearl", "iridescent pearl tricoat", "starfire pearl", "wind chill pearl", "platinum ice tricoat", "glacier", "glacier metallic", "winter frost pearl", "glacier pearl", "champagne frost pearl", "ivory 3-coat"]
    blue_list = ["galactic aqua mica", "stormy sea", "parisian night pearl", "deep cerulean", "still night pearl", "sapphire"]
    red_list = ["ruby flare pearl", "maroon", "sangria", "burgundy", "scarlet ember tintcoat", "scarlet ember", "dark cherry pearl", "burgundy velvet tinted", "palatial ruby", "molten lava pearl", "ooh la la rouge mica", "crimson pearl", "ruby wine", "molten lava", "sizzling crimson mica", "scarlet", "burgundy velvet metallic tinted cle", "deep scarlet pearl", "ruby", "dark cherry"]
    gray_silver_list = ["gun metallic", "magnetic", "granite crystal", "granite crystal metallic clearcoat", "modern steel metallic", "modern steel", "magnetic metallic", "tungsten", "tungsten metallic", "granite pearlcoat", "grey", "platinum graphite", "granite", "gun", "graphite shadow", "billet", "billet clearcoat", "granite crystal metallic clear", "dark graphite", "polished metal metallic", "iridium metallic", "slate metallic", "pepperdust metallic", "liquid platinum", "satin steel metallic", "graphite", "dark slate", "metal", "steel metallic clearcoat", "granite pearl-coat exterior paint", "dark granite metallic", "granite crystal clearcoat metallic", "iron frost", "smoke", "titanium metallic", "corris grey", "light pewter metallic", "dark slate metallic", "mineral grey metallic", "granite crystal metallic clear coat ex", "titanium", "slate", "graphite metallic", "dark graphite metallic", "quartz", "pepperdust", "selenite grey metallic", "polished metal", "maximum steel metallic clear", "iridium", "satin steel", "gunmetal metallic", "gunmetal", "maximum steel", "graphite luster metallic", "steel graphite", "platinum metallic", "pewter", "smoke metallic", "shadow", "billet clear-coat exterior paint", "mineral grey", "dark granite", "tectonic", "pacific pewter", "smoky granite mica", "granite clearcoat", "metallic slate", "luxe metallic"]

    df = df.with_columns(
        pl.when(pl.col("color").str.to_lowercase().is_in(black_list)).then(pl.lit("black"))
        .when(pl.col("color").str.to_lowercase().is_in(white_list)).then(pl.lit("white"))
        .when(pl.col("color").str.to_lowercase().is_in(blue_list)).then(pl.lit("blue"))
        .when(pl.col("color").str.to_lowercase().is_in(red_list)).then(pl.lit("red"))
        .when(pl.col("color").str.to_lowercase().is_in(gray_silver_list)).then(pl.lit("gray/silver"))
        .when(pl.col("color").str.to_lowercase() == "unknown").then(pl.lit(None)) # Handle 'unknown'
        .otherwise(pl.col("color"))
        .alias("color")
    )
    # Assign remaining non-null colors to 'other'
    classified_colors = ["gray/silver", "white", "blue", "red", "black"]
    df = df.with_columns(
        pl.when(pl.col("color").is_not_null() & ~pl.col("color").is_in(classified_colors))
        .then(pl.lit("other"))
        .otherwise(pl.col("color"))
        .alias("color")
    )
    print("  - Standardized color values.")

    # --- Imputation ---
    # Impute missing colors by VIN priority
    if 'vin' in df.columns:
         df = df.with_columns(
             pl.when(pl.col("color").is_not_null() & (pl.col("color") != "other")).then(1)
             .when(pl.col("color") == "other").then(2)
             .otherwise(3)
             .alias("color_priority")
         )
         df_valid_colors = df.filter(pl.col("color").is_not_null())
         # Handle potential empty df_valid_colors
         if df_valid_colors.height > 0:
             df_min_priority = df_valid_colors.group_by("vin").agg(pl.col("color_priority").min().alias("min_priority"))
             df_best_color = df_min_priority.join(
                     df_valid_colors.select(["vin", "color", "color_priority"]),
                     left_on=["vin", "min_priority"],
                     right_on=["vin", "color_priority"],
                     how="left"
                 ).select(["vin", "color"]).rename({"color": "filled_color"}).unique(subset=["vin"], keep='first')

             df = df.join(df_best_color, on="vin", how="left").with_columns(
                 pl.when(pl.col("color").is_null())
                 .then(pl.col("filled_color"))
                 .otherwise(pl.col("color"))
                 .alias("color")
             ).drop(["filled_color", "color_priority"])
             print("  - Imputed missing colors based on VIN priority.")
         else:
            # If no valid colors exist, just drop priority column
            if "color_priority" in df.columns: df = df.drop("color_priority")
            print("  - Skipping VIN priority imputation (no valid colors found).")
    else:
         print("  - Skipping VIN priority imputation ('vin' column not found).")

    # Impute remaining missing colors by group mode (brand, model, year)
    missing_before_mode_impute = df.filter(pl.col("color").is_null()).height
    group_cols_mode = ["brandName", "modelName", "vf_ModelYear"]
    if missing_before_mode_impute > 0 and all(c in df.columns for c in group_cols_mode):
        color_mode_df = (
            df
            .filter(pl.col("color").is_not_null())
            .group_by(group_cols_mode + ["color"])
            .agg(pl.count().alias("count"))
            .with_columns(
                pl.col("count").sum().over(group_cols_mode).alias("total_group_count")
            )
            .filter(pl.col("total_group_count") >= 5) # Only impute if group has enough data
            .with_columns(
                pl.col("count").rank("dense", descending=True).over(group_cols_mode).alias("rank")
            )
            .filter(pl.col("rank") == 1) # Keep top-ranked color(s)
            .select(group_cols_mode + [pl.col("color").alias("most_common_color")])
            .unique(subset=group_cols_mode, keep='first') # Ensure one mode per group
        )

        if color_mode_df.height > 0: # Check if any modes were found
            df = df.join(color_mode_df, on=group_cols_mode, how="left")
            df = df.with_columns(
                pl.when(pl.col("color").is_null() & pl.col("most_common_color").is_not_null())
                .then(pl.col("most_common_color"))
                .otherwise(pl.col("color"))
                .alias("color")
            )
            # Drop helper only if it was added
            if "most_common_color" in df.columns:
                 df = df.drop("most_common_color")
            imputed_count = missing_before_mode_impute - df.filter(pl.col("color").is_null()).height
            print(f"  - Imputed {imputed_count} missing colors using group mode (brand/model/year).")
        else:
             print("  - Skipping group mode imputation for color (no suitable groups found).")

    elif missing_before_mode_impute > 0:
        print("  - Skipping group mode imputation for color (required grouping columns missing).")


    # Drop remaining observations with missing 'color'
    missing_after_impute = df.filter(pl.col("color").is_null()).height
    if missing_after_impute > 0:
        df = df.filter(pl.col("color").is_not_null())
        print(f"  - Dropped {missing_after_impute} observations with remaining null 'color' values.")
    return df

def _create_age_feature(df: pl.DataFrame) -> pl.DataFrame:
    """Creates the 'age_at_sale' feature."""
    if 'lastSeen' in df.columns and 'vf_ModelYear' in df.columns:
        print("Step 6: Creating 'age_at_sale' feature...")
        try:
            # Ensure lastSeen is Date type
            if df.select("lastSeen").dtypes[0] != pl.Date:
                 df = df.with_columns(
                     pl.col("lastSeen").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("lastSeen")
                 )
            # Ensure vf_ModelYear is numeric
            if not df.select("vf_ModelYear").dtypes[0].is_numeric():
                 df = df.with_columns(
                     pl.col("vf_ModelYear").cast(pl.Int64, strict=False).alias("vf_ModelYear")
                 )

            df = df.with_columns(
                (pl.col("lastSeen").dt.year() - pl.col("vf_ModelYear")).alias("age_at_sale")
            )
            print("  - Created 'age_at_sale'.")
        except Exception as e:
            print(f"  - Error creating 'age_at_sale': {e}. Skipping.")
    else:
        print("Step 6: Skipping 'age_at_sale' creation (columns 'lastSeen' or 'vf_ModelYear' missing).")
    return df

def _clean_mileage(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans, imputes, and handles outliers for the 'mileage' column, aligning with notebook logic."""
    mileage_deps = ['mileage', 'isNew', 'vin']
    opt_deps = ['lastSeen', 'dealerID']
    if not all(c in df.columns for c in mileage_deps):
        print("Step 7: Skipping mileage cleaning (required columns 'mileage', 'isNew', 'vin' not found).")
        return df
    print("Step 7: Cleaning and imputing 'mileage'...")
    df = df.with_columns(pl.col('mileage').cast(pl.Float64, strict=False))
    if df.select('isNew').dtypes[0].is_numeric():
         df = df.with_columns(pl.col('isNew').cast(pl.Boolean, strict=False).alias('isNew'))
    elif df.select('isNew').dtypes[0] != pl.Boolean:
         print("  - Warning: 'isNew' column is not numeric or boolean. Mileage cleaning might be affected.")
    df = df.with_columns(
        pl.when(pl.col("isNew") == True).then(pl.lit(0.0)).otherwise(pl.col("mileage")).alias("mileage")
    )
    print("  - Set mileage to 0 for new vehicles.")
    grouping_cols_consistency = ['vin', 'isNew']
    if 'dealerID' in df.columns:
        grouping_cols_consistency.insert(0, 'dealerID')
        print("  - Using 'dealerID' for mileage consistency check.")
    else:
        print("  - 'dealerID' not found, using 'vin', 'isNew' for mileage consistency check.")
    if 'lastSeen' in df.columns:
        try:
            if df.select("lastSeen").dtypes[0] != pl.Date:
                 df = df.with_columns(pl.col("lastSeen").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("lastSeen"))
            df = df.sort("lastSeen", descending=True)
            print("  - Sorted by 'lastSeen' for determining latest mileage.")
        except Exception as e:
            print(f"  - Warning: Could not sort by 'lastSeen' ({e}). Latest mileage might be arbitrary within group.")
    mileage_consistency_agg = df.group_by(grouping_cols_consistency).agg(
        pl.col("mileage").n_unique().alias("distinct_mileage_count"),
        pl.col("mileage").first().alias("latest_mileage")
    )
    df = df.join(mileage_consistency_agg, on=grouping_cols_consistency, how="left")
    df = df.with_columns(
        pl.when((pl.col("distinct_mileage_count") > 1) & (pl.col("isNew") == False))
        .then(pl.col("latest_mileage")).otherwise(pl.col("mileage")).alias("mileage")
    )
    cols_to_drop_consistency = ["latest_mileage", "distinct_mileage_count"]
    df = df.drop([col for col in cols_to_drop_consistency if col in df.columns])
    print("  - Applied mileage consistency check (using latest value for inconsistent used cars).")
    vin_isnew_stats = (df.filter((pl.col("mileage").is_not_null()) & (pl.col("isNew") == False))
                       .group_by(["vin", "isNew"])
                       .agg(pl.median("mileage").filter(pl.col("mileage") > 0).alias("median_vin_mileage_nonzero"),
                            pl.min("mileage").alias("min_vin_mileage"),
                            pl.col("mileage").filter(pl.col("mileage") > 0).is_not_null().sum().alias("count_nonzero_mileage"),
                            pl.col("mileage").filter(pl.col("mileage") == 0).is_not_null().sum().alias("count_zero_mileage")))
    vin_isnew_needs_impute = (vin_isnew_stats
                              .filter((pl.col("count_zero_mileage") > 0) & (pl.col("count_nonzero_mileage") > 0) & (pl.col("isNew") == False))
                              .select(["vin", "isNew", pl.col("median_vin_mileage_nonzero").alias("median_vin_mileage")]))
    if vin_isnew_needs_impute.height > 0:
        df = df.join(vin_isnew_needs_impute, on=["vin", "isNew"], how="left")
        df = df.with_columns(
            pl.when((pl.col("median_vin_mileage").is_not_null()) & (pl.col("mileage") == 0) & (pl.col("isNew") == False))
            .then(pl.col("median_vin_mileage")).otherwise(pl.col("mileage")).alias("mileage"))
        if "median_vin_mileage" in df.columns: df = df.drop("median_vin_mileage")
        print("  - Imputed zero mileage values for used vehicles using VIN-level median where applicable.")
    else:
        print("  - Skipping zero mileage imputation (no cases found needing it based on notebook logic).")
    rows_before_mileage_filter = df.height
    df = df.filter(pl.col("mileage") <= 200_000)
    rows_dropped = rows_before_mileage_filter - df.height
    if rows_dropped > 0: print(f"  - Dropped {rows_dropped} rows with mileage > 200,000.")
    print("  - Mileage cleaning finished.")
    return df


def _handle_duplicates_and_final_drops(df: pl.DataFrame) -> pl.DataFrame:
    """Handles intermediate duplicate removal and final column drops."""
    print("Step 8: Handling intermediate duplicates and final column drops...")
    # Drop helper/unnecessary columns explicitly mentioned in the notebook snippet
    cols_to_drop_final = ['dealerID', 'firstSeen', 'lastSeen']
    existing_cols_to_drop = [col for col in cols_to_drop_final if col in df.columns]
    if existing_cols_to_drop:
        df = df.drop(existing_cols_to_drop)
        print(f"  - Dropped unnecessary columns: {existing_cols_to_drop}")

    # Drop duplicate observations (as per PDF step after dropping dealerID etc. p.22 [cite: 115])
    rows_before_duplicates = df.height
    df = df.unique(keep='first')
    rows_dropped = rows_before_duplicates - df.height
    if rows_dropped > 0:
        print(f"  - Dropped {rows_dropped} intermediate duplicate observations.")

    # Drop VIN column (based on notebook snippet p.22 [cite: 116])
    if 'vin' in df.columns:
        df = df.drop("vin")
        print("  - Dropped 'vin' column.")
    else:
        print("  - 'vin' column already dropped or missing.")

    return df
# ============================================================


def _clean_and_winsorize_prices(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans invalid entries, handles outliers using winsorization for price columns, matching notebook logic."""
    print("Step 9: Cleaning and winsorizing prices (askPrice, msrp)...")
    price_cols = ['askPrice', 'msrp']
    # Use original names as renaming happens in _final_adjustments
    grouping_cols = ["brandName", "modelName", "vf_ModelYear", "isNew"]

    if not all(c in df.columns for c in grouping_cols):
        print("  - Skipping price cleaning (required grouping columns missing).")
        return df
    else:
        print(f"  - Using grouping columns: {grouping_cols}")

    # Ensure isNew is boolean for grouping consistency if it exists and is numeric
    if 'isNew' in df.columns and df.select('isNew').dtypes[0].is_numeric():
         df = df.with_columns(pl.col('isNew').cast(pl.Boolean, strict=False).alias('isNew'))

    for price_col in price_cols:
        if price_col in df.columns:
            print(f"  - Processing '{price_col}'...")
            # Ensure numeric type
            df = df.with_columns(pl.col(price_col).cast(pl.Float64, strict=False))

            # --- Filter, Impute, Winsorize based on Notebook Snippet ---
            # 1. Filter out fundamentally invalid prices (keep placeholders like 0 for now)
            df_filtered_initial = df.filter(
                (pl.col(price_col) > 0) & (pl.col(price_col) < 2_147_483_647) & pl.col(price_col).is_not_null()
            )
            rows_removed = df.height - df_filtered_initial.height
            if rows_removed > 0:
                print(f"    - Temporarily filtered {rows_removed} rows with invalid initial {price_col} for median calculation.")

            # 2. Compute median on valid prices
            median_prices = (
                df_filtered_initial # Use the filtered data for median calc
                .group_by(grouping_cols)
                .agg(pl.median(price_col).alias(f"median_{price_col}"))
                .filter(pl.col(f"median_{price_col}").is_not_null()) # Ensure median was calculable
            )

            # 3. Inner join original df with medians - keeps only rows where median exists for the group
            rows_before_join = df.height
            df = df.join(median_prices, on=grouping_cols, how="inner")
            rows_after_join = df.height
            print(f"    - Inner joined with group medians. Rows changed from {rows_before_join} to {rows_after_join}.")

            # 4. Impute placeholders (0 or large int) using the group median (as per snippet)
            df = df.with_columns(
                pl.when((pl.col(price_col) == 0) | (pl.col(price_col) == 2_147_483_647))
                .then(pl.col(f"median_{price_col}"))
                .otherwise(pl.col(price_col))
                .alias(price_col)
            )
            # Median column is kept for now as it's needed for stats calc

            # 5. Recalculate stats (median, std) on the potentially imputed data
            # We reuse the median column joined earlier and calculate std
            price_stats = (
                df # Use the imputed dataframe
                .group_by(grouping_cols)
                .agg([
                    # Median is already joined as median_{price_col}
                    pl.std(price_col).alias(f"std_{price_col}"),
                ])
                .with_columns(pl.col(f"std_{price_col}").fill_null(0)) # Fill null std dev with 0
            )

            # 6. Inner join with stats - should not lose rows if std calculable
            df = df.join(price_stats, on=grouping_cols, how="inner") # Inner join as per snippet logic

            # 7. Winsorize
            # Check if stats columns exist before calculating bounds
            median_col_name = f"median_{price_col}"
            std_col_name = f"std_{price_col}"
            if median_col_name in df.columns and std_col_name in df.columns:
                df = df.with_columns([
                    (pl.col(median_col_name) - 2 * pl.col(std_col_name)).alias("lower_bound"),
                    (pl.col(median_col_name) + 2 * pl.col(std_col_name)).alias("upper_bound"),
                ])

                df = df.with_columns(
                    pl.when((pl.col(std_col_name) > 0) & (pl.col(price_col) < pl.col("lower_bound")))
                    .then(pl.col("lower_bound"))
                    .when((pl.col(std_col_name) > 0) & (pl.col(price_col) > pl.col("upper_bound")))
                    .then(pl.col("upper_bound"))
                    .otherwise(pl.col(price_col))
                    .alias(price_col)
                )
                # Drop temporary columns
                cols_to_drop_stats = [median_col_name, std_col_name, "lower_bound", "upper_bound"]
                df = df.drop([col for col in cols_to_drop_stats if col in df.columns])
                print(f"    - Winsorized '{price_col}'.")
            else:
                 print(f"    - Skipping winsorization calculation for '{price_col}' (median/std columns not found after join).")

            # --- Final Outlier Filtering ---
            rows_before_final_filter = df.height
            cond = (pl.col(price_col) < 100) | (pl.col(price_col) > 500_000) | pl.col(price_col).is_null()
            df = df.filter(~cond) # Keep rows where condition is NOT true
            rows_dropped_final = rows_before_final_filter - df.height
            if rows_dropped_final > 0:
                 print(f"    - Dropped {rows_dropped_final} final outlier rows for '{price_col}' (< 100 or > 500,000 or null).")
        else:
             print(f"  - Skipping '{price_col}' (column not found).")
    return df

def _clean_displacement_and_fuel(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans displacement and fuel type columns."""
    print("Step 10: Cleaning displacement and fuel type...")
    # Clean Displacement
    displacement_cols = ["vf_DisplacementCC", "vf_DisplacementCI", "vf_DisplacementL"]
    existing_disp_cols = [col for col in displacement_cols if col in df.columns]
    if "vf_DisplacementCC" in existing_disp_cols:
        cols_to_drop_disp = [col for col in ["vf_DisplacementCI", "vf_DisplacementL"] if col in existing_disp_cols]
        if cols_to_drop_disp:
            df = df.drop(cols_to_drop_disp)
            print(f"  - Dropped redundant displacement columns: {cols_to_drop_disp}")

        # Drop rows with missing vf_DisplacementCC
        missing_before = df.filter(pl.col("vf_DisplacementCC").is_null()).height
        if missing_before > 0:
            df = df.filter(pl.col("vf_DisplacementCC").is_not_null())
            print(f"  - Dropped {missing_before} rows with missing 'vf_DisplacementCC'.")
        # Ensure numeric type after filtering nulls
        if "vf_DisplacementCC" in df.columns:
             df = df.with_columns(pl.col("vf_DisplacementCC").cast(pl.Float64, strict=False))
    else:
        print("  - Skipping displacement cleaning ('vf_DisplacementCC' not found).")

    # Clean Fuel Type
    if 'vf_FuelTypePrimary' in df.columns:
        cond_hybrid = pl.lit(False)
        if 'vf_ElectrificationLevel' in df.columns:
            cond_hybrid = cond_hybrid | pl.col('vf_ElectrificationLevel').is_not_null()
        cond_hybrid = cond_hybrid | (pl.col('vf_FuelTypePrimary').str.to_lowercase() == "electric")
        if 'vf_FuelTypeSecondary' in df.columns:
            cond_hybrid = cond_hybrid | (pl.col('vf_FuelTypeSecondary').str.to_lowercase() == "electric")

        df = df.with_columns(
            pl.when(cond_hybrid).then(pl.lit("hybrid/electric"))
            .otherwise(pl.col("vf_FuelTypePrimary")).alias("vf_FuelTypePrimary")
        )
        # Standardize remaining types
        valid_fuel_types = ["flexible fuel vehicle (ffv)", "gasoline", "hybrid/electric"]
        df = df.with_columns(
             pl.when(pl.col("vf_FuelTypePrimary").str.to_lowercase().is_in(valid_fuel_types))
            .then(pl.col("vf_FuelTypePrimary"))
             .when(pl.col("vf_FuelTypePrimary").is_not_null())
            .then(pl.lit("other"))
            .otherwise(pl.lit(None))
            .alias("vf_FuelTypePrimary")
        )
        print("  - Cleaned fuel types.")
        # Drop redundant columns
        fuel_cols_to_drop = ['vf_FuelTypeSecondary', 'vf_ElectrificationLevel']
        existing_fuel_cols = [col for col in fuel_cols_to_drop if col in df.columns]
        if existing_fuel_cols:
             df = df.drop(existing_fuel_cols)
             print(f"  - Dropped redundant fuel/electrification columns: {existing_fuel_cols}")
    else:
        print("  - Skipping fuel type cleaning ('vf_FuelTypePrimary' not found).")
    return df

def _clean_plant_country_and_body(df: pl.DataFrame) -> pl.DataFrame:
    """Cleans and imputes plant country, cleans body class."""
    print("Step 11: Cleaning plant country and body class...")
    # Clean Plant Country
    # Use potential original names for grouping as renaming happens later
    group_cols_country_orig = ["brandName", "vf_ModelYear", "modelName"]
    if 'vf_PlantCountry' in df.columns and all(c in df.columns for c in group_cols_country_orig):
        df = df.with_columns(
            pl.when(pl.col("vf_PlantCountry").is_null()).then(pl.lit(None))
            .when(pl.col("vf_PlantCountry").str.to_lowercase() == "united states (usa)").then(pl.lit("usa"))
            .when(pl.col("vf_PlantCountry").str.to_lowercase() == "mexico").then(pl.lit("mexico"))
            .when(pl.col("vf_PlantCountry").str.to_lowercase() == "canada").then(pl.lit("canada"))
            .otherwise(pl.lit("other")).alias("vf_PlantCountry")
        )
        # Impute missing using mode (brand/model/year)
        mode_df_1 = (df.filter(pl.col("vf_PlantCountry").is_not_null())
                       .group_by(group_cols_country_orig)
                       .agg(pl.col("vf_PlantCountry").mode().list.get(0).alias("mode_PlantCountry")))
        if mode_df_1.height > 0:
             df = df.join(mode_df_1, on=group_cols_country_orig, how="left")
             df = df.with_columns(pl.col("vf_PlantCountry").fill_null(pl.col("mode_PlantCountry")))
             if "mode_PlantCountry" in df.columns: df = df.drop("mode_PlantCountry")

        # Impute remaining missing using mode (brand/year)
        group_cols_country_2_orig = ["brandName", "vf_ModelYear"]
        mode_df_2 = (df.filter(pl.col("vf_PlantCountry").is_not_null())
                       .group_by(group_cols_country_2_orig)
                       .agg(pl.col("vf_PlantCountry").mode().list.get(0).alias("mode_PlantCountry")))
        if mode_df_2.height > 0:
            df = df.join(mode_df_2, on=group_cols_country_2_orig, how="left")
            df = df.with_columns(pl.col("vf_PlantCountry").fill_null(pl.col("mode_PlantCountry")))
            if "mode_PlantCountry" in df.columns: df = df.drop("mode_PlantCountry")

        # Fill any remaining nulls with 'usa'
        df = df.with_columns(pl.col("vf_PlantCountry").fill_null("usa"))
        print("  - Standardized and imputed 'vf_PlantCountry'.")
    else:
        print("  - Skipping Plant Country cleaning (column or grouping columns missing).")

    # Clean Body Class
    if 'vf_BodyClass' in df.columns:
        missing_body_class = df.filter(pl.col("vf_BodyClass").is_null()).height
        if missing_body_class > 0:
            df = df.filter(pl.col("vf_BodyClass").is_not_null())
            print(f"  - Dropped {missing_body_class} rows with missing 'vf_BodyClass'.")

        df = df.with_columns(
            pl.when(pl.col("vf_BodyClass").str.to_lowercase().str.contains("suv|crossover")).then(pl.lit("suv / crossover"))
            .when(pl.col("vf_BodyClass").str.to_lowercase().str.contains("sedan|hatchback|coupe")).then(pl.lit("sedan"))
            .when(pl.col("vf_BodyClass").str.to_lowercase().str.contains("pickup")).then(pl.lit("pickup"))
            .when(pl.col("vf_BodyClass").str.to_lowercase().str.contains("van")).then(pl.lit("van / minivan"))
            .when(pl.col("vf_BodyClass").str.to_lowercase().str.contains("convertible|sports")).then(pl.lit("sports / convertible"))
            .otherwise(pl.lit("other")).alias("vf_BodyClass")
        )
        print("  - Simplified 'vf_BodyClass' categories.")
    else:
         print("  - Skipping Body Class cleaning ('vf_BodyClass' not found).")
    return df


def _final_adjustments(df: pl.DataFrame) -> pl.DataFrame:
    """Performs final adjustments: duplicate removal, rare group removal, and column renaming."""
    print("Step 12: Performing final adjustments...")

    # Drop duplicate rows (as per PDF step N.1 [cite: 161, 164])
    rows_before_final_duplicates = df.height
    df = df.unique(keep='first')
    rows_dropped = rows_before_final_duplicates - df.height
    if rows_dropped > 0:
        print(f"  - Dropped {rows_dropped} final duplicate observations.")

    # Filter out rare brand/model/year combinations (< 21 obs)
    # Use potential original names for grouping as this runs before final rename
    group_cols_final_orig = ["brandName", "modelName", "vf_ModelYear"]
    if all(c in df.columns for c in group_cols_final_orig):
        rows_before_rare_filter = df.height
        combinations_count = df.group_by(group_cols_final_orig).agg(pl.count().alias("count"))
        rare_combinations = combinations_count.filter(pl.col("count") < 21)

        if rare_combinations.height > 0: # Check if there are rare groups to remove
            df = df.join(
                rare_combinations.select(group_cols_final_orig),
                on=group_cols_final_orig, how="anti"
            )
            rows_dropped_rare = rows_before_rare_filter - df.height
            print(f"  - Dropped {rows_dropped_rare} observations from rare brand/model/year groups (< 21 obs).")
        else:
            print("  - No rare brand/model/year groups found to remove.")

    else:
         print("  - Skipping rare combination filter (grouping columns missing).")

    # Rename columns (using original names as keys)
    rename_mapping = {
        'askPrice': 'price', 'msrp': 'msrp', 'mileage': 'mileage', 'isNew': 'condition',
        'color': 'color', 'brandName': 'brand', 'modelName': 'model', 'vf_BodyClass': 'body_class',
        'vf_DisplacementCC': 'engine_displacement_cc', 'vf_FuelTypePrimary': 'fuel_type',
        'vf_ModelYear': 'model_year', 'vf_PlantCountry': 'plant_country', 'vf_Trim': 'trim',
        'age_at_sale': 'vehicle_age',
    }
    actual_rename_mapping = {old: new for old, new in rename_mapping.items() if old in df.columns}
    if actual_rename_mapping:
        df = df.rename(actual_rename_mapping)
        print(f"  - Renamed columns: {actual_rename_mapping}")

    # Final sort (using renamed columns)
    sort_cols_final = ['brand', 'model_year', 'model', 'trim']
    existing_sort_cols = [col for col in sort_cols_final if col in df.columns]
    if existing_sort_cols:
        try:
             df = df.sort(existing_sort_cols)
             print(f"  - Sorted DataFrame by {existing_sort_cols}.")
        except Exception as e:
             print(f"  - Warning: Could not perform final sort by {existing_sort_cols}: {e}")

    return df
# ============================================================


# --- Main Cleaning Function ---

def clean_automotive_data_modular(df: pl.DataFrame) -> pl.DataFrame:
    """
    Cleans the CIS Automotive dataset by calling modular helper functions,
    following the sequence in the reference PDF.

    Args:
        df: A polars DataFrame containing the raw CIS Automotive data.

    Returns:
        A polars DataFrame with cleaning steps applied.
    """
    print("Starting data cleaning process...")
    initial_rows = df.height
    print(f"Initial number of observations: {initial_rows}")

    # Create a copy to avoid modifying the original DataFrame if needed elsewhere
    df_cleaned = df.clone()

    # Apply cleaning steps sequentially
    df_cleaned = _initial_setup_and_basic_cleaning(df_cleaned)                 # Step 1 (Notebook: A)
    df_cleaned = _remove_irrelevant_redundant_columns(df_cleaned)           # Step 2 (Notebook: B, C)
    df_cleaned = _filter_by_vehicle_type(df_cleaned)                         # Step 3 (Notebook: D)
    df_cleaned = _filter_by_brand_and_year(df_cleaned)                       # Step 4 (Notebook: E, F)
    df_cleaned = _clean_vehicle_color(df_cleaned)                            # Step 5 (Notebook: G)
    df_cleaned = _create_age_feature(df_cleaned)                             # Step 6 (Notebook: H)
    df_cleaned = _clean_mileage(df_cleaned)                                  # Step 7 (Notebook: I)
    df_cleaned = _handle_duplicates_and_final_drops(df_cleaned)              # Step 8 (Notebook: I)
    df_cleaned = _clean_and_winsorize_prices(df_cleaned)                     # Step 9 (Notebook: H i, ii)
    df_cleaned = _clean_displacement_and_fuel(df_cleaned)                    # Step 10 (Notebook: J, K)
    df_cleaned = _clean_plant_country_and_body(df_cleaned)                   # Step 11 (Notebook: L, M)
    df_cleaned = _final_adjustments(df_cleaned)                              # Step 12 (Notebook: N)


    final_rows = df_cleaned.height
    print(f"\nFinal number of observations: {final_rows}")
    # Calculate dropped rows carefully, as intermediate filters remove rows
    print(f"Total rows potentially removed during cleaning: {initial_rows - final_rows}")
    print("Data cleaning process finished.")
    return df_cleaned

# --- Example Usage ---
# Assuming 'raw_df' is your loaded Polars DataFrame
# try:
#     # Load data if not already loaded
#     # raw_df = pl.read_csv("path/to/your/CIS_Automotive_Kaggle_Sample.csv", infer_schema_length=10000)

#     # Make sure raw_df exists before proceeding
#     if 'raw_df' in locals() or 'raw_df' in globals():
#         cleaned_df_modular = clean_automotive_data_modular(raw_df)
#         print("\nCleaned DataFrame (Modular) head:")
#         print(cleaned_df_modular.head())

#         # Optional: Save the cleaned data
#         # output_path = Path("cleaned_data") / "Cleaned_CIS_Automotive_Modular.csv"
#         # output_path.parent.mkdir(parents=True, exist_ok=True)
#         # cleaned_df_modular.write_csv(output_path)
#         # print(f"\nCleaned data saved to: {output_path.resolve()}")
#     else:
#          print("\nPlease load your data into a Polars DataFrame named 'raw_df' first.")

# except Exception as e:
#      print(f"\nAn error occurred during example usage: {e}")