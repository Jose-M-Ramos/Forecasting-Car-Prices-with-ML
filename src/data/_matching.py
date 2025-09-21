import polars as pl
from rapidfuzz import fuzz, process

def robust_model_match_minimal(markets: pl.DataFrame, specifications: pl.DataFrame, brand: str, start_year: int, end_year: int,
                       name_threshold: int = 90, displacement_tolerance: float = 0.3) -> tuple:
    """
    Match car models between markets and specifications for a given brand and year range.

    Uses RapidFuzz for faster fuzzy matching.
    """
    markets_filtered = markets.filter(
        (pl.col("brand") == brand) & (pl.col("model_year").is_between(start_year, end_year))
    )
    specifications_filtered = specifications.filter(
        (pl.col("model_make_id") == brand) & (pl.col("model_year").is_between(start_year, end_year))
    )

    df1_pd = markets_filtered.select(["market_model_id", "model", "model_year", "engine_displacement_cc"]).to_pandas()
    df2_pd = specifications_filtered.select(["model_id", "model_name", "model_year", "model_engine_cc"]).to_pandas()

    matched_rows = []
    flagged_rows = []
    no_match_rows = []

    for _, row in df1_pd.iterrows():
        year = row["model_year"]
        model = str(row["model"])
        cc = row["engine_displacement_cc"]
        market_model_id = row["market_model_id"]

        df2_group = df2_pd[df2_pd["model_year"] == year]
        candidates = df2_group["model_name"].tolist()

        if not candidates:
            no_match_rows.append({"market_model_id": market_model_id, "reason": "no candidates"})
            continue

        best_matches = process.extract(model, candidates, scorer=fuzz.token_sort_ratio, limit=3)
        top_score = best_matches[0][1]

        if top_score < name_threshold:
            no_match_rows.append({"market_model_id": market_model_id, "reason": "low score"})
            continue

        match_found = False
        for name, score, *rest in best_matches:
            candidate = df2_group[df2_group["model_name"] == name]
            if not candidate.empty:
                cc_spec = candidate["model_engine_cc"].values[0]
                cc_diff = abs(cc_spec - cc)
                if cc_diff <= displacement_tolerance * 1000:
                    spec_model_id = candidate.iloc[0]["model_id"]
                    matched_rows.append({
                        "market_model_id": market_model_id,
                        "spec_model_id": spec_model_id
                    })
                    match_found = True
                    break

        if not match_found:
            top_candidate = best_matches[0][0]
            candidate = df2_group[df2_group["model_name"] == top_candidate]
            if not candidate.empty:
                flagged_rows.append({
                    "market_model_id": market_model_id,
                    "spec_model_id": candidate.iloc[0]["model_id"]
                })
            else:
                flagged_rows.append({
                    "market_model_id": market_model_id,
                    "spec_model_id": None
                })

    return (
        pl.DataFrame(matched_rows),
        pl.DataFrame(flagged_rows),
        pl.DataFrame(no_match_rows)
    ) 