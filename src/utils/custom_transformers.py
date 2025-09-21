from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


class DedicatedGroupMedianImputer(BaseEstimator, TransformerMixin):
    """
    Custom transformer that imputes missing values in a target column
    using group medians computed on a subset of columns. After group-based
    imputation, any remaining missing values are filled with the global median.
    Finally, the "model" column is dropped while "body_class" is kept.
    """
    def __init__(self, groupby_cols, target_col):
        self.groupby_cols = groupby_cols  # e.g., ['model', 'body_class']
        self.target_col = target_col        # e.g., 'model_weight_kg'

    def fit(self, X, y=None):
        # Compute group medians for target_col grouped by all specified columns.
        self.group_medians_ = X.groupby(self.groupby_cols)[self.target_col].median()
        # Compute global median for target_col over all data.
        self.global_median_ = X[self.target_col].median()
        return self

    def transform(self, X, y=None):
        X = X.copy()

        # Function to impute a single row based on group medians.
        def impute_row(row):
            if pd.isna(row[self.target_col]):
                key = tuple(row[col] for col in self.groupby_cols)
                if key in self.group_medians_.index:
                    return self.group_medians_.loc[key]
            return row[self.target_col]

        # Apply group-based imputation
        X[self.target_col] = X.apply(impute_row, axis=1)
        # Fill any remaining missing values with the global median.
        X[self.target_col] = X[self.target_col].fillna(self.global_median_)

        # Drop the "model" column; keep "body_class".
        if 'model' in X.columns:
            X = X.drop(columns=['model'])
        return X