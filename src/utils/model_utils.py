import os
import sys
import pandas as pd
import numpy as np
import time
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from utils.custom_transformers import PercentileTrimmer, GroupMedianImputer, CleanData
from feature_engine.imputation import Winsorizer
import matplotlib.pyplot as plt
import seaborn as sns

# Add src directory to the path to make imports work consistently
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.abspath(os.path.join(current_dir, '..'))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Import data functions
from data._clean_merged_data import clean_merged_data
from data._sample_split import sample_split
from utils.custom_transformers import DedicatedGroupMedianImputer


def load_and_split_data(log_transform=True):
    """
    Load the dataset, define feature categories, and split into train and test sets.

    Args:
        log_transform (bool): Whether to log-transform the target variable

    Returns:
        tuple: X_train, X_test, y_train, y_test, feature_categories, log_transform
    """
    # Load data
    df = pd.read_csv("final_dataset.csv")
    print(f"Dataset shape: {df.shape}")

    # Define column categories
    categoricals = [
        "color",
        "brand",
        "body_class",
        "plant_country",
        "fuel_type",
        "model_drive",
        "model_engine_type"
    ]
    numerics = [
        "model",
        "mileage",
        "vehicle_age",
        "model_weight_kg",
        "model_fuel_cap_l",
        "power_density"
    ]
    binary = ["condition"]
    predictors = categoricals + numerics + binary
    target = "price"

    feature_categories = {
        'categoricals': categoricals,
        'numerics': numerics,
        'binary': binary,
    }

    # Log transform the target variable if requested
    if log_transform:
        df["log_price"] = np.log1p(df[target])
        target_col = "log_price"
        print("Target variable log-transformed using np.log1p")
    else:
        target_col = target
        print("Using original target variable (no log transform)")

    # Split the dataset (sample_split should be defined elsewhere)
    df = sample_split(df, id_column="market_model_id")
    df_train = df[df["sample"] == "train"].copy()
    df_test = df[df["sample"] == "test"].copy()

    print(f"Training set size: {df_train.shape[0]}")
    print(f"Test set size: {df_test.shape[0]}")

    # Check for potential data leakage between train and test sets
    print("\nChecking for potential data leakage:")
    train_ids = set(df_train["market_model_id"])
    test_ids = set(df_test["market_model_id"])
    id_overlap = train_ids.intersection(test_ids)
    if len(id_overlap) > 0:
        print(f"WARNING: Found {len(id_overlap)} identical market_model_ids in both train and test sets!")
    else:
        print(" No market_model_id overlap between train and test sets")

    print("\nTarget variable statistics:")
    if log_transform:
        print(f"Original price: min={df[target].min():.2f}, mean={df[target].mean():.2f}, max={df[target].max():.2f}")
        print(f"Log price: min={df[target_col].min():.4f}, mean={df[target_col].mean():.4f}, max={df[target_col].max():.4f}")
    else:
        print(f"Price: min={df[target].min():.2f}, mean={df[target].mean():.2f}, max={df[target].max():.2f}")

    X_train = df_train[predictors]
    y_train = df_train[target_col]
    X_test = df_test[predictors]
    y_test = df_test[target_col]

    return X_train, X_test, y_train, y_test, feature_categories, log_transform


def create_preprocessor(feature_categories):
    """
    Create a preprocessing pipeline for features.

    This pipeline first applies a dedicated imputation transformer on the subset
    of columns required for imputation (["model", "body_class", "model_weight_kg"]),
    then cleans the data (drops missing values and duplicates), and finally applies
    separate transformations for numeric, categorical, and binary features.

    Args:
        feature_categories (dict): Dictionary of feature types and their column names

    Returns:
        Pipeline: A full preprocessor pipeline
    """
    # Step 1: Dedicated imputation pipeline for ["model", "body_class", "model_weight_kg"]
    dedicated_imputer = DedicatedGroupMedianImputer(
        groupby_cols=['model', 'body_class'],
        target_col='model_weight_kg'
    )

    numeric_cols_for_pipeline = [col for col in feature_categories['numerics'] if col != "model"]


    # Step 2: Numeric pipeline (applied on the numeric columns from feature_categories)
    numeric_transformer = Pipeline(
        steps=[
            ("winsorizer", Winsorizer(
                capping_method="quantiles",
                tail="both",       # Clip both tails
                fold=0.01,         # 1st and 99th percentiles
                variables=numeric_cols_for_pipeline
            )),
            ("scaler", StandardScaler()),
        ]
    )

    # Step 3: Categorical pipeline with one-hot encoding
    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
        ]
    )

    # Step 4: Binary pipeline (typically a passthrough)
    binary_transformer = Pipeline(
        steps=[
            ("passthrough", "passthrough")
        ]
    )

    numeric_cols_for_pipeline = [col for col in feature_categories['numerics'] if col != "model"]


    # Combine the transformations into one full preprocessor pipeline.
    preprocessor = Pipeline([
        ("dedicated_imputer", dedicated_imputer),
        ("column_transformer", ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols_for_pipeline),
                ("cat", categorical_transformer, feature_categories['categoricals']),
                ("bin", binary_transformer, feature_categories['binary']),
            ]
        ))
    ])

    return preprocessor


def evaluate_model(model, X_train, X_test, y_train, y_test, log_transform=True):
    """
    Evaluate the trained model on both training and test sets.
    
    Args:
        model: Trained model pipeline
        X_train, X_test: Feature sets
        y_train, y_test: Target values
        log_transform: Whether target values are log-transformed
        
    Returns:
        dict: Dictionary of evaluation metrics and prediction results
    """
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics in current space (log space if log_transform=True)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    metrics = {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_mae': train_mae,
        'test_mae': test_mae
    }
    
    # If log-transformed, also calculate metrics in original space
    if log_transform:
        # Convert back to original space using expm1 (inverse of log1p)
        y_train_orig = np.expm1(y_train)
        y_test_orig = np.expm1(y_test)
        y_train_pred_orig = np.expm1(y_train_pred)
        y_test_pred_orig = np.expm1(y_test_pred)
        
        # Calculate metrics in original space
        train_rmse_orig = np.sqrt(mean_squared_error(y_train_orig, y_train_pred_orig))
        test_rmse_orig = np.sqrt(mean_squared_error(y_test_orig, y_test_pred_orig))
        
        train_r2_orig = r2_score(y_train_orig, y_train_pred_orig)
        test_r2_orig = r2_score(y_test_orig, y_test_pred_orig)
        
        train_mae_orig = mean_absolute_error(y_train_orig, y_train_pred_orig)
        test_mae_orig = mean_absolute_error(y_test_orig, y_test_pred_orig)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        train_mape = np.mean(np.abs((y_train_orig - y_train_pred_orig) / y_train_orig)) * 100
        test_mape = np.mean(np.abs((y_test_orig - y_test_pred_orig) / y_test_orig)) * 100
        
        # Print evaluation results for both spaces
        print("\nModel Evaluation (Log Space):")
        print(f"Training RMSE (log): {train_rmse:.4f}")
        print(f"Test RMSE (log): {test_rmse:.4f}")
        print(f"Training R² (log): {train_r2:.4f}")
        print(f"Test R² (log): {test_r2:.4f}")
        
        print("\nModel Evaluation (Original Price Space):")
        print(f"Training RMSE (€): {train_rmse_orig:.2f}")
        print(f"Test RMSE (€): {test_rmse_orig:.2f}")
        print(f"Training R² (original): {train_r2_orig:.4f}")
        print(f"Test R² (original): {test_r2_orig:.4f}")
        print(f"Training MAPE: {train_mape:.2f}%")
        print(f"Test MAPE: {test_mape:.2f}%")
        
        # Add to metrics
        metrics.update({
            'train_rmse_orig': train_rmse_orig,
            'test_rmse_orig': test_rmse_orig,
            'train_r2_orig': train_r2_orig,
            'test_r2_orig': test_r2_orig,
            'train_mae_orig': train_mae_orig,
            'test_mae_orig': test_mae_orig,
            'train_mape': train_mape,
            'test_mape': test_mape
        })
        
        # Return original space predictions for plotting
        return metrics, y_test_pred_orig, y_test_orig
    else:
        # Print evaluation results
        print("\nModel Evaluation:")
        print(f"Training RMSE: {train_rmse:.2f}")
        print(f"Test RMSE: {test_rmse:.2f}")
        print(f"Training R²: {train_r2:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        print(f"Training MAE: {train_mae:.2f}")
        print(f"Test MAE: {test_mae:.2f}")
        
        return metrics, y_test_pred, y_test


def plot_residuals(y_true, y_pred, is_log_transformed=True):
    """
    Plot residuals to assess model performance.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        is_log_transformed: Whether values are in original or log-transformed space
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=(15, 10))
    
    # Residuals vs predicted values
    plt.subplot(2, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.5, s=3)  # Smaller points for better visibility
    plt.axhline(y=0, color='r', linestyle='-')
    
    if is_log_transformed:
        plt.title('Residuals vs Predicted Values (Original Space)')
        plt.xlabel('Predicted Values (€)')
    else:
        plt.title('Residuals vs Predicted Values')
        plt.xlabel('Predicted Values')
        
    plt.ylabel('Residuals')
    
    # Residual distribution
    plt.subplot(2, 2, 2)
    sns.histplot(residuals, kde=True, bins=50)
    
    if is_log_transformed:
        plt.title('Residual Distribution (Original Space)')
        plt.xlabel('Residual Value (€)')
    else:
        plt.title('Residual Distribution')
        plt.xlabel('Residual Value')
    
    # Percentage residuals if in original space
    if is_log_transformed:
        # Calculate percentage residuals, handling zeros in true values
        epsilon = 1e-10  # Small constant to avoid division by zero
        pct_residuals = 100 * residuals / (y_true + epsilon)
        
        # Clip extreme values for better visualization
        pct_residuals_clipped = np.clip(pct_residuals, -100, 100)
        
        plt.subplot(2, 2, 3)
        plt.scatter(y_true, pct_residuals_clipped, alpha=0.5, s=3)
        plt.axhline(y=0, color='r', linestyle='-')
        plt.title('Percentage Residuals vs True Values')
        plt.xlabel('True Values (€)')
        plt.ylabel('Percentage Residuals (%)')
        
        plt.subplot(2, 2, 4)
        sns.histplot(pct_residuals_clipped, kde=True, bins=50)
        plt.title('Percentage Residual Distribution')
        plt.xlabel('Percentage Residual Value (%)')
    
    plt.tight_layout()
    plt.show()


def plot_predictions(y_true, y_pred, is_log_transformed=True):
    """
    Plot true vs predicted values.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        is_log_transformed: Whether values are in original or log-transformed space
    """
    plt.figure(figsize=(12, 10))
    
    # Main scatter plot
    plt.subplot(2, 1, 1)
    plt.scatter(y_true, y_pred, alpha=0.5, s=3)  # Smaller points for better visibility
    
    # Plot perfect prediction line
    max_val = max(y_true.max(), y_pred.max())
    min_val = min(y_true.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    if is_log_transformed:
        plt.title('True vs Predicted Values (Original Space)')
        plt.xlabel('True Values (€)')
        plt.ylabel('Predicted Values (€)')
    else:
        plt.title('True vs Predicted Values')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
    
    plt.grid(True)
    
    # Hexbin plot for density visualization (better for large datasets)
    plt.subplot(2, 1, 2)
    plt.hexbin(y_true, y_pred, gridsize=50, cmap='Blues')
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    if is_log_transformed:
        plt.title('Density of True vs Predicted Values (Original Space)')
        plt.xlabel('True Values (€)')
        plt.ylabel('Predicted Values (€)')
    else:
        plt.title('Density of True vs Predicted Values')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
    
    plt.colorbar(label='Count')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def cross_validate_model(pipeline, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error'):
    """
    Perform cross-validation on the model.
    
    Args:
        pipeline: Model pipeline with preprocessor and regressor
        X_train: Training features
        y_train: Training target
        cv: Number of cross-validation folds
        scoring: Scoring metric to use
        
    Returns:
        list: Cross-validation scores
    """
    # Perform cross-validation
    cv_scores = cross_val_score(
        pipeline, 
        X_train, 
        y_train, 
        cv=cv, 
        scoring=scoring
    )
    
    # Convert negative RMSE to positive for easier interpretation
    if scoring.startswith('neg_'):
        cv_scores = -cv_scores
        
    print(f"\nCross-Validation Results ({scoring}):")
    print(f"Mean: {cv_scores.mean():.4f}")
    print(f"Standard Deviation: {cv_scores.std():.4f}")
    print(f"Individual fold scores: {cv_scores}")
    
    return cv_scores 