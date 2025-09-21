# %%
import os
import sys
import pandas as pd
import numpy as np
import time
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, GridSearchCV, KFold, train_test_split
from feature_engine.outliers import Winsorizer
import matplotlib.pyplot as plt
import seaborn as sns

# Add src directory to the path to make imports work consistently
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.abspath(os.path.join(current_dir, '..'))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# %%
from data._clean_merged_data import clean_merged_data
from data._sample_split import sample_split

# Import utility functions
from utils.model_utils import (
    load_and_split_data,
    create_preprocessor, 
    evaluate_model,
    plot_residuals,
    plot_predictions,
    cross_validate_model
)
from utils.custom_transformers import DedicatedGroupMedianImputer

# %%
df = clean_merged_data()
df.to_csv('clean_merged_data.csv', index=False)

# %%
def hyperparameter_tuning(X_train, y_train, preprocessor):
    """
    Perform hyperparameter tuning for RandomForest using randomized search.
    
    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Feature preprocessor
        
    Returns:
        dict: Best hyperparameters found
    """
    print("Starting hyperparameter tuning with RandomizedSearchCV...")
    start_time = time.time()
    
    # Create pipeline with preprocessor and model
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ])
    
    # Define parameter space
    param_distributions = {
        'regressor__n_estimators': [100, 200, 300],
        'regressor__max_depth': [None, 10, 20, 30],
        'regressor__min_samples_split': [2, 5, 10],
        'regressor__min_samples_leaf': [1, 2, 4],
        'regressor__max_features': ['sqrt', 'log2']
    }
    
    # Set up cross-validation
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Create randomized search
    from sklearn.model_selection import RandomizedSearchCV
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=20,  # Number of parameter settings sampled (adjust as needed)
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    # Fit randomized search
    random_search.fit(X_train, y_train)
    
    print(f"Hyperparameter tuning completed in {time.time() - start_time:.2f} seconds")
    print(f"Best score: {-random_search.best_score_:.4f} RMSE")
    print(f"Best parameters: {random_search.best_params_}")
    
    # Extract best parameters for model
    best_params = {}
    for param, value in random_search.best_params_.items():
        if param.startswith('regressor__'):
            best_params[param.replace('regressor__', '')] = value
    
    return best_params

# %%
def train_random_forest(X_train, y_train, preprocessor, tune_hyperparams=True):
    """
    Create and train a Random Forest model with preprocessing.
    
    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Feature preprocessor
        tune_hyperparams: Whether to perform hyperparameter tuning
        
    Returns:
        Pipeline: Trained model pipeline
    """
    if tune_hyperparams:
        print("Performing hyperparameter tuning...")
        best_params = hyperparameter_tuning(X_train, y_train, preprocessor)
        rf_model = RandomForestRegressor(random_state=42, **best_params)
        print("Using optimized hyperparameters")
    else:
        # Use default parameters with reasonable values
        rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42
        )
        print("Using default hyperparameters (no tuning)")
    
    # Create the full pipeline with preprocessing and model
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', rf_model)
    ])
    
    # Fit the pipeline on the training data
    print("Training final model...")
    start_time = time.time()
    model_pipeline.fit(X_train, y_train)
    print(f"Model training completed in {time.time() - start_time:.2f} seconds")
    
    return model_pipeline

# %%
def get_feature_importance(model, preprocessor, feature_categories, top_n=20):
    """
    Extract feature importance from the Random Forest model.

    Args:
        model: Trained model
        preprocessor: Feature preprocessor (Pipeline with nested ColumnTransformer)
        feature_categories: Dictionary of feature types and their column names
        top_n: Number of top features to plot

    Returns:
        pd.DataFrame: Feature importance dataframe
    """


    # Get the feature importances from the Random Forest model
    importances = model.named_steps['regressor'].feature_importances_

    # Use the ColumnTransformer's get_feature_names_out to get the correct feature names.
    # Access the ColumnTransformer from the Pipeline.
    all_feature_names = preprocessor.named_steps['column_transformer'].get_feature_names_out()

    # Check if the lengths match (optional, but useful for debugging)
    if len(all_feature_names) != len(importances):
        raise ValueError(f"Mismatch between number of features ({len(all_feature_names)}) "
                         f"and importances ({len(importances)}).")

    # Combine importances with feature names and sort by importance
    feature_importance = pd.DataFrame({
        'Feature': all_feature_names,
        'Importance': importances
    })

    # Normalize importances to sum to 100%
    feature_importance['Importance'] = 100.0 * (feature_importance['Importance'] / feature_importance['Importance'].sum())

    # Sort by importance (descending)
    feature_importance = feature_importance.sort_values('Importance', ascending=False)

    # Reset index for cleaner display
    feature_importance = feature_importance.reset_index(drop=True)

    # Plot top N features by importance
    top_n = min(top_n, len(feature_importance))
    top_features = feature_importance.head(top_n).sort_values('Importance')

    plt.figure(figsize=(12, 10))

    # Bar chart
    bars = plt.barh(top_features['Feature'], top_features['Importance'], color='skyblue')

    # Add value labels to each bar
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{width:.1f}%', ha='left', va='center')

    plt.title(f'Top {top_n} Feature Importances (Random Forest)')
    plt.xlabel('Relative Importance (%)')
    plt.ylabel('Features')
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

    # Print summary information
    print("Top 10 most important features:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"{row['Feature']}: {row['Importance']:.2f}%")

    return feature_importance


# %%
def main(tune_hyperparams=True, log_transform=True):
    """
    Main function to run the entire model training and evaluation workflow.
    
    Args:
        tune_hyperparams: Whether to perform hyperparameter tuning
        log_transform: Whether to log-transform the target variable
        
    Returns:
        tuple: model, metrics, feature_importance
    """
    print(f"Starting Random Forest modeling with {'hyperparameter tuning' if tune_hyperparams else 'default parameters'}")
    start_time = time.time()
    
    # Load and split data
    X_train, X_test, y_train, y_test, feature_categories, log_transform = load_and_split_data(log_transform=log_transform)
    
    # Create preprocessor
    preprocessor = create_preprocessor(feature_categories)
    
    # Create a pipeline for cross-validation
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=200, random_state=42))
    ])
    
    # Perform cross-validation
    cv_scores = cross_validate_model(pipeline, X_train, y_train, cv=5)
    
    # Train the model
    model = train_random_forest(X_train, y_train, preprocessor, tune_hyperparams=tune_hyperparams)
    
    # Evaluate the model
    metrics, y_test_pred, y_test_true = evaluate_model(model, X_train, X_test, y_train, y_test, log_transform)
    
    # Plot residuals
    plot_residuals(y_test_true, y_test_pred, log_transform)
    
    # Plot predictions
    plot_predictions(y_test_true, y_test_pred, log_transform)
    
    # Get feature importance
    feature_importance = get_feature_importance(model, preprocessor, feature_categories)
    
    # Print total time
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")
    
    return model, metrics, feature_importance

# %%
# Run the main function if this script is executed
if __name__ == "__main__":
    # Set to False for faster execution during development
    model, metrics, feature_importance = main(tune_hyperparams=True, log_transform=True)
