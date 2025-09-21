import os
import sys
import pandas as pd
import numpy as np
import time
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Add src directory to the path to make imports work consistently
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.abspath(os.path.join(current_dir, '..'))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Import utility functions
from utils.model_utils import (
    load_and_split_data,
    create_preprocessor, 
    evaluate_model,
    plot_residuals,
    plot_predictions,
    cross_validate_model
)

def train_linear_regression(X_train, y_train, preprocessor):
    """
    Create and train a linear regression model with preprocessing.
    
    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Feature preprocessor
        
    Returns:
        Pipeline: Trained model pipeline
    """
    # Create the full pipeline with preprocessing and model
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # Fit the pipeline on the training data
    print("Training linear regression model...")
    start_time = time.time()
    model_pipeline.fit(X_train, y_train)
    print(f"Model training completed in {time.time() - start_time:.2f} seconds")
    
    return model_pipeline

def get_feature_importance(model, preprocessor, feature_categories, top_n=20):
    """
    Extract feature importance from the linear regression model.
    
    Args:
        model: Trained model
        preprocessor: Feature preprocessor
        feature_categories: Dictionary of feature types and their column names
        top_n: Number of top features to plot
        
    Returns:
        pd.DataFrame: Feature importance dataframe
    """
    # Get the linear regression coefficients
    coefficients = model.named_steps['regressor'].coef_
    
    # Get transformer for categorical features
    ohe = preprocessor.named_transformers_['cat'].named_steps['encoder']
    
    # Get all feature names after one-hot encoding
    categorical_feature_names = ohe.get_feature_names_out(feature_categories['categoricals'])
    
    # Combine with numeric and binary feature names
    all_feature_names = list(categorical_feature_names) + feature_categories['numerics'] + feature_categories['binary']
    
    # Combine coefficients with feature names
    feature_importance = pd.DataFrame({
        'Feature': all_feature_names,
        'Coefficient': coefficients
    })
    
    # Add absolute coefficient for sorting
    feature_importance['AbsCoefficient'] = feature_importance['Coefficient'].abs()
    
    # Sort by absolute coefficient (descending)
    feature_importance = feature_importance.sort_values('AbsCoefficient', ascending=False)
    
    # Reset index for cleaner display
    feature_importance = feature_importance.reset_index(drop=True)
    
    # Plot top N features by importance
    top_n = min(top_n, len(feature_importance))
    top_features = feature_importance.head(top_n).sort_values('AbsCoefficient')
    
    plt.figure(figsize=(12, 10))
    
    # Create a bar chart with colors based on sign
    bars = plt.barh(
        top_features['Feature'], 
        top_features['Coefficient'],
        color=['green' if c > 0 else 'red' for c in top_features['Coefficient']]
    )
    
    # Add value labels to each bar
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + (0.01 * (1 if width >= 0 else -1)), 
                bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', 
                ha='left' if width >= 0 else 'right', 
                va='center')
    
    plt.title(f'Top {top_n} Feature Coefficients (Linear Regression)')
    plt.xlabel('Coefficient Value')
    plt.ylabel('Features')
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
    # Print summary information
    print(f"Top positive coefficients:")
    positives = feature_importance[feature_importance['Coefficient'] > 0].head(5)
    for i, row in positives.iterrows():
        print(f"{row['Feature']}: {row['Coefficient']:.4f}")
    
    print(f"\nTop negative coefficients:")
    negatives = feature_importance[feature_importance['Coefficient'] < 0].head(5)
    for i, row in negatives.iterrows():
        print(f"{row['Feature']}: {row['Coefficient']:.4f}")
    
    return feature_importance

def main(log_transform=True):
    """
    Main function to run the entire model training and evaluation workflow.
    
    Args:
        log_transform: Whether to log-transform the target variable
        
    Returns:
        tuple: model, metrics, feature_importance
    """
    print(f"Starting Linear Regression modeling")
    start_time = time.time()
    
    # Load and split data
    X_train, X_test, y_train, y_test, feature_categories, log_transform = load_and_split_data(log_transform=log_transform)
    
    # Create preprocessor
    preprocessor = create_preprocessor(feature_categories)
    
    # Create a pipeline for cross-validation
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # Perform cross-validation
    cv_scores = cross_validate_model(pipeline, X_train, y_train, cv=5)
    
    # Train the model
    model = train_linear_regression(X_train, y_train, preprocessor)
    
    # Evaluate the model
    if log_transform:
        metrics, y_test_pred_orig, y_test_orig = evaluate_model(model, X_train, X_test, y_train, y_test, log_transform=log_transform)
        
        # Plot residuals
        y_test_pred = model.predict(X_test)
        plot_residuals(y_test, y_test_pred, is_log_transformed=log_transform)
        
        # Plot predictions
        plot_predictions(y_test, y_test_pred, is_log_transformed=log_transform)
    else:
        metrics, y_test_pred = evaluate_model(model, X_train, X_test, y_train, y_test, log_transform=log_transform)
        
        # Plot residuals and predictions directly
        plot_residuals(y_test, y_test_pred, is_log_transformed=False)
        plot_predictions(y_test, y_test_pred, is_log_transformed=False)
    
    # Extract feature importance
    feature_importance = get_feature_importance(model, preprocessor, feature_categories)
    
    end_time = time.time()
    print(f"Total run time: {end_time - start_time:.2f} seconds")
    
    return model, metrics, feature_importance

if __name__ == "__main__":
    # Run with default parameters (log transform = True)
    model, metrics, feature_importance = main() 