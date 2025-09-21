import os
import sys
import pandas as pd
import numpy as np
import time
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, KFold, train_test_split
import xgboost as xgb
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
from utils.custom_transformers import DedicatedGroupMedianImputer

# Define an XGBoost wrapper to make it compatible with scikit-learn pipeline
class XGBRegressorWrapper:
    """
    Wrapper for XGBoost to work with scikit-learn Pipeline.
    This class makes XGBoost compatible with sklearn's API while
    maintaining XGBoost's performance advantages.
    """
    def __init__(self, **params):
        self.model = None
        self.params = params or {}
        # Set default parameters if not provided
        if 'objective' not in self.params:
            self.params['objective'] = 'reg:squarederror'
        if 'eval_metric' not in self.params:
            self.params['eval_metric'] = 'rmse'
        if 'verbosity' not in self.params:
            self.params['verbosity'] = 0
            
    def fit(self, X, y, eval_set=None, early_stopping_rounds=None, verbose=False):
        """
        Fit XGBoost model with support for validation data and early stopping.
        
        Args:
            X: Training features
            y: Training target
            eval_set: Optional validation set for early stopping, formatted as [(X_val, y_val)]
            early_stopping_rounds: Number of rounds for early stopping
            verbose: Whether to print training progress
        """
        dtrain = xgb.DMatrix(X, label=y)
        
        # Set up validation data if provided
        watchlist = [(dtrain, 'train')]
        if eval_set is not None and len(eval_set) > 0:
            # eval_set is expected to be a list of tuples: [(X_val, y_val)]
            X_val, y_val = eval_set[0]
            dvalid = xgb.DMatrix(X_val, label=y_val)
            watchlist.append((dvalid, 'valid'))
        
        # Train model
        num_boost_round = self.params.pop('n_estimators', 1000)
        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=watchlist,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=verbose
        )
        
        # Restore parameter for consistency
        self.params['n_estimators'] = num_boost_round
        
        return self
    
    def predict(self, X):
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest)
    
    def get_params(self, deep=True):
        """Get parameters for this estimator (for RandomizedSearchCV compatibility)."""
        return self.params
    
    def set_params(self, **params):
        """Set parameters for this estimator (for RandomizedSearchCV compatibility)."""
        for param, value in params.items():
            self.params[param] = value
        return self
    
    def get_feature_importances(self):
        """Get feature importances from the model."""
        if self.model is not None:
            return self.model.get_score(importance_type='gain')
        return None

def hyperparameter_tuning(X_train, y_train, preprocessor):
    """
    Perform hyperparameter tuning for XGBoost using randomized search.
    
    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Feature preprocessor
        
    Returns:
        dict: Best hyperparameters found
    """
    print("Starting hyperparameter tuning with RandomizedSearchCV...")
    start_time = time.time()
    
    # Process data with preprocessor
    X_train_processed = preprocessor.fit_transform(X_train)
    
    # Create a basic XGBoost model for tuning
    model = XGBRegressorWrapper()
    
    # Define parameter space for XGBoost
    param_distributions = {
        'n_estimators': [100, 200, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 9],
        'min_child_weight': [1, 3, 5],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.1, 1],
        'reg_lambda': [0.1, 1, 10]
    }
    
    # Set up K-fold cross-validation
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Create randomized search
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=20,  # Number of parameter settings sampled
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,  # Use all available cores
        verbose=1,
        random_state=42
    )
    
    # Fit randomized search
    random_search.fit(X_train_processed, y_train)
    
    print(f"Hyperparameter tuning completed in {time.time() - start_time:.2f} seconds")
    print(f"Best score: {-random_search.best_score_:.4f} RMSE")
    print(f"Best parameters: {random_search.best_params_}")
    
    # Add additional parameters that are not tuned
    best_params = random_search.best_params_.copy()
    best_params.update({
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'verbosity': 0,
    })
    
    return best_params

def train_xgboost(X_train, y_train, preprocessor, tune_hyperparams=True):
    """
    Create and train an XGBoost model with preprocessing and optimal hyperparameters.
    
    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Feature preprocessor
        tune_hyperparams: Whether to perform hyperparameter tuning
        
    Returns:
        Pipeline: Trained model pipeline
    """
    # Process data with preprocessor for early stopping split
    X_train_processed = preprocessor.fit_transform(X_train)
    
    # Split some data for validation/early stopping
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_processed, y_train, test_size=0.2, random_state=42
    )
    
    # Set up model parameters
    if tune_hyperparams:
        print("Performing hyperparameter tuning...")
        # This may take some time depending on the randomized search
        xgb_params = hyperparameter_tuning(X_train, y_train, preprocessor)
    else:
        # Use reasonable default parameters
        xgb_params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'learning_rate': 0.1,
            'n_estimators': 500,
            'max_depth': 6,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'verbosity': 0
        }
        print("Using default hyperparameters (no tuning)")
    
    # Create the XGBoost model
    xgb_model = XGBRegressorWrapper(**xgb_params)
    
    # Create the full pipeline
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', xgb_model)
    ])
    
    # Fit the model with early stopping
    print("Training final model with early stopping...")
    start_time = time.time()
    model_pipeline.steps[1][1].fit(
        X_train_split, 
        y_train_split,
        eval_set=[(X_val_split, y_val_split)],
        early_stopping_rounds=50,
        verbose=True
    )
    print(f"Model training completed in {time.time() - start_time:.2f} seconds")
    
    # Number of trees actually used after early stopping
    if model_pipeline.steps[1][1].model is not None:
        best_iter = model_pipeline.steps[1][1].model.best_iteration
        print(f"Best iteration: {best_iter}")
    
    return model_pipeline

def get_feature_importance(model, preprocessor, feature_categories, top_n=20):
    """
    Extract and visualize feature importances from the XGBoost model.

    Args:
        model: Trained model pipeline
        preprocessor: Feature preprocessor (Pipeline with a nested ColumnTransformer)
        feature_categories: Dictionary of feature types and their column names
        top_n: Number of top features to plot

    Returns:
        pd.DataFrame: Feature importance dataframe
    """
    import pandas as pd
    import matplotlib.pyplot as plt

    # Get the feature importances from the XGBoost model
    # Assuming the model pipeline structure is: [("preprocessor", ...), ("regressor", ...)]
    xgb_model = model.steps[1][1]
    importances_dict = xgb_model.get_feature_importances()

    if importances_dict is None:
        print("No feature importances available.")
        return None

    # Access the ColumnTransformer inside the preprocessor
    col_transformer = preprocessor.named_steps['column_transformer']
    # Then access the categorical transformer from the ColumnTransformer
    ohe = col_transformer.named_transformers_['cat'].named_steps['encoder']

    # Get all feature names after preprocessing
    numeric_features = feature_categories['numerics']
    categorical_feature_names = ohe.get_feature_names_out(feature_categories['categoricals'])
    binary_features = feature_categories['binary']

    # Combine all feature names.
    # Note: This assumes the ColumnTransformer applies transformations in the order:
    # numeric, categorical, and binary.
    all_feature_names = list(numeric_features) + list(categorical_feature_names) + list(binary_features)

    # XGBoost feature names are encoded as f0, f1, f2, etc.
    # Map them back to our actual feature names.
    feature_importance = pd.DataFrame(columns=['Feature', 'Importance'])

    for i, feature_name in enumerate(all_feature_names):
        key = f'f{i}'
        if key in importances_dict:
            feature_importance = pd.concat([
                feature_importance,
                pd.DataFrame({'Feature': [feature_name], 'Importance': [importances_dict[key]]}),
            ], ignore_index=True)

    # Sort by importance (descending)
    feature_importance = feature_importance.sort_values('Importance', ascending=False)

    # Normalize importances to sum to 100
    total_importance = feature_importance['Importance'].sum()
    feature_importance['Importance'] = 100.0 * (feature_importance['Importance'] / total_importance)

    # Reset index for cleaner display
    feature_importance = feature_importance.reset_index(drop=True)

    # Plot top N features by importance
    top_n = min(top_n, len(feature_importance))
    top_features = feature_importance.head(top_n).sort_values('Importance')

    plt.figure(figsize=(12, 10))
    bars = plt.barh(top_features['Feature'], top_features['Importance'], color='skyblue')
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{width:.1f}%', ha='left', va='center')
    plt.title(f'Top {top_n} Feature Importances (XGBoost)')
    plt.xlabel('Relative Importance (%)')
    plt.ylabel('Features')
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

    print("Top 10 most important features:")
    for i, row in feature_importance.head(10).iterrows():
        print(f"{row['Feature']}: {row['Importance']:.2f}%")

    return feature_importance


def main(tune_hyperparams=True, log_transform=True):
    """
    Main function to run the entire model training and evaluation workflow.
    
    Args:
        tune_hyperparams: Whether to perform hyperparameter tuning
        log_transform: Whether to log-transform the target variable
        
    Returns:
        tuple: model, metrics, feature_importance
    """
    print(f"Starting XGBoost modeling with {'hyperparameter tuning' if tune_hyperparams else 'default parameters'}")
    start_time = time.time()
    
    # Load and split data using the utility function
    X_train, X_test, y_train, y_test, feature_categories, log_transform = load_and_split_data(log_transform=log_transform)
    
    # Create preprocessor using the utility function
    preprocessor = create_preprocessor(feature_categories)
    
    # Create a pipeline for cross-validation
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', XGBRegressorWrapper(verbosity=0, objective='reg:squarederror'))
    ])
    
    # Perform cross-validation
    cv_scores = cross_validate_model(pipeline, X_train, y_train, cv=5)
    
    # Train the model
    model = train_xgboost(X_train, y_train, preprocessor, tune_hyperparams=tune_hyperparams)
    
    # Evaluate the model using the utility function
    metrics, y_test_pred, y_test_true = evaluate_model(model, X_train, X_test, y_train, y_test, log_transform)
    
    # Plot residuals using the utility function
    plot_residuals(y_test_true, y_test_pred, log_transform)
    
    # Plot predictions using the utility function
    plot_predictions(y_test_true, y_test_pred, log_transform)
    
    # Get feature importance
    feature_importance = get_feature_importance(model, preprocessor, feature_categories)
    
    # Print total time
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")
    
    return model, metrics, feature_importance

# Run the main function if this script is executed
if __name__ == "__main__":
    # Set to False for faster execution during development
    model, metrics, feature_importance = main(tune_hyperparams=True, log_transform=True) 