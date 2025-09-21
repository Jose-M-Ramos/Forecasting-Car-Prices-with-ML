# Forecasting Car Prices with Machine Learning Methods

This project implements various machine learning models to predict car prices using a comprehensive dataset. The models include Elastic Net regression, Random Forest, and XGBoost, with detailed analysis of their performance and feature importance.

## Data Sources

The project uses two main data sources:

1. **Car Specifications Data**
   - Source: [CarQuery API](https://www.carqueryapi.com/)
   - File: `Carquery_API_2003-2020.csv`
   - Contains detailed specifications for various car models from 2003 to 2020
   - Includes information about engine specifications, dimensions, and other technical details

2. **Market Price Data**
   - Source: [CIS Automotive Dataset](https://www.kaggle.com/datasets/abrahamjp/cis-automotive-sample)
   - File: `CIS_Automotive_Kaggle_Sample.csv`
   - Contains market prices and sales data for various vehicles
   - Includes information about pricing, sales volume, and market segments

The data processing pipeline merges these datasets using robust matching algorithms to create a comprehensive dataset for price prediction.

## Project Structure

```
.
├── src/
│   ├── analyses/           # Model implementation files
│   │   ├── model_training.py    # Elastic Net regression implementation
│   │   ├── random_forest.py     # Random forest implementation
│   │   └── xgboost_model.py     # XGBoost implementation
│   ├── data/              # Data processing scripts
│   │   ├── _clean_merged_data.py
│   │   ├── _merge.py
│   │   ├── _matching.py
│   │   ├── _load_data.py
│   │   ├── _sample_split.py
│   │   └── api.py
│   └── utils/             # Utility functions
│       ├── custom_transformers.py  # Custom data transformers
│       └── model_utils.py      # Shared model utilities
├── notebooks/             # Jupyter notebooks for analysis
│   ├── Eda.ipynb         # Exploratory Data Analysis
│   ├── ElasticNet.ipynb  # Elastic Net regression analysis
│   ├── random_forest.ipynb     # Random Forest analysis
│   └── XGBoost.ipynb     # XGBoost analysis
├── raw_data/             # Original and processed datasets
│   ├── Carquery_API_2003-2020.csv
│   ├── Cleaned_CIS_Automotive.csv
│   ├── merged_data.csv
│   └── final_dataset.csv
└── figures/              # Generated plots and visualizations
```

## Features

- Data preprocessing and cleaning
  - Handling of categorical and numerical features
  - Custom data transformers for imputation
  - Robust model matching between datasets
  - Data merging and validation
- Multiple model implementations
  - Elastic Net regression with L1/L2 regularization
  - Random Forest with hyperparameter tuning
  - XGBoost with advanced configurations
- Comprehensive model evaluation
  - Multiple metrics (MSE, RMSE, MAE, R²)
  - Cross-validation
  - Feature importance analysis
  - Residual analysis
- Visualization capabilities
  - Model performance plots
  - Feature importance plots
  - Residual plots
  - Prediction vs Actual plots
- Support for both log-transformed and original target variables
- Detailed Jupyter notebooks for each analysis step

## Requirements

- Python 3.8+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- xgboost
- feature-engine
- polars
- pyarrow
- rapidfuzz

## Installation

1. Clone the repository
2. Create a new conda environment using the provided environment.yml:
   ```bash
   conda env create -f environment.yml
   ```
3. Activate the environment:
   ```bash
   conda activate car-price-forecasting
   ```

## Usage

1. Data Processing:
   - Run the data processing scripts in the `src/data` directory to prepare the datasets
   - The processed data will be saved in the `raw_data` directory

2. Model Training:
   - Use the notebooks in the `notebooks` directory to train and evaluate models
   - Each notebook contains detailed analysis and visualization of results

3. Results:
   - Generated plots and visualizations are saved in the `figures` directory
   - Model performance metrics and analysis are documented in the notebooks

