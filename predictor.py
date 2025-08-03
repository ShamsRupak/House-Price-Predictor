"""
House Price Predictor
Predicts housing prices using machine learning models.
"""

from sklearn.datasets import fetch_california_housing
import pandas as pd
import numpy as np


def load_housing_data():
    """Load California housing dataset."""
    housing = fetch_california_housing()
    
    # Create DataFrame for easier handling
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['Price'] = housing.target
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"\nFeatures: {list(housing.feature_names)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    return df, housing


def main():
    """Main execution function."""
    print("🏠 House Price Predictor")
    print("=" * 50)
    
    # Load data
    df, housing = load_housing_data()


if __name__ == "__main__":
    main()
