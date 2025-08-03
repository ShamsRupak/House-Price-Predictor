"""
House Price Predictor
Predicts housing prices using machine learning models.
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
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


def prepare_data(df):
    """Prepare data for training."""
    # Separate features and target
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def train_linear_regression(X_train, y_train):
    """Train a Linear Regression model."""
    print("\nTraining Linear Regression model...")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("Model training complete!")
    return model


def main():
    """Main execution function."""
    print("🏠 House Price Predictor")
    print("=" * 50)
    
    # Load data
    df, housing = load_housing_data()
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Train model
    model = train_linear_regression(X_train, y_train)


if __name__ == "__main__":
    main()
