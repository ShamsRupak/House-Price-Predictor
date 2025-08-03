"""
House Price Predictor
Predicts housing prices using machine learning models.
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse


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


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance."""
    print("\nEvaluating model performance...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Performance Metrics:")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Price unit is in hundreds of thousands
    print(f"\nAverage prediction error: ${rmse * 100000:.2f}")
    
    return y_pred


def plot_predictions(y_test, y_pred, title="Predicted vs Actual House Prices"):
    """Plot predicted vs actual prices."""
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Scatter plot with improved styling
    scatter = ax.scatter(y_test, y_pred, alpha=0.6, 
                        c=np.abs(y_test - y_pred), cmap='coolwarm',
                        edgecolors='black', linewidth=0.5, s=50)
    
    # Perfect prediction line
    min_price = min(y_test.min(), y_pred.min())
    max_price = max(y_test.max(), y_pred.max())
    ax.plot([min_price, max_price], [min_price, max_price], 
            'r--', lw=2, label='Perfect Prediction')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Prediction Error', rotation=270, labelpad=20)
    
    # Labels and title
    ax.set_xlabel('Actual Price ($100k)', fontsize=14)
    ax.set_ylabel('Predicted Price ($100k)', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add metrics annotation
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    textstr = f'R² Score: {r2:.3f}\nRMSE: ${rmse*100000:,.0f}'
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
    
    ax.legend()
    plt.tight_layout()
    plt.show()


def train_and_evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Train and evaluate a regression model."""
    print(f"\n" + "="*50)
    print(model_name.upper())
    print("="*50)
    
    # Train model
    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)
    print("Model training complete!")
    
    # Evaluate
    y_pred = evaluate_model(model, X_test, y_test)
    
    return y_pred


def train_ridge_regression(X_train, y_train, alpha=1.0):
    """Train a Ridge Regression model."""
    print(f"\nTraining Ridge Regression model (alpha={alpha})...")
    
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)
    
    print("Model training complete!")
    return model


def explore_data(df):
    """Create visualizations for data exploration."""
    print("\nCreating data exploration visualizations...")
    
    # Select key features for visualization
    features_to_plot = ['MedInc', 'HouseAge', 'AveRooms', 'AveOccup', 'Price']
    df_subset = df[features_to_plot]
    
    # Create scatterplot matrix
    plt.figure(figsize=(12, 10))
    pd.plotting.scatter_matrix(df_subset, alpha=0.2, figsize=(12, 10), diagonal='kde')
    plt.suptitle('Feature Relationships Scatter Matrix', y=0.95)
    plt.tight_layout()
    plt.show()
    
    # Create correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def tune_ridge_with_gridsearch(X_train, y_train):
    """Tune Ridge Regression hyperparameters using Grid Search."""
    print("\nPerforming Grid Search for optimal alpha...")
    
    # Define parameter grid
    param_grid = {
        'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    
    # Create Ridge model
    ridge = Ridge(random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(ridge, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best alpha: {grid_search.best_params_['alpha']}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def predict_user_input(model, scaler, feature_names):
    """Allow user to input features and get price prediction."""
    print("\n" + "="*50)
    print("PREDICT CUSTOM HOUSE PRICE")
    print("="*50)
    print("\nEnter house features (press Enter to skip for default):")
    
    # Default values based on dataset means
    defaults = {
        'MedInc': 3.87,
        'HouseAge': 28.64,
        'AveRooms': 5.43,
        'AveBedrms': 1.10,
        'Population': 3070.66,
        'AveOccup': 3.07,
        'Latitude': 35.63,
        'Longitude': -119.57
    }
    
    user_input = []
    for feature in feature_names:
        try:
            value = input(f"{feature} (default: {defaults[feature]:.2f}): ")
            if value:
                user_input.append(float(value))
            else:
                user_input.append(defaults[feature])
        except ValueError:
            print(f"Invalid input, using default: {defaults[feature]}")
            user_input.append(defaults[feature])
    
    # Scale input and predict
    user_input = np.array(user_input).reshape(1, -1)
    user_input_scaled = scaler.transform(user_input)
    prediction = model.predict(user_input_scaled)[0]
    
    print(f"\nPredicted House Price: ${prediction * 100000:,.2f}")
    return prediction


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='House Price Predictor')
    parser.add_argument('--model', type=str, default='all',
                        choices=['linear', 'ridge', 'tuned', 'all'],
                        help='Model to train: linear, ridge, tuned, or all (default: all)')
    parser.add_argument('--no-viz', action='store_true',
                        help='Skip visualizations')
    parser.add_argument('--predict', action='store_true',
                        help='Enable custom prediction mode')
    return parser.parse_args()


def main():
    """Main execution function."""
    args = get_args()
    
    print("🏠 House Price Predictor")
    print("=" * 50)
    
    # Load data
    df, housing = load_housing_data()
    
    # Explore data if visualizations are enabled
    if not args.no_viz:
        explore_data(df)
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Feature scaling complete!")
    
    best_model = None
    best_pred = None
    
    # Train selected models
    if args.model in ['linear', 'all']:
        print("\n" + "="*50)
        print("LINEAR REGRESSION (No Scaling)")
        print("="*50)
        lr_model = train_linear_regression(X_train, y_train)
        lr_pred = evaluate_model(lr_model, X_test, y_test)
        if args.model == 'linear':
            best_model = lr_model
            best_pred = lr_pred
    
    if args.model in ['ridge', 'all']:
        print("\n" + "="*50)
        print("RIDGE REGRESSION (With Scaling)")
        print("="*50)
        ridge_model = train_ridge_regression(X_train_scaled, y_train, alpha=1.0)
        ridge_pred = evaluate_model(ridge_model, X_test_scaled, y_test)
        if args.model == 'ridge':
            best_model = ridge_model
            best_pred = ridge_pred
    
    if args.model in ['tuned', 'all']:
        print("\n" + "="*50)
        print("RIDGE REGRESSION WITH GRID SEARCH")
        print("="*50)
        tuned_ridge = tune_ridge_with_gridsearch(X_train_scaled, y_train)
        tuned_pred = evaluate_model(tuned_ridge, X_test_scaled, y_test)
        if args.model == 'tuned':
            best_model = tuned_ridge
            best_pred = tuned_pred
    
    # Use the best performing model for visualization
    if args.model == 'all':
        best_model = tuned_ridge
        best_pred = tuned_pred
    
    # Visualize predictions if enabled
    if not args.no_viz and best_pred is not None:
        plot_predictions(y_test, best_pred)
    
    # Ask user if they want to predict custom price
    if args.predict or (not args.no_viz and input("\nWould you like to predict a custom house price? (y/n): ").lower() == 'y'):
        predict_user_input(best_model, scaler, housing.feature_names)


if __name__ == "__main__":
    main()
