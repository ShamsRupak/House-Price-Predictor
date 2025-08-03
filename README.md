# 🏠 House-Price-Predictor

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning project that predicts housing prices based on multiple features using the California Housing dataset.

## 📋 Description

This project implements and compares Linear Regression and Ridge Regression models to predict house prices in California. The models consider features like:
- Median income in block group
- House age
- Average number of rooms
- Average number of bedrooms
- Population in block group
- Average occupancy
- Location (Latitude/Longitude)

## 🚀 Features

- ✅ Data exploration with scatter matrix visualization
- 📊 Interactive price predictions
- 🎯 Model comparison (Linear vs Ridge Regression)
- 📈 Feature scaling with StandardScaler
- 🔥 Comprehensive evaluation metrics (MSE, RMSE, R²)
- 💡 User input support for custom predictions

## 🛠️ Tech Stack

- **Python 3.8+**
- **scikit-learn** - Machine Learning algorithms
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualizations

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/ShamsRupak/House-Price-Predictor.git
cd House-Price-Predictor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎮 Usage

### Basic Usage

Run the predictor:
```bash
python predictor.py
```

The program will:
1. Load and explore the California Housing dataset
2. Display feature relationship visualizations
3. Train both Linear and Ridge Regression models
4. Show performance metrics for each model
5. Plot predicted vs actual prices
6. Optionally allow you to input custom features for prediction

### Sample Output

```
Model Performance Metrics:
Mean Squared Error (MSE): 0.5558
Root Mean Squared Error (RMSE): 0.7456
R² Score: 0.5757

Average prediction error: $74,558.92
```

## 📊 Visualizations

The project generates:
1. **Scatter Matrix** - Shows relationships between key features
2. **Predicted vs Actual Prices** - Visualizes model performance

## 🤖 Models

### Linear Regression
- Basic regression without regularization
- Fast training, good baseline performance

### Ridge Regression
- L2 regularization to prevent overfitting
- Better generalization with scaled features
- Default alpha = 1.0

## 📁 Project Structure

```
House-Price-Predictor/
├── predictor.py         # Main prediction script
├── requirements.txt     # Python dependencies
├── README.md           # Project documentation
└── .gitignore          # Git ignore file
```

## 📝 Brief Explanation of Linear Regression

Linear Regression is a fundamental machine learning algorithm that models the relationship between features (X) and target values (y) using a linear equation:

```
y = b0 + b1*x1 + b2*x2 + ... + bn*xn
```

Where:
- `y` is the predicted house price
- `x1, x2, ..., xn` are the features (income, rooms, etc.)
- `b0` is the intercept
- `b1, b2, ..., bn` are the coefficients

The model learns these coefficients during training to minimize prediction errors.

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- California Housing dataset from scikit-learn
- scikit-learn documentation and examples

---

⭐ If you found this project helpful, please give it a star!

Created with ❤️ by [Shams Rupak](https://github.com/ShamsRupak)
