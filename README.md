# Stock Market Prediction Model

A simple machine learning model for stock price prediction using Python and Scikit-learn. This project includes two versions: a comprehensive model with real data fetching and a simplified demo version.

## 🚀 Quick Start

### Option 1: Simple Demo (Recommended for beginners)
```bash
python simple_stock_predictor.py
```

### Option 2: Full Model with Real Data
```bash
python stock_prediction.py
```

## 📋 Requirements

Install the required packages:
```bash
pip install -r requirements.txt
```

## 📁 Files Description

- **`simple_stock_predictor.py`** - Easy-to-use demo version with sample data
- **`stock_prediction.py`** - Full-featured model with real stock data fetching
- **`requirements.txt`** - Python dependencies
- **`README.md`** - This file

## 🔧 How It Works

### Features Used
The model uses various technical indicators as features:
- Price changes (1-day, 2-day, 5-day)
- Moving averages (5-day, 20-day, 50-day)
- Price vs moving average ratios
- Volume indicators
- Volatility measures
- RSI (Relative Strength Index)

### Machine Learning Model
- **Random Forest Regressor**: Main prediction model
- **Linear Regression**: Alternative model option
- **Target**: Next day's price change percentage

## 📊 Model Performance

The model predicts:
- Daily price changes
- Price trends (upward/downward)
- Future stock prices

**Note**: This is for educational purposes only. Real stock predictions require much more sophisticated analysis.

## 🎯 Usage Examples

### Simple Demo
```python
# Run the simple demo
python simple_stock_predictor.py
```

### Full Model
```python
# Run with real stock data
python stock_prediction.py

# Enter stock symbol when prompted (e.g., AAPL, GOOGL, MSFT)
# Choose model type (random_forest or linear)
```

## 📈 Sample Output

```
=== Simple Stock Market Prediction Model ===
Creating sample stock data...
Created 365 days of sample data
Creating technical indicators...
Features created successfully!
Training prediction model...
Model trained successfully!
Mean Squared Error: 0.000123
Training samples: 234
Test samples: 59

=== Prediction Results ===
Current Price: $112.45
Predicted Change: 0.85%
Predicted Price: $113.41
Prediction: UPWARD trend 📈
```

## ⚠️ Important Disclaimers

1. **Educational Purpose Only**: This model is designed for learning machine learning concepts
2. **Not Financial Advice**: Do not use predictions for actual trading decisions
3. **Market Uncertainty**: Stock markets are inherently unpredictable
4. **Model Limitations**: This is a simplified model with limited features

## 🛠️ Customization

### Adding New Features
You can add more technical indicators in the `create_features()` function:
- MACD
- Bollinger Bands
- Stochastic Oscillator
- More moving averages

### Using Different Models
The code supports different ML models:
- Random Forest (default)
- Linear Regression
- You can add more models from scikit-learn

## 🔍 Troubleshooting

### Common Issues
1. **Import Errors**: Make sure all requirements are installed
2. **Data Fetching Issues**: Check internet connection for real data
3. **Plot Display**: Ensure matplotlib backend is properly configured

### Solutions
```bash
# Reinstall requirements
pip install -r requirements.txt

# For plotting issues on Windows
pip install tkinter
```

## 📚 Learning Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Technical Analysis Indicators](https://www.investopedia.com/technical-analysis-4689657)

## 🤝 Contributing

Feel free to improve this model by:
- Adding more technical indicators
- Implementing different ML algorithms
- Improving visualization
- Adding backtesting capabilities

## 📄 License

This project is for educational purposes. Use at your own risk.

---

**Happy Learning! 📚📈**
