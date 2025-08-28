import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def create_sample_stock_data(days=365):
    """Create sample stock data for demonstration"""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=days, freq='D')
    
    # Generate realistic stock prices
    base_price = 100
    prices = [base_price]
    for i in range(1, days):
        change = np.random.normal(0.0005, 0.02)
        new_price = prices[-1] * (1 + change)
        prices.append(max(new_price, 1))
    
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, days)
    })
    df.set_index('Date', inplace=True)
    return df

def create_features(df):
    """Create technical indicators as features"""
    # Price changes
    df['Price_Change'] = df['Close'].pct_change()
    df['Price_Change_2'] = df['Close'].pct_change(2)
    df['Price_Change_5'] = df['Close'].pct_change(5)
    
    # Moving averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    
    # Price vs moving averages
    df['Price_vs_MA5'] = df['Close'] / df['MA_5']
    df['Price_vs_MA20'] = df['Close'] / df['MA_20']
    
    # Volume features
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # Volatility
    df['Volatility'] = df['Price_Change'].rolling(window=20).std()
    
    # Target: Next day's price change
    df['Target'] = df['Close'].shift(-1) / df['Close'] - 1
    
    return df

def main():
    print("🚀 Quick Stock Market Prediction Demo")
    print("=" * 50)
    
    # Create data
    print("📊 Creating sample stock data...")
    df = create_sample_stock_data(365)
    
    # Create features
    print("🔧 Creating technical indicators...")
    df = create_features(df)
    
    # Prepare data
    feature_columns = [
        'Price_Change', 'Price_Change_2', 'Price_Change_5',
        'MA_5', 'MA_20', 'MA_50', 'Price_vs_MA5', 'Price_vs_MA20',
        'Volume_Ratio', 'Volatility'
    ]
    
    df_clean = df.dropna()
    X = df_clean[feature_columns]
    y = df_clean['Target']
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"✅ Model trained successfully!")
    print(f"📈 Mean Squared Error: {mse:.6f}")
    print(f"📊 R² Score: {r2:.4f}")
    
    # Make prediction
    latest_data = df_clean[feature_columns].iloc[-1:].copy()
    prediction = model.predict(latest_data)[0]
    
    current_price = df_clean['Close'].iloc[-1]
    predicted_price = current_price * (1 + prediction)
    
    print(f"\n🎯 PREDICTION RESULTS")
    print(f"💰 Current Price: ${current_price:.2f}")
    print(f"📊 Predicted Change: {prediction*100:.2f}%")
    print(f"🎯 Predicted Price: ${predicted_price:.2f}")
    
    if prediction > 0:
        print("📈 Trend: UPWARD ⬆️")
    else:
        print("📉 Trend: DOWNWARD ⬇️")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\n🔍 TOP 5 MOST IMPORTANT FEATURES:")
    for i, row in feature_importance.head().iterrows():
        print(f"   {row['Feature']}: {row['Importance']:.4f}")
    
    print(f"\n⚠️  DISCLAIMER:")
    print(f"   This is a demonstration model for educational purposes only.")
    print(f"   Do not use for actual trading decisions!")
    print(f"   Real stock predictions require much more sophisticated analysis.")

if __name__ == "__main__":
    main()
