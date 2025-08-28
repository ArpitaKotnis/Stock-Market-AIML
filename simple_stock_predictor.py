import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

def create_sample_stock_data(days=365):
    """Create sample stock data for demonstration"""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=days, freq='D')
    
    # Generate realistic stock prices
    base_price = 100
    prices = [base_price]
    for i in range(1, days):
        # Random walk with some trend
        change = np.random.normal(0.0005, 0.02)  # Small positive trend, 2% volatility
        new_price = prices[-1] * (1 + change)
        prices.append(max(new_price, 1))  # Ensure price doesn't go negative
    
    # Create DataFrame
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

def train_stock_predictor(df):
    """Train a Random Forest model for stock prediction"""
    # Select features
    feature_columns = [
        'Price_Change', 'Price_Change_2', 'Price_Change_5',
        'MA_5', 'MA_20', 'MA_50', 'Price_vs_MA5', 'Price_vs_MA20',
        'Volume_Ratio', 'Volatility'
    ]
    
    # Prepare data
    df_clean = df.dropna()
    X = df_clean[feature_columns]
    y = df_clean['Target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    
    print(f"Model trained successfully!")
    print(f"Mean Squared Error: {mse:.6f}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    return model, feature_columns

def predict_next_day(model, df, feature_columns):
    """Predict the next day's stock price change"""
    # Get the latest data point as a DataFrame with proper column names
    latest_data = df[feature_columns].iloc[-1:].copy()
    prediction = model.predict(latest_data)[0]
    
    current_price = df['Close'].iloc[-1]
    predicted_price = current_price * (1 + prediction)
    
    return {
        'current_price': current_price,
        'predicted_change': prediction,
        'predicted_price': predicted_price,
        'predicted_change_percent': prediction * 100
    }

def plot_results(df, model, feature_columns, days=60):
    """Plot historical data and predictions"""
    recent_data = df.tail(days).copy()
    
    # Make predictions for each day
    predictions = []
    for i in range(len(recent_data)):
        # Get features as DataFrame with proper column names
        features = recent_data[feature_columns].iloc[i:i+1].copy()
        pred = model.predict(features)[0]
        predictions.append(pred)
    
    recent_data['Predicted_Change'] = predictions
    recent_data['Predicted_Price'] = recent_data['Close'] * (1 + recent_data['Predicted_Change'])
    
    # Plot
    plt.figure(figsize=(15, 10))
    
    # Price plot
    plt.subplot(3, 1, 1)
    plt.plot(recent_data.index, recent_data['Close'], label='Actual Price', linewidth=2, color='blue')
    plt.plot(recent_data.index, recent_data['Predicted_Price'], label='Predicted Price', 
            linestyle='--', alpha=0.7, color='red')
    plt.title('Stock Price Prediction Model')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Price change plot
    plt.subplot(3, 1, 2)
    plt.plot(recent_data.index, recent_data['Predicted_Change'] * 100, 
            label='Predicted Change %', color='orange')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.title('Predicted Daily Price Change')
    plt.ylabel('Change (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Volume plot
    plt.subplot(3, 1, 3)
    plt.plot(recent_data.index, recent_data['Volume'], label='Volume', color='green', alpha=0.7)
    plt.title('Trading Volume')
    plt.ylabel('Volume')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function - Simple Stock Prediction Demo"""
    print("=== Simple Stock Market Prediction Model ===")
    print("This is a demonstration model using sample data")
    print("For educational purposes only!\n")
    
    # Create sample data
    print("Creating sample stock data...")
    df = create_sample_stock_data(365)
    print(f"Created {len(df)} days of sample data")
    
    # Create features
    print("Creating technical indicators...")
    df = create_features(df)
    print("Features created successfully!")
    
    # Train model
    print("Training prediction model...")
    model, feature_columns = train_stock_predictor(df)
    
    # Make prediction
    prediction = predict_next_day(model, df, feature_columns)
    
    print(f"\n=== Prediction Results ===")
    print(f"Current Price: ${prediction['current_price']:.2f}")
    print(f"Predicted Change: {prediction['predicted_change_percent']:.2f}%")
    print(f"Predicted Price: ${prediction['predicted_price']:.2f}")
    
    if prediction['predicted_change'] > 0:
        print("Prediction: UPWARD trend 📈")
    else:
        print("Prediction: DOWNWARD trend 📉")
    
    # Show plot
    print("\nGenerating visualization...")
    plot_results(df, model, feature_columns)
    
    print("\n=== Model Information ===")
    print(f"Features used: {len(feature_columns)}")
    print("Features:", ', '.join(feature_columns))
    print("\n⚠️  Disclaimer: This is a demonstration model only!")
    print("   Real stock predictions require much more sophisticated analysis.")

if __name__ == "__main__":
    main()
