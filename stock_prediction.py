import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StockPredictor:
    def __init__(self, symbol='AAPL', period='1y'):
        """
        Initialize Stock Predictor
        
        Args:
            symbol (str): Stock symbol (default: 'AAPL')
            period (str): Data period (default: '1y')
        """
        self.symbol = symbol
        self.period = period
        self.data = None
        self.model = None
        self.features = None
        
    def fetch_data(self):
        """Fetch stock data using yfinance"""
        print(f"Fetching data for {self.symbol}...")
        try:
            stock = yf.Ticker(self.symbol)
            self.data = stock.history(period=self.period)
            print(f"Successfully fetched {len(self.data)} days of data")
            return True
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def create_features(self):
        """Create technical indicators as features"""
        if self.data is None:
            print("No data available. Please fetch data first.")
            return False
            
        df = self.data.copy()
        
        # Basic price features
        df['Price_Change'] = df['Close'].pct_change()
        df['High_Low_Ratio'] = df['High'] / df['Low']
        df['Open_Close_Ratio'] = df['Open'] / df['Close']
        
        # Moving averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # Price relative to moving averages
        df['Price_vs_MA5'] = df['Close'] / df['MA_5']
        df['Price_vs_MA20'] = df['Close'] / df['MA_20']
        df['Price_vs_MA50'] = df['Close'] / df['MA_50']
        
        # Volume features
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Volatility
        df['Volatility'] = df['Price_Change'].rolling(window=20).std()
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Target variable: Next day's price change
        df['Target'] = df['Close'].shift(-1) / df['Close'] - 1
        
        # Remove rows with NaN values
        df = df.dropna()
        
        self.data = df
        print(f"Created features. Final dataset has {len(df)} rows")
        return True
    
    def prepare_data(self):
        """Prepare features and target for training"""
        if self.data is None:
            print("No data available. Please fetch and create features first.")
            return False
            
        # Select features for training
        feature_columns = [
            'Price_Change', 'High_Low_Ratio', 'Open_Close_Ratio',
            'MA_5', 'MA_20', 'MA_50', 'Price_vs_MA5', 'Price_vs_MA20', 'Price_vs_MA50',
            'Volume_Ratio', 'Volatility', 'RSI'
        ]
        
        # Remove any features that might have NaN values
        available_features = [col for col in feature_columns if col in self.data.columns]
        
        X = self.data[available_features]
        y = self.data['Target']
        
        # Remove any rows with NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        self.features = available_features
        print(f"Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y
    
    def train_model(self, model_type='random_forest'):
        """Train the prediction model"""
        X, y = self.prepare_data()
        
        if X is None or len(X) == 0:
            print("No valid data for training")
            return False
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Choose model
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == 'linear':
            self.model = LinearRegression()
        else:
            print(f"Unknown model type: {model_type}")
            return False
        
        # Train model
        print(f"Training {model_type} model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"Mean Squared Error: {mse:.6f}")
        print(f"R² Score: {r2:.4f}")
        
        return True
    
    def predict_next_day(self):
        """Predict the next day's price change"""
        if self.model is None:
            print("No trained model available")
            return None
        
        if self.data is None or len(self.data) == 0:
            print("No data available for prediction")
            return None
        
        # Get the latest data point
        latest_data = self.data[self.features].iloc[-1:].values
        
        # Make prediction
        prediction = self.model.predict(latest_data)[0]
        
        current_price = self.data['Close'].iloc[-1]
        predicted_change = prediction
        predicted_price = current_price * (1 + predicted_change)
        
        return {
            'current_price': current_price,
            'predicted_change': predicted_change,
            'predicted_price': predicted_price,
            'predicted_change_percent': predicted_change * 100
        }
    
    def plot_predictions(self, days=30):
        """Plot historical data and predictions"""
        if self.model is None:
            print("No trained model available")
            return
        
        # Get recent data
        recent_data = self.data.tail(days).copy()
        
        # Make predictions for each day
        predictions = []
        for i in range(len(recent_data)):
            features = recent_data[self.features].iloc[i:i+1].values
            pred = self.model.predict(features)[0]
            predictions.append(pred)
        
        recent_data['Predicted_Change'] = predictions
        recent_data['Predicted_Price'] = recent_data['Close'] * (1 + recent_data['Predicted_Change'])
        
        # Plot
        plt.figure(figsize=(15, 8))
        
        plt.subplot(2, 1, 1)
        plt.plot(recent_data.index, recent_data['Close'], label='Actual Price', linewidth=2)
        plt.plot(recent_data.index, recent_data['Predicted_Price'], label='Predicted Price', 
                linestyle='--', alpha=0.7)
        plt.title(f'{self.symbol} Stock Price Prediction')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 1, 2)
        plt.plot(recent_data.index, recent_data['Predicted_Change'] * 100, 
                label='Predicted Change %', color='orange')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.title('Predicted Daily Price Change')
        plt.ylabel('Change (%)')
        plt.xlabel('Date')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the stock prediction model"""
    print("=== Stock Market Prediction Model ===")
    print("This is a simple ML model for stock price prediction")
    print("Note: This is for educational purposes only. Do not use for actual trading decisions.\n")
    
    # Initialize predictor
    symbol = input("Enter stock symbol (default: AAPL): ").strip().upper() or 'AAPL'
    predictor = StockPredictor(symbol=symbol)
    
    # Fetch data
    if not predictor.fetch_data():
        print("Failed to fetch data. Using sample data instead...")
        # Create sample data for demonstration
        dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
        np.random.seed(42)
        base_price = 150
        prices = [base_price]
        for i in range(1, len(dates)):
            change = np.random.normal(0, 0.02)  # 2% daily volatility
            prices.append(prices[-1] * (1 + change))
        
        predictor.data = pd.DataFrame({
            'Open': prices,
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)
        print("Created sample data for demonstration")
    
    # Create features
    if not predictor.create_features():
        print("Failed to create features")
        return
    
    # Train model
    model_type = input("Choose model type (random_forest/linear, default: random_forest): ").strip() or 'random_forest'
    if not predictor.train_model(model_type):
        print("Failed to train model")
        return
    
    # Make prediction
    prediction = predictor.predict_next_day()
    if prediction:
        print(f"\n=== Prediction for {symbol} ===")
        print(f"Current Price: ${prediction['current_price']:.2f}")
        print(f"Predicted Change: {prediction['predicted_change_percent']:.2f}%")
        print(f"Predicted Price: ${prediction['predicted_price']:.2f}")
        
        if prediction['predicted_change'] > 0:
            print("Prediction: UPWARD trend")
        else:
            print("Prediction: DOWNWARD trend")
    
    # Plot results
    plot_choice = input("\nWould you like to see the prediction plot? (y/n, default: y): ").strip().lower() or 'y'
    if plot_choice == 'y':
        predictor.plot_predictions()
    
    print("\n=== Model Summary ===")
    print(f"Stock: {symbol}")
    print(f"Model: {model_type}")
    print(f"Features used: {len(predictor.features)}")
    print("Features:", ', '.join(predictor.features))
    
    print("\nDisclaimer: This model is for educational purposes only.")
    print("Stock market predictions are inherently uncertain and should not be used for actual trading decisions.")

if __name__ == "__main__":
    main()
