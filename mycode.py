import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# Enhanced data loading with error handling
def load_data(filepath):
    try:
        # Try reading with different date formats and handle mixed types
        df = pd.read_csv(filepath, low_memory=False)
        
        # Identify date column (case-insensitive)
        date_col = next((col for col in df.columns if 'date' in col.lower()), None)
        if not date_col:
            raise ValueError("No date column found")
        
        # Convert date with multiple format attempts
        for fmt in ['%d/%m/%Y', '%m/%d/%Y', '%Y-%m-%d']:
            try:
                df['Date'] = pd.to_datetime(df[date_col], format=fmt, errors='raise')
                break
            except:
                continue
        else:
            df['Date'] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Identify sales column
        sales_col = next((col for col in df.columns if 'sales' in col.lower()), None)
        if not sales_col:
            raise ValueError("No sales column found")
        df = df.rename(columns={sales_col: 'Weekly_Sales'})
        
        # Sort and filter
        df = df.sort_values('Date').reset_index(drop=True)
        df = df[['Date', 'Weekly_Sales']].dropna()
        
        # Aggregate to weekly level if needed
        if len(df['Date'].unique()) < len(df):
            df = df.groupby('Date')['Weekly_Sales'].sum().reset_index()
        
        return df
    except Exception as e:
        print(f"Data loading error: {str(e)}")
        print("Columns found:", list(df.columns))
        raise

# Feature engineering with safety checks
def create_features(df, min_lag=4):
    # Basic time features
    df['Day'] = df['Date'].dt.day
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    
    # Only create lag features if we have enough data
    if len(df) > min_lag:
        df['Lag_1'] = df['Weekly_Sales'].shift(1)
        df['Lag_4'] = df['Weekly_Sales'].shift(4)
        df['Rolling_Mean_4'] = df['Weekly_Sales'].rolling(4, min_periods=1).mean()
        df = df.dropna(subset=['Lag_4'])
    else:
        print("Warning: Insufficient data for lag features")
        df['Lag_1'] = df['Weekly_Sales'].shift(1).fillna(method='bfill')
        df['Lag_4'] = df['Weekly_Sales'].shift(4).fillna(df['Weekly_Sales'].mean())
        df['Rolling_Mean_4'] = df['Weekly_Sales'].rolling(4, min_periods=1).mean()
    
    return df

# Main workflow with enhanced validation
def sales_forecast(filepath):
    # 1. Load data
    df = load_data(filepath)
    print(f"Loaded {len(df)} records after preprocessing")
    
    if len(df) < 10:
        raise ValueError(f"Only {len(df)} records available. Need at least 10.")
    
    # 2. Feature engineering
    df = create_features(df)
    print(f"{len(df)} records after feature engineering")
    
    # 3. Smart train-test split (ensure min test size)
    test_size = max(2, int(len(df) * 0.1))  # At least 4 weeks for testing
    train_size = len(df) - test_size
    
    if train_size < 4:
        raise ValueError(f"Only {train_size} training records. Need at least 10.")
    
    train = df.iloc[:train_size]
    test = df.iloc[train_size:]
    
    print(f"Train: {len(train)} records, Test: {len(test)} records")
    
    # 4. Prepare features
    features = ['Day', 'Month', 'Year', 'Lag_1', 'Lag_4', 'Rolling_Mean_4']
    target = 'Weekly_Sales'
    
    X_train = train[features]
    y_train = train[target]
    X_test = test[features]
    y_test = test[target]
    
    # 5. Train model
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 6. Evaluate
    test_pred = model.predict(X_test)
    print("\nModel Performance:")
    print(f"MAE: ${mean_absolute_error(y_test, test_pred):,.0f}")
    print(f"RMSE: ${np.sqrt(mean_squared_error(y_test, test_pred)):,.0f}")
    
    # 7. Forecast next 4 weeks
    last_date = df['Date'].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=4, freq='W')
    future_df = pd.DataFrame({'Date': future_dates})
    
    # Create future features
    future = pd.concat([df, future_df]).reset_index(drop=True)
    future = create_features(future)
    future = future.tail(4)
    
    # Predict
    future['Forecast'] = model.predict(future[features])
    
    # 8. Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(train['Date'], train[target], label='Training Data')
    plt.plot(test['Date'], test[target], 'g-', label='Actual Sales')
    plt.plot(test['Date'], test_pred, 'r--', label='Test Predictions')
    plt.plot(future['Date'], future['Forecast'], 'ko-', label='Forecast')
    plt.title('Sales Forecasting', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Weekly Sales ($)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('forecast_plot.png')
    
    # 9. Save results
    future[['Date', 'Forecast']].to_csv('forecast_results.csv', index=False)
    print("\nForecast saved to forecast_results.csv")
    print("Visualization saved to forecast_plot.png")
    
    return future[['Date', 'Forecast']]

# Execute with robust error handling
if __name__ == "__main__":
    try:
        file_path = r"C:\Users\Sibgha Mughal\Desktop\Sales Forecasting Description\train.csv"
        forecast = sales_forecast(file_path)
        print("\nNext 4 Weeks Forecast:")
        print(forecast)
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Troubleshooting Tips:")
        print("1. Check your CSV file has columns named 'Date' and 'Weekly_Sales'")
        print("2. Ensure at least 3 months of historical data")
        print("3. Verify date format (dd/mm/yyyy or mm/dd/yyyy)")
        print("4. Check for missing values in sales data")
        print("5. If using large dataset, try reducing lag window")