"""
Test script for cross-validation with synthetic data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data

def create_synthetic_stock_data(start_date, end_date, symbol="SYNTH"):
    """Create synthetic stock data for testing."""
    # Create date range (business days only)
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    # Create synthetic price data
    n_days = len(dates)
    initial_price = 100.0
    
    # Generate random walk prices
    returns = np.random.normal(0.0005, 0.02, n_days)  # Small positive drift
    prices = [initial_price]
    
    for i in range(1, n_days):
        new_price = prices[-1] * (1 + returns[i])
        # Ensure positive prices
        new_price = max(new_price, 0.01)
        prices.append(new_price)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Open': prices,
        'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'Low': [p * (1 - abs(np.random.random() * 0.02)) for p in prices],
        'Close': prices,
        'Adj Close': prices,
        'Volume': [np.random.randint(1000000, 10000000) for _ in prices]
    }, index=dates)
    
    # Add technical indicators
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    df['RSI'] = 30 + np.random.random(len(df)) * 40  # RSI between 30-70
    
    return {symbol: df}

def test_walk_forward_cv():
    """Test the WalkForwardCV class."""
    print("Testing WalkForwardCV...")
    
    # Create a WalkForwardCV instance
    cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
    
    # Test with a date range
    start_date = "2020-01-01"
    end_date = "2022-12-31"
    
    splits = cv.split(start_date, end_date)
    
    print(f"Generated {len(splits)} splits:")
    for i, split in enumerate(splits):
        print(f"  Split {i+1}:")
        print(f"    Train: {split['train_start']} to {split['train_end']}")
        print(f"    Test:  {split['test_start']} to {split['test_end']}")
        
    # Validate splits
    is_valid = cv.validate_splits(splits)
    print(f"Splits are valid: {is_valid}")
    
    return splits, is_valid

def test_data_quality():
    """Test data quality validation functions."""
    print("\nTesting data quality validation...")
    
    # Create sample data with some issues
    dates = pd.date_range(start="2020-01-01", end="2020-01-31", freq="D")
    # Filter to business days only
    dates = dates[dates.weekday < 5]
    
    data = {
        "SYNTH": pd.DataFrame({
            "Open": [100, 101, 102, None, 104, 105, 106, 107, 108, 109] + [110+i for i in range(len(dates)-10)],
            "High": [102, 103, 104, 105, 106, 107, 108, 109, 110, 111] + [112+i for i in range(len(dates)-10)],
            "Low": [98, 99, 100, 101, 102, 103, 104, 105, 106, 107] + [108+i for i in range(len(dates)-10)],
            "Close": [101, 102, 103, 104, 105, 106, 107, 108, 109, 500] + [111+i for i in range(len(dates)-10)],  # Outlier
            "Volume": [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900] + [2000+i*100 for i in range(len(dates)-10)]
        }, index=dates)
    }
    
    # Validate data quality
    issues = validate_data_quality(data)
    
    print("Data quality issues found:")
    for symbol, symbol_issues in issues.items():
        print(f"  {symbol}:")
        if symbol_issues:
            for issue in symbol_issues:
                print(f"    - {issue}")
        else:
            print("    No issues found")
            
    # Test handling missing data
    print("\nTesting missing data handling...")
    cleaned_data = {}
    for symbol, df in data.items():
        print(f"  {symbol}:")
        print(f"    Before: {df.isnull().sum().sum()} missing values")
        cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
        print(f"    After:  {cleaned_data[symbol].isnull().sum().sum()} missing values")
        
    return issues

if __name__ == "__main__":
    print("Running cross-validation utilities tests with synthetic data...\n")
    
    # Test WalkForwardCV
    splits, is_valid = test_walk_forward_cv()
    
    # Test data quality validation
    issues = test_data_quality()
    
    print("\nAll tests completed successfully!")