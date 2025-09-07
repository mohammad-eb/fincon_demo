"""
Test cross-validation functionality within FINCON system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fincon_cv_test")

# Import FINCON components
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data

def create_synthetic_stock_data(start_date, end_date, symbols=["SYNTH"]):
    """Create synthetic stock data for testing."""
    result = {}
    
    # Create date range (business days only)
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    for symbol in symbols:
        # Create synthetic price data
        n_days = len(dates)
        initial_price = 100.0 + np.random.random() * 50  # Random initial price between 100-150
        
        # Generate random walk prices with trend
        trend = np.random.normal(0.0002, 0.0001)  # Small trend
        volatility = 0.01 + np.random.random() * 0.02  # Random volatility
        returns = np.random.normal(trend, volatility, n_days)
        prices = [initial_price]
        
        for i in range(1, n_days):
            new_price = prices[-1] * (1 + returns[i])
            # Ensure positive prices
            new_price = max(new_price, 0.01)
            prices.append(new_price)
        
        # Create DataFrame
        df = pd.DataFrame({
            'Open': [p * (1 - abs(np.random.normal(0, 0.005))) for p in prices],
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
        
        result[symbol] = df
    
    return result

def test_walk_forward_cv_comprehensive():
    """Comprehensive test of WalkForwardCV functionality."""
    print("Testing WalkForwardCV comprehensively...")
    
    # Test different configurations
    test_configs = [
        {"n_splits": 3, "train_size": 0.6, "test_size": 0.2},
        {"n_splits": 5, "train_size": 0.5, "test_size": 0.3},
        {"n_splits": 2, "train_size": 0.7, "test_size": 0.15}
    ]
    
    start_date = "2020-01-01"
    end_date = "2022-12-31"
    
    all_results = []
    
    for i, config in enumerate(test_configs):
        print(f"\nTest configuration {i+1}: {config}")
        
        # Create a WalkForwardCV instance
        cv = WalkForwardCV(**config)
        
        # Generate splits
        splits = cv.split(start_date, end_date)
        
        print(f"  Generated {len(splits)} splits:")
        for j, split in enumerate(splits):
            print(f"    Split {j+1}:")
            print(f"      Train: {split['train_start']} to {split['train_end']}")
            print(f"      Test:  {split['test_start']} to {split['test_end']}")
            
        # Validate splits
        is_valid = cv.validate_splits(splits)
        print(f"  Splits are valid: {is_valid}")
        
        # Test with synthetic data
        if splits and is_valid:
            # Test first split
            first_split = splits[0]
            train_data = create_synthetic_stock_data(
                first_split['train_start'], 
                first_split['train_end'], 
                ["TEST1", "TEST2"]
            )
            
            test_data = create_synthetic_stock_data(
                first_split['test_start'], 
                first_split['test_end'], 
                ["TEST1", "TEST2"]
            )
            
            print(f"  Train data: {len(train_data)} symbols")
            for symbol, df in train_data.items():
                print(f"    {symbol}: {df.shape}")
                
            print(f"  Test data: {len(test_data)} symbols")
            for symbol, df in test_data.items():
                print(f"    {symbol}: {df.shape}")
                
            # Validate data quality
            train_issues = validate_data_quality(train_data)
            test_issues = validate_data_quality(test_data)
            
            print(f"  Data quality issues - Train: {sum(len(issues) for issues in train_issues.values())}")
            print(f"  Data quality issues - Test: {sum(len(issues) for issues in test_issues.values())}")
            
            all_results.append({
                "config": config,
                "num_splits": len(splits),
                "is_valid": is_valid,
                "train_data_shape": {symbol: df.shape for symbol, df in train_data.items()},
                "test_data_shape": {symbol: df.shape for symbol, df in test_data.items()},
                "train_issues": sum(len(issues) for issues in train_issues.values()),
                "test_issues": sum(len(issues) for issues in test_issues.values())
            })
    
    return all_results

def test_edge_cases():
    """Test edge cases for WalkForwardCV."""
    print("\n" + "="*50)
    print("Testing edge cases...")
    print("="*50)
    
    # Test with very short date range
    print("Test 1: Very short date range")
    cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
    splits = cv.split("2022-01-01", "2022-01-10")
    print(f"  Generated {len(splits)} splits")
    
    # Test with invalid date range
    print("Test 2: Invalid date range (end before start)")
    try:
        splits = cv.split("2022-01-10", "2022-01-01")
        print(f"  Generated {len(splits)} splits")
    except Exception as e:
        print(f"  Exception as expected: {e}")
    
    # Test with single split
    print("Test 3: Single split")
    cv = WalkForwardCV(n_splits=1, train_size=0.7, test_size=0.2)
    splits = cv.split("2020-01-01", "2022-12-31")
    print(f"  Generated {len(splits)} splits")
    if splits:
        is_valid = cv.validate_splits(splits)
        print(f"  Splits are valid: {is_valid}")
    
    print("Edge case testing completed.")

def test_data_quality_validation():
    """Test data quality validation with various scenarios."""
    print("\n" + "="*50)
    print("Testing data quality validation...")
    print("="*50)
    
    # Create data with various issues
    dates = pd.bdate_range(start="2022-01-01", end="2022-01-31")
    
    # Normal data
    normal_data = {
        "NORMAL": pd.DataFrame({
            "Open": [100 + i*0.5 for i in range(len(dates))],
            "High": [101 + i*0.5 for i in range(len(dates))],
            "Low": [99 + i*0.5 for i in range(len(dates))],
            "Close": [100 + i*0.5 for i in range(len(dates))],
            "Volume": [1000000 + i*10000 for i in range(len(dates))]
        }, index=dates)
    }
    
    # Data with missing values
    missing_data = {
        "MISSING": pd.DataFrame({
            "Open": [100, 101, None, 103, 104] + [105 + i*0.5 for i in range(len(dates)-5)],
            "High": [101, 102, 103, 104, 105] + [106 + i*0.5 for i in range(len(dates)-5)],
            "Low": [99, 100, 101, 102, 103] + [104 + i*0.5 for i in range(len(dates)-5)],
            "Close": [100, 101, 102, 103, 104] + [105 + i*0.5 for i in range(len(dates)-5)],
            "Volume": [1000000, 1100000, 1200000, 1300000, 1400000] + [1500000 + i*10000 for i in range(len(dates)-5)]
        }, index=dates)
    }
    
    # Data with outliers
    outlier_data = {
        "OUTLIER": pd.DataFrame({
            "Open": [100, 101, 102, 103, 1000] + [105 + i*0.5 for i in range(len(dates)-5)],  # Outlier at index 4
            "High": [101, 102, 103, 104, 1001] + [106 + i*0.5 for i in range(len(dates)-5)],
            "Low": [99, 100, 101, 102, 999] + [104 + i*0.5 for i in range(len(dates)-5)],
            "Close": [100, 101, 102, 103, 1000] + [105 + i*0.5 for i in range(len(dates)-5)],
            "Volume": [1000000, 1100000, 1200000, 1300000, 1400000] + [1500000 + i*10000 for i in range(len(dates)-5)]
        }, index=dates)
    }
    
    # Test normal data
    print("Testing normal data...")
    normal_issues = validate_data_quality(normal_data)
    print(f"  Issues found: {sum(len(issues) for issues in normal_issues.values())}")
    
    # Test missing data
    print("Testing data with missing values...")
    missing_issues = validate_data_quality(missing_data)
    print(f"  Issues found: {sum(len(issues) for issues in missing_issues.values())}")
    for symbol, issues in missing_issues.items():
        for issue in issues:
            print(f"    {symbol}: {issue}")
    
    # Test outlier data
    print("Testing data with outliers...")
    outlier_issues = validate_data_quality(outlier_data)
    print(f"  Issues found: {sum(len(issues) for issues in outlier_issues.values())}")
    for symbol, issues in outlier_issues.items():
        for issue in issues:
            print(f"    {symbol}: {issue}")
    
    # Test handling missing data
    print("\nTesting missing data handling...")
    cleaned_data = {}
    for symbol, df in missing_data.items():
        print(f"  {symbol}:")
        print(f"    Before: {df.isnull().sum().sum()} missing values")
        cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
        print(f"    After:  {cleaned_data[symbol].isnull().sum().sum()} missing values")
    
    print("Data quality validation testing completed.")

if __name__ == "__main__":
    print("Running comprehensive cross-validation tests...")
    
    # Test WalkForwardCV comprehensively
    results = test_walk_forward_cv_comprehensive()
    
    # Test edge cases
    test_edge_cases()
    
    # Test data quality validation
    test_data_quality_validation()
    
    print("\n" + "="*50)
    print("ALL CROSS-VALIDATION TESTS COMPLETED!")
    print("="*50)
    
    # Summary
    print(f"Tested {len(results)} configurations:")
    for i, result in enumerate(results):
        print(f"  Config {i+1}: {result['num_splits']} splits, valid: {result['is_valid']}")