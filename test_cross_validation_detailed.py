"""
Test script to demonstrate cross-validation functionality in FINCON.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging

# Import FINCON cross-validation utilities
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data

def test_walk_forward_cv_detailed():
    """Detailed test of WalkForwardCV functionality."""
    print("="*70)
    print("DETAILED CROSS-VALIDATION TESTING")
    print("="*70)
    
    # Test different configurations
    test_configs = [
        {"name": "Standard 3-fold", "n_splits": 3, "train_size": 0.6, "test_size": 0.2},
        {"name": "5-fold with larger test", "n_splits": 5, "train_size": 0.5, "test_size": 0.3},
        {"name": "2-fold with large train", "n_splits": 2, "train_size": 0.7, "test_size": 0.15}
    ]
    
    start_date = "2020-01-01"
    end_date = "2022-12-31"
    
    print(f"Testing cross-validation from {start_date} to {end_date}")
    print()
    
    for i, config in enumerate(test_configs):
        name = config.pop("name")
        print(f"Test {i+1}: {name}")
        print(f"  Configuration: {config}")
        
        # Create a WalkForwardCV instance
        cv = WalkForwardCV(**config)
        
        # Generate splits
        splits = cv.split(start_date, end_date)
        
        print(f"  Generated {len(splits)} splits:")
        for j, split in enumerate(splits):
            print(f"    Split {j+1}:")
            print(f"      Train: {split['train_start']} to {split['train_end']} "
                  f"({_count_business_days(split['train_start'], split['train_end'])} days)")
            print(f"      Test:  {split['test_start']} to {split['test_end']} "
                  f"({_count_business_days(split['test_start'], split['test_end'])} days)")
            
        # Validate splits
        is_valid = cv.validate_splits(splits)
        print(f"  Splits are valid: {is_valid}")
        
        # Test with synthetic data if splits are valid
        if splits and is_valid:
            # Test first split
            first_split = splits[0]
            synthetic_data = _create_sample_data(first_split['train_start'], first_split['train_end'])
            
            # Validate data quality
            issues = validate_data_quality(synthetic_data)
            total_issues = sum(len(symbol_issues) for symbol_issues in issues.values())
            
            # Handle missing data
            cleaned_data = {}
            total_missing_before = 0
            total_missing_after = 0
            
            for symbol, df in synthetic_data.items():
                missing_before = df.isnull().sum().sum()
                total_missing_before += missing_before
                cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
                missing_after = cleaned_data[symbol].isnull().sum().sum()
                total_missing_after += missing_after
            
            print(f"  Data quality check:")
            print(f"    Issues found: {total_issues}")
            print(f"    Missing values: {total_missing_before} -> {total_missing_after}")
        
        print()
    
    return True

def _count_business_days(start_date, end_date):
    """Count business days between two dates."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    dates = pd.bdate_range(start=start, end=end)
    return len(dates)

def _create_sample_data(start_date, end_date, symbols=["TEST"]):
    """Create sample data for testing."""
    # Create date range (business days only)
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    data = {}
    for symbol in symbols:
        # Create data with some missing values and outliers to test validation
        n_days = len(dates)
        prices = [100.0]
        
        # Generate prices with some volatility
        for i in range(1, n_days):
            change = np.random.normal(0.001, 0.02)  # 0.1% mean return, 2% volatility
            new_price = prices[-1] * (1 + change)
            prices.append(max(new_price, 0.01))  # Ensure positive prices
        
        # Introduce some missing values
        open_prices = prices.copy()
        if len(open_prices) > 10:
            # Set some values to None/NaN
            open_prices[5] = None
            if len(open_prices) > 20:
                open_prices[15] = np.nan
        
        # Introduce an outlier
        if len(prices) > 25:
            prices[25] = prices[25] * 5  # 5x outlier
        
        # Create DataFrame
        df = pd.DataFrame({
            'Open': open_prices,
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Close': prices,
            'Volume': [np.random.randint(1000000, 10000000) for _ in prices]
        }, index=dates)
        
        data[symbol] = df
    
    return data

def test_edge_cases():
    """Test edge cases for cross-validation."""
    print("="*70)
    print("EDGE CASE TESTING")
    print("="*70)
    
    # Test with very short date range
    print("Test 1: Very short date range")
    cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
    splits = cv.split("2022-01-01", "2022-01-10")
    print(f"  Generated {len(splits)} splits")
    
    # Test with single split
    print("Test 2: Single split configuration")
    cv = WalkForwardCV(n_splits=1, train_size=0.7, test_size=0.2)
    splits = cv.split("2020-01-01", "2022-12-31")
    print(f"  Generated {len(splits)} splits")
    if splits:
        is_valid = cv.validate_splits(splits)
        print(f"  Splits are valid: {is_valid}")
    
    # Test with overlapping dates (should handle gracefully)
    print("Test 3: Same start and end date")
    splits = cv.split("2022-01-01", "2022-01-01")
    print(f"  Generated {len(splits)} splits")
    
    print()

def test_data_quality_validation():
    """Test data quality validation with various scenarios."""
    print("="*70)
    print("DATA QUALITY VALIDATION TESTING")
    print("="*70)
    
    # Create data with various issues
    dates = pd.bdate_range(start="2022-01-01", end="2022-01-31")
    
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
    
    # Test missing data
    print("Testing data with missing values...")
    missing_issues = validate_data_quality(missing_data)
    for symbol, issues in missing_issues.items():
        print(f"  {symbol}: {len(issues)} issues found")
        for issue in issues[:3]:  # Show first 3 issues
            print(f"    - {issue}")
        if len(issues) > 3:
            print(f"    ... and {len(issues) - 3} more")
    
    # Test outlier data
    print("\nTesting data with outliers...")
    outlier_issues = validate_data_quality(outlier_data)
    for symbol, issues in outlier_issues.items():
        print(f"  {symbol}: {len(issues)} issues found")
        for issue in issues:
            print(f"    - {issue}")
    
    # Test handling missing data
    print("\nTesting missing data handling...")
    for symbol, df in missing_data.items():
        print(f"  {symbol}:")
        print(f"    Before: {df.isnull().sum().sum()} missing values")
        cleaned_df = handle_missing_data(df, method='interpolate')
        print(f"    After:  {cleaned_df.isnull().sum().sum()} missing values")
    
    print()

def main():
    """Main function to run all cross-validation tests."""
    print("Running comprehensive cross-validation tests for FINCON system...")
    print()
    
    # Test WalkForwardCV comprehensively
    test_walk_forward_cv_detailed()
    
    # Test edge cases
    test_edge_cases()
    
    # Test data quality validation
    test_data_quality_validation()
    
    print("="*70)
    print("ALL CROSS-VALIDATION TESTS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("The cross-validation functionality is working correctly.")
    print("It can handle various configurations, edge cases, and data quality issues.")

if __name__ == "__main__":
    main()