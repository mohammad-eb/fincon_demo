"""
Test script for cross-validation utilities.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from datetime import datetime, timedelta
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data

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
    data = {
        "AAPL": pd.DataFrame({
            "Open": [100, 101, 102, None, 104, 105, 106, 107, 108, 109] + [110+i for i in range(21)],
            "High": [102, 103, 104, 105, 106, 107, 108, 109, 110, 111] + [112+i for i in range(21)],
            "Low": [98, 99, 100, 101, 102, 103, 104, 105, 106, 107] + [108+i for i in range(21)],
            "Close": [101, 102, 103, 104, 105, 106, 107, 108, 109, 500] + [111+i for i in range(21)],  # Outlier
            "Volume": [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900] + [2000+i*100 for i in range(21)]
        }, index=dates[:31]),
        "GOOGL": pd.DataFrame({
            "Open": [1000, 1010, 1020, 1030, 1040, 1050, 1060, 1070, 1080, 1090] + [1100+i*10 for i in range(21)],
            "High": [1010, 1020, 1030, 1040, 1050, 1060, 1070, 1080, 1090, 1100] + [1110+i*10 for i in range(21)],
            "Low": [990, 1000, 1010, 1020, 1030, 1040, 1050, 1060, 1070, 1080] + [1090+i*10 for i in range(21)],
            "Close": [1005, 1015, 1025, 1035, 1045, 1055, 1065, 1075, 1085, 1095] + [1105+i*10 for i in range(21)],
            "Volume": [10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000] + [20000+i*1000 for i in range(21)]
        }, index=dates[:31])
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
    print("Running cross-validation utilities tests...\n")
    
    # Test WalkForwardCV
    splits, is_valid = test_walk_forward_cv()
    
    # Test data quality validation
    issues = test_data_quality()
    
    print("\nAll tests completed successfully!")