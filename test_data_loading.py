"""
Test script to run FINCON system with minimal real data fetching.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging

# Import FINCON components
from utils.data_utils import load_stock_data, load_news_data, load_filings_data, load_ecc_data
from utils.cross_validation import WalkForwardCV

def test_data_loading():
    """Test data loading functionality."""
    print("="*60)
    print("TESTING DATA LOADING FUNCTIONALITY")
    print("="*60)
    
    # Test with a very short date range to minimize yfinance issues
    symbols = ["MSFT"]  # Try a different symbol
    start_date = "2022-01-01"
    end_date = "2022-01-10"
    
    print(f"Attempting to load data for {symbols} from {start_date} to {end_date}...")
    
    # Test stock data loading
    try:
        stock_data = load_stock_data(symbols, start_date, end_date, use_cache=False)
        print(f"Stock data loaded: {len(stock_data)} symbols")
        for symbol, data in stock_data.items():
            print(f"  {symbol}: {data.shape}")
    except Exception as e:
        print(f"Error loading stock data: {e}")
        stock_data = {}
    
    # Test news data loading (this should work as it generates synthetic data)
    try:
        news_data = load_news_data(symbols, start_date, end_date, use_cache=False)
        print(f"News data loaded: {len(news_data)} articles")
    except Exception as e:
        print(f"Error loading news data: {e}")
        news_data = []
    
    # Test filings data loading (this should work as it generates synthetic data)
    try:
        filings_data = load_filings_data(symbols, start_date, end_date, use_cache=False)
        print(f"Filings data loaded: {len(filings_data)} filings")
    except Exception as e:
        print(f"Error loading filings data: {e}")
        filings_data = []
    
    # Test ECC data loading (this should work as it generates synthetic data)
    try:
        ecc_data = load_ecc_data(symbols, start_date, end_date, use_cache=False)
        print(f"ECC data loaded: {len(ecc_data)} calls")
    except Exception as e:
        print(f"Error loading ECC data: {e}")
        ecc_data = []
    
    return {
        "stock_data": stock_data,
        "news_data": news_data,
        "filings_data": filings_data,
        "ecc_data": ecc_data
    }

def test_cross_validation():
    """Test cross-validation functionality."""
    print("\n" + "="*60)
    print("TESTING CROSS-VALIDATION FUNCTIONALITY")
    print("="*60)
    
    # Test with different configurations
    test_configs = [
        {"n_splits": 2, "train_size": 0.6, "test_size": 0.3},
        {"n_splits": 3, "train_size": 0.5, "test_size": 0.3}
    ]
    
    start_date = "2020-01-01"
    end_date = "2022-12-31"
    
    for i, config in enumerate(test_configs):
        print(f"\nTest configuration {i+1}: {config}")
        
        cv = WalkForwardCV(**config)
        splits = cv.split(start_date, end_date)
        
        print(f"  Generated {len(splits)} splits")
        if splits:
            for j, split in enumerate(splits):
                print(f"    Split {j+1}:")
                print(f"      Train: {split['train_start']} to {split['train_end']}")
                print(f"      Test:  {split['test_start']} to {split['test_end']}")
            
            is_valid = cv.validate_splits(splits)
            print(f"  Splits are valid: {is_valid}")

def main():
    """Main function to run all tests."""
    print("Running FINCON system tests...")
    
    # Test data loading
    data = test_data_loading()
    
    # Test cross-validation
    test_cross_validation()
    
    print("\n" + "="*60)
    print("ALL TESTS COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main()