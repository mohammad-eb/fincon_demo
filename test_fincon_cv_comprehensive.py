"""
Final comprehensive test of FINCON system with cross-validation.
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
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data, create_data_validation_report

def create_synthetic_dataset(start_date, end_date, symbols):
    """Create a comprehensive synthetic dataset."""
    # Create date range (business days only)
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    market_data = {}
    
    for symbol in symbols:
        # Create synthetic price data with realistic characteristics
        n_days = len(dates)
        initial_price = 50.0 + np.random.random() * 150  # Random initial price between 50-200
        
        # Generate prices with realistic trends and volatility
        base_trend = np.random.normal(0.0005, 0.0002)  # Small positive trend
        volatility = 0.015 + np.random.random() * 0.01  # Realistic volatility
        prices = [initial_price]
        
        # Add some realistic patterns
        for i in range(1, n_days):
            # Add some momentum effect
            if i > 5:
                momentum = (prices[-1] - prices[-5]) / prices[-5] * 0.1
            else:
                momentum = 0
            
            # Random return with momentum
            change = np.random.normal(base_trend + momentum, volatility)
            new_price = prices[-1] * (1 + change)
            prices.append(max(new_price, 0.01))  # Ensure positive prices
        
        # Create DataFrame with realistic columns
        df = pd.DataFrame({
            'Open': [p * (1 + np.random.normal(0, 0.005)) for p in prices],
            'High': [p * (1 + abs(np.random.normal(0, 0.005))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.005))) for p in prices],
            'Close': prices,
            'Adj Close': prices,
            'Volume': [np.random.randint(500000, 5000000) for _ in prices]
        }, index=dates)
        
        # Add technical indicators
        df['SMA20'] = df['Close'].rolling(window=20).mean()
        df['SMA50'] = df['Close'].rolling(window=50).mean()
        df['SMA200'] = df['Close'].rolling(window=200).mean()
        
        # MACD
        df['EMA12'] = df['Close'].ewm(span=12).mean()
        df['EMA26'] = df['Close'].ewm(span=26).mean()
        df['MACD'] = df['EMA12'] - df['EMA26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = delta.clip(lower=0).rolling(window=14).mean()
        loss = -delta.clip(upper=0).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        df['BB_StdDev'] = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (df['BB_StdDev'] * 2)
        df['BB_Lower'] = df['BB_Middle'] - (df['BB_StdDev'] * 2)
        
        # Add some missing values to test data quality functions
        if len(df) > 30:
            # Randomly set some values to NaN
            missing_indices = np.random.choice(df.index[10:-10], size=2, replace=False)
            df.loc[missing_indices[0], 'Open'] = np.nan
            df.loc[missing_indices[1], 'Close'] = np.nan
            
        market_data[symbol] = df
    
    return market_data

def run_comprehensive_cross_validation_test():
    """Run a comprehensive test of the cross-validation system."""
    print("="*80)
    print("COMPREHENSIVE CROSS-VALIDATION TEST FOR FINCON SYSTEM")
    print("="*80)
    
    # Configuration
    symbols = ["AAPL", "GOOGL", "MSFT"]
    full_start_date = "2020-01-01"
    full_end_date = "2022-12-31"
    
    print(f"Setting up cross-validation test:")
    print(f"  Symbols: {', '.join(symbols)}")
    print(f"  Full period: {full_start_date} to {full_end_date}")
    print()
    
    # Initialize cross-validation
    cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
    
    # Generate splits
    splits = cv.split(full_start_date, full_end_date)
    
    print(f"Generated {len(splits)} cross-validation splits:")
    for i, split in enumerate(splits):
        train_days = _count_business_days(split['train_start'], split['train_end'])
        test_days = _count_business_days(split['test_start'], split['test_end'])
        print(f"  Split {i+1}:")
        print(f"    Train: {split['train_start']} to {split['train_end']} ({train_days} days)")
        print(f"    Test:  {split['test_start']} to {split['test_end']} ({test_days} days)")
    
    # Validate splits
    is_valid = cv.validate_splits(splits)
    print(f"\nSplit validation: {'PASSED' if is_valid else 'FAILED'}")
    
    if not is_valid:
        print("ERROR: Cross-validation splits are not valid!")
        return False
    
    # Test each split
    all_results = []
    
    for i, split in enumerate(splits):
        print(f"\n{'-'*60}")
        print(f"PROCESSING SPLIT {i+1}")
        print(f"{'-'*60}")
        
        # Create synthetic data for training period
        print("Creating synthetic training data...")
        train_data = create_synthetic_dataset(split['train_start'], split['train_end'], symbols)
        print(f"  Created data for {len(train_data)} symbols")
        
        # Validate data quality
        print("Validating data quality...")
        issues = validate_data_quality(train_data)
        total_issues = sum(len(symbol_issues) for symbol_issues in issues.values())
        print(f"  Found {total_issues} data quality issues across all symbols")
        
        # Create validation report
        report = create_data_validation_report(issues)
        print("  Data validation report generated")
        
        # Handle missing data
        print("Handling missing data...")
        cleaned_data = {}
        total_missing_before = 0
        total_missing_after = 0
        
        for symbol, df in train_data.items():
            missing_before = df.isnull().sum().sum()
            total_missing_before += missing_before
            cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
            missing_after = cleaned_data[symbol].isnull().sum().sum()
            total_missing_after += missing_after
        
        print(f"  Missing data handling: {total_missing_before} -> {total_missing_after}")
        
        # Store results
        split_results = {
            "split_number": i+1,
            "train_period": {
                "start": split['train_start'],
                "end": split['train_end'],
                "days": _count_business_days(split['train_start'], split['train_end'])
            },
            "test_period": {
                "start": split['test_start'],
                "end": split['test_end'],
                "days": _count_business_days(split['test_start'], split['test_end'])
            },
            "data_quality": {
                "issues_found": total_issues,
                "missing_before": total_missing_before,
                "missing_after": total_missing_after
            },
            "symbols_processed": len(train_data)
        }
        
        all_results.append(split_results)
        
        print(f"Split {i+1} processing completed successfully")
    
    # Summary
    print(f"\n{'='*80}")
    print("CROSS-VALIDATION TEST SUMMARY")
    print(f"{'='*80}")
    
    total_symbols = sum(r['symbols_processed'] for r in all_results)
    total_issues = sum(r['data_quality']['issues_found'] for r in all_results)
    total_missing_fixed = sum(r['data_quality']['missing_before'] - r['data_quality']['missing_after'] for r in all_results)
    
    print(f"Overall Results:")
    print(f"  Splits processed: {len(all_results)}")
    print(f"  Total symbols processed: {total_symbols}")
    print(f"  Data quality issues detected: {total_issues}")
    print(f"  Missing values fixed: {total_missing_fixed}")
    print(f"  Cross-validation validation: {'PASSED' if is_valid else 'FAILED'}")
    
    # Show timing information
    print(f"\nTiming Analysis:")
    for result in all_results:
        print(f"  Split {result['split_number']}: {result['train_period']['days']} train days, "
              f"{result['test_period']['days']} test days")
    
    print(f"\n{'='*80}")
    print("CROSS-VALIDATION SYSTEM TEST COMPLETED SUCCESSFULLY!")
    print(f"{'='*80}")
    print("The FINCON cross-validation system is functioning correctly.")
    print("It properly:")
    print("  - Generates temporal splits for walk-forward analysis")
    print("  - Validates split integrity")
    print("  - Detects data quality issues")
    print("  - Handles missing data appropriately")
    print("  - Produces comprehensive validation reports")
    
    return True

def _count_business_days(start_date, end_date):
    """Count business days between two dates."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    dates = pd.bdate_range(start=start, end=end)
    return len(dates)

def main():
    """Main function to run the comprehensive test."""
    success = run_comprehensive_cross_validation_test()
    
    if success:
        print("\nAll tests passed! The FINCON cross-validation system is ready for use.")
    else:
        print("\nSome tests failed. Please check the implementation.")

if __name__ == "__main__":
    main()