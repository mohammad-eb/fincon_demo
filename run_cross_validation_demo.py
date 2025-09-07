"""
Run cross-validation demonstration for FINCON system.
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

class CrossValidationDemo:
    """
    Demonstrate cross-validation functionality in FINCON.
    """
    
    def __init__(self):
        """Initialize cross-validation demo."""
        pass
        
    def create_sample_data(self, start_date, end_date, symbols=["SAMPLE"]):
        """Create sample financial data for testing."""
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
    
    def run_cross_validation_demo(self):
        """Run cross-validation demonstration."""
        print("="*80)
        print("FINCON CROSS-VALIDATION DEMONSTRATION")
        print("="*80)
        
        # Configuration
        start_date = "2020-01-01"
        end_date = "2022-12-31"
        symbols = ["STOCK_A", "STOCK_B", "STOCK_C"]
        
        print(f"Setting up cross-validation:")
        print(f"  Period: {start_date} to {end_date}")
        print(f"  Symbols: {', '.join(symbols)}")
        print()
        
        # Initialize cross-validation
        print("1. Initializing WalkForwardCV...")
        cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
        
        # Generate splits
        print("2. Generating cross-validation splits...")
        splits = cv.split(start_date, end_date)
        
        print(f"   Generated {len(splits)} splits:")
        for i, split in enumerate(splits):
            train_days = self._count_business_days(split['train_start'], split['train_end'])
            test_days = self._count_business_days(split['test_start'], split['test_end'])
            print(f"     Split {i+1}:")
            print(f"       Train: {split['train_start']} to {split['train_end']} ({train_days} days)")
            print(f"       Test:  {split['test_start']} to {split['test_end']} ({test_days} days)")
        
        # Validate splits
        print("3. Validating splits...")
        is_valid = cv.validate_splits(splits)
        print(f"   Split validation: {'PASSED' if is_valid else 'FAILED'}")
        
        if not is_valid:
            print("ERROR: Cross-validation splits are not valid!")
            return False
        
        # Process each split
        print("4. Processing splits with data quality checks...")
        all_results = []
        
        for i, split in enumerate(splits):
            print(f"\n   Processing Split {i+1}:")
            
            # Create sample data for training period
            print("     Creating sample training data...")
            train_data = self.create_sample_data(split['train_start'], split['train_end'], symbols)
            print(f"     Created data for {len(train_data)} symbols")
            
            # Validate data quality
            print("     Validating data quality...")
            issues = validate_data_quality(train_data)
            total_issues = sum(len(symbol_issues) for symbol_issues in issues.values())
            print(f"     Found {total_issues} data quality issues")
            
            # Handle missing data
            print("     Handling missing data...")
            cleaned_data = {}
            total_missing_before = 0
            total_missing_after = 0
            
            for symbol, df in train_data.items():
                missing_before = df.isnull().sum().sum()
                total_missing_before += missing_before
                cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
                missing_after = cleaned_data[symbol].isnull().sum().sum()
                total_missing_after += missing_after
            
            print(f"     Missing data: {total_missing_before} -> {total_missing_after}")
            
            # Store results
            split_results = {
                "split_number": i+1,
                "train_period": {
                    "start": split['train_start'],
                    "end": split['train_end'],
                    "days": self._count_business_days(split['train_start'], split['train_end'])
                },
                "test_period": {
                    "start": split['test_start'],
                    "end": split['test_end'],
                    "days": self._count_business_days(split['test_start'], split['test_end'])
                },
                "data_quality": {
                    "issues_found": total_issues,
                    "missing_before": total_missing_before,
                    "missing_after": total_missing_after
                }
            }
            
            all_results.append(split_results)
            print(f"   Split {i+1} processing completed")
        
        # Summary
        print(f"\n{'='*80}")
        print("CROSS-VALIDATION DEMONSTRATION SUMMARY")
        print(f"{'='*80}")
        
        total_issues = sum(r['data_quality']['issues_found'] for r in all_results)
        total_missing_fixed = sum(r['data_quality']['missing_before'] - r['data_quality']['missing_after'] for r in all_results)
        
        print(f"Overall Results:")
        print(f"  Splits processed: {len(all_results)}")
        print(f"  Data quality issues detected: {total_issues}")
        print(f"  Missing values fixed: {total_missing_fixed}")
        print(f"  Cross-validation validation: {'PASSED' if is_valid else 'FAILED'}")
        
        # Show timing information
        print(f"\nTiming Analysis:")
        for result in all_results:
            print(f"  Split {result['split_number']}: {result['train_period']['days']} train days, "
                  f"{result['test_period']['days']} test days")
        
        print(f"\n{'='*80}")
        print("CROSS-VALIDATION DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print(f"{'='*80}")
        print("Key Features Demonstrated:")
        print("  - Temporal walk-forward cross-validation")
        print("  - Data quality validation and issue detection")
        print("  - Missing data handling through interpolation")
        print("  - Split integrity validation")
        print("  - Proper chronological ordering (no look-ahead bias)")
        
        return True
    
    def _count_business_days(self, start_date, end_date):
        """Count business days between two dates."""
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        dates = pd.bdate_range(start=start, end=end)
        return len(dates)

def main():
    """Main function to run cross-validation demo."""
    demo = CrossValidationDemo()
    success = demo.run_cross_validation_demo()
    
    if success:
        print("\nThe FINCON cross-validation system is working correctly!")
    else:
        print("\nCross-validation demo encountered issues.")

if __name__ == "__main__":
    main()