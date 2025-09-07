"""
Test script for FINCON system with synthetic data.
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
logger = logging.getLogger("fincon_test")

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.data_analyst import DataAnalyst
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

def test_fincon_with_synthetic_data():
    """Test FINCON with synthetic data."""
    print("Testing FINCON system with synthetic data...")
    
    # Create synthetic data
    print("Creating synthetic stock data...")
    start_date = "2022-01-01"
    end_date = "2022-12-31"
    symbols = ["SYNTH1", "SYNTH2"]
    synthetic_data = create_synthetic_stock_data(start_date, end_date, symbols)
    print(f"Created data for {len(synthetic_data)} symbols")
    
    # Validate data quality
    print("Validating data quality...")
    issues = validate_data_quality(synthetic_data)
    for symbol, symbol_issues in issues.items():
        if symbol_issues:
            print(f"  {symbol}: {len(symbol_issues)} issues found")
        else:
            print(f"  {symbol}: No issues found")
    
    # Handle missing data
    print("Handling missing data...")
    cleaned_data = {}
    for symbol, df in synthetic_data.items():
        cleaned_data[symbol] = handle_missing_data(df, method='interpolate')
    synthetic_data = cleaned_data
    
    # Initialize agents
    print("Initializing agents...")
    manager_agent = ManagerAgent(agent_id="test_manager", target_symbols=symbols)
    data_analyst = DataAnalyst(agent_id="test_data_analyst", target_symbols=symbols)
    
    # Process data with data analyst
    print("Processing data with Data Analyst...")
    analysis = data_analyst.process(synthetic_data)
    print("Data analysis completed")
    
    # Process with manager agent
    print("Processing with Manager Agent...")
    observations = {"data_analyst": analysis}
    decision = manager_agent.process(observations)
    print("Trading decision completed")
    
    # Print results
    print("\n=== ANALYSIS RESULTS ===")
    for symbol in symbols:
        if "technical_indicators" in analysis and symbol in analysis["technical_indicators"]:
            print(f"Technical indicators for {symbol}:")
            indicators = analysis["technical_indicators"][symbol]
            # Print first 5 indicators
            for i, (indicator, value) in enumerate(indicators.items()):
                if i >= 5:
                    break
                print(f"  {indicator}: {value}")
            if len(indicators) > 5:
                print(f"  ... and {len(indicators) - 5} more indicators")
    
    print(f"\n=== TRADING DECISION ===")
    print(f"Decision: {decision.get('decision', 'N/A')}")
    print(f"Position Size: {decision.get('position_size', 'N/A')}")
    print(f"Reasoning: {decision.get('reasoning', 'N/A')[:200]}...")
    
    print("\nTest completed successfully!")
    
    return {
        "synthetic_data": synthetic_data,
        "analysis": analysis,
        "decision": decision
    }

def test_cross_validation_with_synthetic_data():
    """Test cross-validation with synthetic data."""
    print("\n" + "="*50)
    print("Testing cross-validation with synthetic data...")
    print("="*50)
    
    # Initialize cross-validation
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
    
    # Test each split with synthetic data
    results = []
    for i, split in enumerate(splits):
        print(f"\nTesting split {i+1}...")
        
        # Create synthetic data for this split
        train_data = create_synthetic_stock_data(
            split['train_start'], 
            split['train_end'], 
            ["SYNTH_TRAIN"]
        )
        
        test_data = create_synthetic_stock_data(
            split['test_start'], 
            split['test_end'], 
            ["SYNTH_TRAIN"]
        )
        
        print(f"  Train data shape: {list(train_data.values())[0].shape}")
        print(f"  Test data shape: {list(test_data.values())[0].shape}")
        
        results.append({
            "split": i+1,
            "train_period": {
                "start": split['train_start'],
                "end": split['train_end']
            },
            "test_period": {
                "start": split['test_start'],
                "end": split['test_end']
            },
            "train_data_shape": list(train_data.values())[0].shape,
            "test_data_shape": list(test_data.values())[0].shape
        })
    
    print(f"\nCross-validation test completed with {len(results)} splits")
    return results

if __name__ == "__main__":
    print("Running comprehensive FINCON tests with synthetic data...")
    
    # Test basic FINCON functionality
    fincon_results = test_fincon_with_synthetic_data()
    
    # Test cross-validation
    cv_results = test_cross_validation_with_synthetic_data()
    
    print("\n" + "="*50)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"FINCON test completed with {len(fincon_results['synthetic_data'])} symbols")
    print(f"Cross-validation test completed with {len(cv_results)} splits")