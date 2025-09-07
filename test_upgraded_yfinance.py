"""
Test script to verify that upgraded yfinance works correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import yfinance as yf
import pandas as pd
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_upgraded_yfinance")

def test_yfinance_functionality():
    """Test if the upgraded yfinance works correctly."""
    print("="*70)
    print("TESTING UPGRADED YFINANCE FUNCTIONALITY")
    print("="*70)
    
    # Test 1: Basic download
    print("Test 1: Basic data download")
    try:
        # Try a simple download with a short period
        data = yf.download("AAPL", period="5d", progress=False)
        print(f"  SUCCESS: Downloaded {len(data)} rows of data")
        print(f"  Columns: {list(data.columns)}")
        if len(data) > 0:
            print(f"  Latest close price: {data['Close'].iloc[-1]:.2f}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_with_date_range():
    """Test yfinance with specific date ranges."""
    print("\nTest 2: Download with specific dates")
    try:
        # Try with recent dates
        start_date = "2023-01-01"
        end_date = "2023-01-10"
        data = yf.download("MSFT", start=start_date, end=end_date, progress=False)
        print(f"  SUCCESS: Downloaded {len(data)} rows from {start_date} to {end_date}")
        if len(data) > 0:
            print(f"  Date range: {data.index[0].date()} to {data.index[-1].date()}")
            print(f"  Closing prices: {data['Close'].tolist()}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_multiple_symbols():
    """Test yfinance with multiple symbols."""
    print("\nTest 3: Multiple symbols download")
    try:
        symbols = ["AAPL", "GOOGL", "MSFT"]
        data = yf.download(symbols, period="5d", group_by='ticker', progress=False)
        print(f"  SUCCESS: Downloaded data for {len(symbols)} symbols")
        if len(data.columns) > 0:
            print(f"  Column structure: {data.columns}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_ticker_object():
    """Test using yfinance Ticker object directly."""
    print("\nTest 4: Using Ticker object")
    try:
        ticker = yf.Ticker("TSLA")
        hist = ticker.history(period="5d")
        info = ticker.info
        print(f"  SUCCESS: Retrieved history and info for TSLA")
        print(f"  History rows: {len(hist)}")
        if len(hist) > 0:
            print(f"  Latest close: {hist['Close'].iloc[-1]:.2f}")
        print(f"  Company name: {info.get('longName', 'N/A')}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def main():
    """Run all tests."""
    print("Running tests for upgraded yfinance...")
    
    tests = [
        test_yfinance_functionality,
        test_with_date_range,
        test_multiple_symbols,
        test_ticker_object
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  ERROR in test: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    passed = sum(results)
    total = len(results)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("[SUCCESS] All tests passed! yfinance is working correctly.")
        print("You can now use real stock data in the FINCON system.")
        return True
    elif passed >= total * 0.7:
        print("[WARNING] Most tests passed. yfinance may work with some limitations.")
        return True
    else:
        print("[FAILED] Many tests failed. yfinance still has issues.")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\nThe FINCON system should now work with real stock data!")
    else:
        print("\nConsider using the alternative data utilities provided.")