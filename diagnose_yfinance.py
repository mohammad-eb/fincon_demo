"""
Diagnostic script to identify and fix yfinance issues.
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
logger = logging.getLogger("yfinance_diagnostic")

def test_yfinance_basic():
    """Test basic yfinance functionality."""
    print("="*60)
    print("YFINANCE DIAGNOSTIC TEST")
    print("="*60)
    
    # Test 1: Basic download
    print("Test 1: Basic data download")
    try:
        # Try a simple download with a short period
        data = yf.download("AAPL", period="5d", auto_adjust=True)
        print(f"  SUCCESS: Downloaded {len(data)} rows of data")
        print(f"  Columns: {list(data.columns)}")
        if len(data) > 0:
            print(f"  Sample data:")
            print(data.head(1))
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_yfinance_with_dates():
    """Test yfinance with specific date ranges."""
    print("\nTest 2: Download with specific dates")
    try:
        # Try with recent dates
        start_date = "2023-01-01"
        end_date = "2023-01-10"
        data = yf.download("MSFT", start=start_date, end=end_date, auto_adjust=True)
        print(f"  SUCCESS: Downloaded {len(data)} rows from {start_date} to {end_date}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_yfinance_ticker_object():
    """Test using yfinance Ticker object directly."""
    print("\nTest 3: Using Ticker object")
    try:
        ticker = yf.Ticker("GOOGL")
        info = ticker.info
        print(f"  SUCCESS: Retrieved info for GOOGL")
        print(f"  Company: {info.get('longName', 'N/A')}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def test_yfinance_history():
    """Test using yfinance history method."""
    print("\nTest 4: Using history method")
    try:
        ticker = yf.Ticker("TSLA")
        hist = ticker.history(period="5d")
        print(f"  SUCCESS: Retrieved {len(hist)} days of history for TSLA")
        if len(hist) > 0:
            print(f"  Latest close: {hist['Close'].iloc[-1]:.2f}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def check_network_connectivity():
    """Check basic network connectivity."""
    print("\nTest 5: Network connectivity")
    try:
        import requests
        response = requests.get("https://query1.finance.yahoo.com", timeout=10)
        print(f"  SUCCESS: Connected to Yahoo Finance API (Status: {response.status_code})")
        return True
    except Exception as e:
        print(f"  FAILED: Network issue - {e}")
        return False

def check_ssl_certificate():
    """Check SSL certificate issues."""
    print("\nTest 6: SSL certificate check")
    try:
        import ssl
        import socket
        
        hostname = 'query1.finance.yahoo.com'
        context = ssl.create_default_context()
        
        with socket.create_connection((hostname, 443), timeout=10) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                print(f"  SUCCESS: SSL connection established with {hostname}")
                return True
    except Exception as e:
        print(f"  FAILED: SSL issue - {e}")
        return False

def try_alternative_symbols():
    """Try alternative stock symbols."""
    print("\nTest 7: Alternative symbols")
    symbols = ["SPY", "QQQ", "^GSPC", "^IXIC"]  # ETFs and indices
    
    for symbol in symbols:
        try:
            data = yf.download(symbol, period="5d", auto_adjust=True)
            if len(data) > 0:
                print(f"  SUCCESS: {symbol} - {len(data)} rows")
                return True
        except Exception as e:
            print(f"  FAILED: {symbol} - {e}")
    
    return False

def check_yfinance_version():
    """Check yfinance version and dependencies."""
    print("\nTest 8: Version and dependency check")
    try:
        import importlib.metadata
        version = importlib.metadata.version("yfinance")
        print(f"  yfinance version: {version}")
        
        # Check key dependencies
        deps = ["pandas", "numpy", "requests"]
        for dep in deps:
            version = importlib.metadata.version(dep)
            print(f"  {dep} version: {version}")
        
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def main():
    """Run all diagnostic tests."""
    print("Running yfinance diagnostic tests...")
    
    tests = [
        test_yfinance_basic,
        test_yfinance_with_dates,
        test_yfinance_ticker_object,
        test_yfinance_history,
        check_network_connectivity,
        check_ssl_certificate,
        try_alternative_symbols,
        check_yfinance_version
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
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    passed = sum(results)
    total = len(results)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("[SUCCESS] All tests passed! yfinance is working correctly.")
    elif passed >= total * 0.7:
        print("[WARNING] Most tests passed. yfinance may work with some limitations.")
    else:
        print("[FAILED] Many tests failed. yfinance has significant issues.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nRecommendations:")
        print("1. Try upgrading yfinance: pip install --upgrade yfinance")
        print("2. Check your network connection and firewall settings")
        print("3. Try using a VPN if you're in a restricted region")
        print("4. Consider using alternative data sources")