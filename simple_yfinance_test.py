"""
Simple test to verify yfinance is working.
"""

import yfinance as yf
import pandas as pd

print("Testing yfinance functionality...")

# Test basic download
print("1. Testing basic download...")
try:
    data = yf.download("AAPL", period="5d", progress=False)
    print(f"   SUCCESS: Got {len(data)} rows of data")
    print(f"   Columns: {list(data.columns)}")
    if len(data) > 0:
        print(f"   Sample close price: {data['Close'].iloc[-1]}")
except Exception as e:
    print(f"   FAILED: {e}")

# Test with date range
print("2. Testing with date range...")
try:
    data = yf.download("MSFT", start="2023-01-01", end="2023-01-10", progress=False)
    print(f"   SUCCESS: Got {len(data)} rows")
    if len(data) > 0:
        print(f"   Date range: {data.index[0]} to {data.index[-1]}")
except Exception as e:
    print(f"   FAILED: {e}")

# Test ticker object
print("3. Testing ticker object...")
try:
    ticker = yf.Ticker("GOOGL")
    hist = ticker.history(period="5d")
    print(f"   SUCCESS: Got {len(hist)} rows of history")
    if len(hist) > 0:
        print(f"   Latest close: {hist['Close'].iloc[-1]}")
except Exception as e:
    print(f"   FAILED: {e}")

print("\nIf you see data above, yfinance is working correctly!")