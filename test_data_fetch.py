import yfinance as yf
import pandas as pd
from datetime import datetime

# Test if we can fetch data for AAPL
print("Testing stock data fetch for AAPL...")
try:
    # Try a smaller date range
    df = yf.download("AAPL", start="2022-01-01", end="2022-01-10", auto_adjust=True)
    print("Data fetched successfully:")
    print(df.head())
    print(f"Shape: {df.shape}")
except Exception as e:
    print(f"Error fetching data: {e}")
    
    # Try with a different symbol
    print("\nTrying with MSFT...")
    try:
        df = yf.download("MSFT", start="2022-01-01", end="2022-01-10", auto_adjust=True)
        print("MSFT data fetched successfully:")
        print(df.head())
        print(f"Shape: {df.shape}")
    except Exception as e2:
        print(f"Error fetching MSFT data: {e2}")