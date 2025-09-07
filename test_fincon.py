"""
Simple test script for FINCON system.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.data_analyst import DataAnalyst

def create_synthetic_data():
    """Create synthetic stock data for testing."""
    # Create date range
    dates = pd.date_range(start='2023-01-01', end='2023-01-31', freq='D')
    dates = dates[dates.weekday < 5]  # Remove weekends
    
    # Create synthetic price data
    initial_price = 150.0
    prices = [initial_price]
    
    for i in range(1, len(dates)):
        # Random walk with slight upward trend
        change = np.random.normal(0.001, 0.02)  # Mean 0.1% daily return, 2% volatility
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Open': prices,
        'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
        'Close': prices,
        'Adj Close': prices,
        'Volume': [np.random.randint(1000000, 5000000) for _ in prices]
    }, index=dates)
    
    # Add technical indicators
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    df['SMA200'] = df['Close'].rolling(window=200).mean()
    
    # MACD
    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = -delta.clip(upper=0).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Momentum
    df['Momentum'] = df['Close'] / df['Close'].shift(10) - 1
    
    return df

def test_fincon():
    """Test FINCON with synthetic data."""
    print("Testing FINCON system with synthetic data...")
    
    # Create synthetic data
    print("Creating synthetic stock data...")
    synthetic_data = create_synthetic_data()
    print(f"Created data for {len(synthetic_data)} trading days")
    
    # Initialize agents
    print("Initializing agents...")
    manager_agent = ManagerAgent(agent_id="test_manager", target_symbols=["SYNTH"])
    data_analyst = DataAnalyst(agent_id="test_data_analyst", target_symbols=["SYNTH"])
    
    # Process data with data analyst
    print("Processing data with Data Analyst...")
    market_data = {"SYNTH": synthetic_data}
    analysis = data_analyst.process(market_data)
    print("Data analysis completed")
    
    # Process with manager agent
    print("Processing with Manager Agent...")
    observations = {"data_analyst": analysis}
    decision = manager_agent.process(observations)
    print("Trading decision completed")
    
    # Print results
    print("\n=== ANALYSIS RESULTS ===")
    print(f"Technical indicators for SYNTH:")
    if "SYNTH" in analysis["technical_indicators"]:
        for indicator, value in analysis["technical_indicators"]["SYNTH"].items():
            print(f"  {indicator}: {value}")
    
    print(f"\n=== TRADING DECISION ===")
    print(f"Decision: {decision.get('decision', 'N/A')}")
    print(f"Position Size: {decision.get('position_size', 'N/A')}")
    print(f"Reasoning: {decision.get('reasoning', 'N/A')[:200]}...")
    
    print("\nTest completed successfully!")

if __name__ == "__main__":
    test_fincon()