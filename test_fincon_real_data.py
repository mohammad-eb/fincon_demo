"""
Test FINCON system with real stock data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime
import json
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fincon_real_data_test.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_real_data_test")

def test_fincon_with_real_data():
    """Test FINCON system with real stock data."""
    print("="*70)
    print("TESTING FINCON SYSTEM WITH REAL STOCK DATA")
    print("="*70)
    
    # Import FINCON components
    try:
        from agents.manager_agent import ManagerAgent
        from agents.analyst_agents.data_analyst import DataAnalyst
        from agents.analyst_agents.news_analyst import NewsAnalyst
        from utils.data_utils import load_stock_data, load_news_data
        print("Successfully imported FINCON components")
    except Exception as e:
        print(f"Failed to import FINCON components: {e}")
        return False
    
    # Configuration
    symbols = ["AAPL", "MSFT"]  # Well-known symbols that should work
    start_date = "2023-01-01"
    end_date = "2023-01-31"  # Short period to minimize issues
    
    print(f"\nConfiguration:")
    print(f"  Symbols: {', '.join(symbols)}")
    print(f"  Period: {start_date} to {end_date}")
    
    # Load real stock data
    print("\n1. Loading real stock data...")
    try:
        stock_data = load_stock_data(symbols, start_date, end_date, use_cache=False)
        print(f"   Successfully loaded data for {len(stock_data)} symbols")
        for symbol, data in stock_data.items():
            print(f"   {symbol}: {len(data)} rows")
            if len(data) > 0:
                print(f"     Close prices range: {data['Close'].min():.2f} - {data['Close'].max():.2f}")
    except Exception as e:
        print(f"   Error loading stock data: {e}")
        stock_data = {}
    
    if not stock_data:
        print("   No stock data loaded. Cannot proceed with real data test.")
        return False
    
    # Load news data (synthetic)
    print("\n2. Loading news data...")
    try:
        news_data = load_news_data(symbols, start_date, end_date, use_cache=False)
        print(f"   Successfully loaded {len(news_data)} news articles")
        if news_data:
            print(f"   Sample article: {news_data[0]['title']}")
    except Exception as e:
        print(f"   Error loading news data: {e}")
        news_data = []
    
    # Initialize agents
    print("\n3. Initializing agents...")
    try:
        data_analyst = DataAnalyst("test_data_analyst", symbols)
        news_analyst = NewsAnalyst("test_news_analyst", symbols)
        manager_agent = ManagerAgent("test_manager", symbols)
        print("   Successfully initialized all agents")
    except Exception as e:
        print(f"   Error initializing agents: {e}")
        return False
    
    # Process data with analysts
    print("\n4. Processing data with analysts...")
    try:
        # Process market data
        print("   Processing market data...")
        market_analysis = data_analyst.process(stock_data)
        print("   Market data analysis completed")
        
        # Process news data
        print("   Processing news data...")
        if news_data:
            news_analysis = news_analyst.process(news_data)
            print("   News analysis completed")
        else:
            news_analysis = {}
            print("   No news data to process")
        
        print("   Data processing completed successfully")
    except Exception as e:
        print(f"   Error processing data: {e}")
        return False
    
    # Make trading decisions
    print("\n5. Making trading decisions...")
    try:
        observations = {
            "data_analyst": market_analysis,
            "news_analyst": news_analysis
        }
        decision = manager_agent.process(observations)
        print("   Trading decision completed")
        
        # Display results
        print(f"\n   Decision: {decision.get('decision', 'N/A')}")
        print(f"   Position Size: {decision.get('position_size', 'N/A')}")
        reasoning = decision.get('reasoning', 'N/A')
        print(f"   Reasoning: {reasoning[:200]}{'...' if len(reasoning) > 200 else ''}")
        
    except Exception as e:
        print(f"   Error making trading decisions: {e}")
        return False
    
    # Summary
    print("\n" + "="*70)
    print("REAL DATA TEST SUMMARY")
    print("="*70)
    print(f"Stock data symbols: {len(stock_data)}")
    print(f"News articles: {len(news_data)}")
    print(f"Agents initialized: 3")
    print(f"Data processed: SUCCESS")
    print(f"Trading decision: SUCCESS")
    
    print("\n[SUCCESS] FINCON system is working with real stock data!")
    return True

def main():
    """Main function."""
    print("Starting FINCON system test with real stock data...")
    success = test_fincon_with_real_data()
    
    if success:
        print("\nThe FINCON system is now fully functional with real stock data!")
        print("You can run the complete system with the main.py script.")
    else:
        print("\nThere were issues with the real data test.")
        print("Check the logs for more details.")

if __name__ == "__main__":
    main()