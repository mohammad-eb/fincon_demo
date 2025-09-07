"""
Simple test script to run FINCON system with synthetic data.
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
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fincon_test.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_test")

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.data_analyst import DataAnalyst
from agents.analyst_agents.news_analyst import NewsAnalyst
from utils.cross_validation import WalkForwardCV

def create_synthetic_data(symbols, start_date, end_date):
    """Create synthetic financial data for testing."""
    # Create date range (business days only)
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    market_data = {}
    news_data = []
    filings_data = []
    ecc_data = []
    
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
        df['MACD'] = df['Close'].ewm(span=12).mean() - df['Close'].ewm(span=26).mean()
        
        market_data[symbol] = df
        
        # Create synthetic news data
        for i in range(0, len(dates), 5):  # Create news every 5 days
            if np.random.random() > 0.7:  # 30% chance of news
                sentiment = np.random.choice(['positive', 'negative', 'neutral'])
                news_item = {
                    'id': f"{symbol}_news_{i}",
                    'date': dates[i].strftime('%Y-%m-%d'),
                    'title': f"{symbol} reports {'strong' if sentiment == 'positive' else 'weak' if sentiment == 'negative' else 'mixed'} earnings",
                    'source': 'Synthetic News Service',
                    'symbols': [symbol],
                    'content': f"Synthetic news article about {symbol} with {sentiment} sentiment."
                }
                news_data.append(news_item)
        
        # Create synthetic filings data
        for i in range(0, len(dates), 90):  # Create filings every 90 days
            if i < len(dates):
                filing = {
                    'type': '10-Q',
                    'company': f"{symbol} Inc.",
                    'symbol': symbol,
                    'date_filed': dates[i].strftime('%Y-%m-%d'),
                    'period_ending': dates[i].strftime('%Y-%m-%d'),
                    'mda': f"Management discussion for {symbol} reporting period."
                }
                filings_data.append(filing)
        
        # Create synthetic earnings call data
        for i in range(0, len(dates), 90):  # Create earnings calls every 90 days
            if i < len(dates):
                call = {
                    'company': f"{symbol} Inc.",
                    'symbol': symbol,
                    'date': dates[i].strftime('%Y-%m-%d'),
                    'quarter': f"Q{i//90 + 1}",
                    'transcript': f"Synthetic earnings call transcript for {symbol}.",
                    'audio_analysis': {
                        'tone': np.random.choice(['POSITIVE', 'NEGATIVE', 'NEUTRAL']),
                        'confidence': np.random.choice(['HIGH', 'MEDIUM', 'LOW']),
                        'pace': 'NORMAL'
                    }
                }
                ecc_data.append(call)
    
    return {
        'market_data': market_data,
        'news_data': news_data,
        'filings_data': filings_data,
        'ecc_data': ecc_data
    }

def run_fincon_system():
    """Run the FINCON system with synthetic data."""
    print("="*60)
    print("RUNNING FINCON SYSTEM WITH SYNTHETIC DATA")
    print("="*60)
    
    # Configuration
    symbols = ["SYNTH"]
    start_date = "2022-01-01"
    end_date = "2022-12-31"
    
    # Create synthetic data
    print(f"Creating synthetic data for {symbols} from {start_date} to {end_date}...")
    synthetic_data = create_synthetic_data(symbols, start_date, end_date)
    print(f"Created data for {len(synthetic_data['market_data'])} symbols")
    print(f"  Market data: {len(synthetic_data['market_data'])} symbols")
    print(f"  News data: {len(synthetic_data['news_data'])} articles")
    print(f"  Filings data: {len(synthetic_data['filings_data'])} filings")
    print(f"  ECC data: {len(synthetic_data['ecc_data'])} calls")
    
    # Initialize agents
    print("\nInitializing agents...")
    manager_agent = ManagerAgent(agent_id="test_manager", target_symbols=symbols)
    data_analyst = DataAnalyst(agent_id="test_data_analyst", target_symbols=symbols)
    news_analyst = NewsAnalyst(agent_id="test_news_analyst", target_symbols=symbols)
    
    # Process market data with data analyst
    print("\nProcessing market data with Data Analyst...")
    market_analysis = data_analyst.process(synthetic_data['market_data'])
    print("Market data analysis completed")
    
    # Process news data with news analyst
    print("\nProcessing news data with News Analyst...")
    if synthetic_data['news_data']:
        news_analysis = news_analyst.process(synthetic_data['news_data'])
        print("News analysis completed")
    else:
        news_analysis = {}
        print("No news data to process")
    
    # Process with manager agent
    print("\nProcessing with Manager Agent...")
    observations = {
        "data_analyst": market_analysis,
        "news_analyst": news_analysis
    }
    decision = manager_agent.process(observations)
    print("Trading decision completed")
    
    # Print results
    print("\n" + "="*50)
    print("RESULTS")
    print("="*50)
    
    print("\n=== MARKET ANALYSIS ===")
    for symbol in symbols:
        if "technical_indicators" in market_analysis and symbol in market_analysis["technical_indicators"]:
            print(f"Technical indicators for {symbol}:")
            indicators = market_analysis["technical_indicators"][symbol]
            # Print first 3 indicators
            for i, (indicator, value) in enumerate(indicators.items()):
                if i >= 3:
                    break
                print(f"  {indicator}: {value}")
    
    print(f"\n=== TRADING DECISION ===")
    print(f"Decision: {decision.get('decision', 'N/A')}")
    print(f"Position Size: {decision.get('position_size', 'N/A')}")
    reasoning = decision.get('reasoning', 'N/A')
    print(f"Reasoning: {reasoning[:300]}{'...' if len(reasoning) > 300 else ''}")
    
    # Test cross-validation
    print("\n" + "="*50)
    print("CROSS-VALIDATION TEST")
    print("="*50)
    
    cv = WalkForwardCV(n_splits=3, train_size=0.6, test_size=0.2)
    splits = cv.split(start_date, end_date)
    
    print(f"Generated {len(splits)} cross-validation splits:")
    for i, split in enumerate(splits):
        print(f"  Split {i+1}:")
        print(f"    Train: {split['train_start']} to {split['train_end']}")
        print(f"    Test:  {split['test_start']} to {split['test_end']}")
    
    is_valid = cv.validate_splits(splits)
    print(f"Splits are valid: {is_valid}")
    
    print("\n" + "="*60)
    print("FINCON SYSTEM TEST COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return {
        "market_data": synthetic_data['market_data'],
        "market_analysis": market_analysis,
        "news_analysis": news_analysis,
        "decision": decision,
        "cv_splits": splits,
        "cv_valid": is_valid
    }

if __name__ == "__main__":
    results = run_fincon_system()