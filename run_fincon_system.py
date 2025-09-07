"""
Run the FINCON system with synthetic data to demonstrate full functionality.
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
        logging.FileHandler('fincon_run.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_run")

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.news_analyst import NewsAnalyst
from agents.analyst_agents.filing_analyst import FilingAnalyst
from agents.analyst_agents.ecc_analyst import ECCAnalyst
from agents.analyst_agents.data_analyst import DataAnalyst
from risk_control.within_episode import WithinEpisodeRiskControl
from utils.cross_validation import WalkForwardCV

class FINCONRunner:
    """
    Class to run the FINCON system with synthetic data.
    """
    
    def __init__(self, symbols=None, start_date=None, end_date=None):
        """Initialize FINCON runner."""
        self.symbols = symbols or ["SYNTH"]
        self.start_date = start_date or "2022-01-01"
        self.end_date = end_date or "2022-12-31"
        
        # Initialize agents
        self.manager_agent = ManagerAgent(
            agent_id="manager_runner",
            target_symbols=self.symbols
        )
        
        # Initialize within-episode risk control
        self.within_episode_risk_control = WithinEpisodeRiskControl(
            confidence_level=0.01,
            threshold_decline=0.05
        )
        
        # Initialize analyst agents
        self.news_analyst = NewsAnalyst("news_runner", self.symbols)
        self.filing_analyst = FilingAnalyst("filing_runner", self.symbols)
        self.ecc_analyst = ECCAnalyst("ecc_runner", self.symbols)
        self.data_analyst = DataAnalyst("data_runner", self.symbols)
        
        # Data storage
        self.market_data = {}
        self.news_data = []
        self.filings_data = []
        self.ecc_data = []
        
        logger.info(f"Initialized FINCON runner for symbols: {', '.join(self.symbols)}")
        
    def create_synthetic_data(self):
        """Create comprehensive synthetic financial data."""
        logger.info(f"Creating synthetic data from {self.start_date} to {self.end_date}")
        
        # Create date range (business days only)
        dates = pd.bdate_range(start=self.start_date, end=self.end_date)
        
        # Create market data for each symbol
        for symbol in self.symbols:
            # Create synthetic price data with realistic characteristics
            n_days = len(dates)
            initial_price = 100.0 + np.random.random() * 100  # Random initial price between 100-200
            
            # Generate prices with realistic trends and volatility
            base_trend = np.random.normal(0.0003, 0.0001)  # Small positive trend
            volatility = 0.01 + np.random.random() * 0.015  # Realistic volatility
            prices = [initial_price]
            
            # Add some realistic patterns
            for i in range(1, n_days):
                # Add some momentum effect
                if i > 5:
                    momentum = (prices[-1] - prices[-5]) / prices[-5] * 0.05
                else:
                    momentum = 0
                
                # Random return with momentum
                change = np.random.normal(base_trend + momentum, volatility)
                new_price = prices[-1] * (1 + change)
                prices.append(max(new_price, 0.01))  # Ensure positive prices
            
            # Create DataFrame with realistic columns
            df = pd.DataFrame({
                'Open': [p * (1 + np.random.normal(0, 0.001)) for p in prices],
                'High': [p * (1 + abs(np.random.normal(0, 0.003))) for p in prices],
                'Low': [p * (1 - abs(np.random.normal(0, 0.003))) for p in prices],
                'Close': prices,
                'Adj Close': prices,
                'Volume': [np.random.randint(1000000, 10000000) for _ in prices]
            }, index=dates)
            
            # Add technical indicators
            df['SMA20'] = df['Close'].rolling(window=20).mean()
            df['SMA50'] = df['Close'].rolling(window=50).mean()
            df['RSI'] = 30 + np.random.random(len(df)) * 40  # RSI between 30-70
            
            self.market_data[symbol] = df
        
        # Create synthetic news data
        for symbol in self.symbols:
            for i in range(0, len(dates), 7):  # Create news every week
                if np.random.random() > 0.6:  # 40% chance of news
                    sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.4, 0.3, 0.3])
                    news_item = {
                        'id': f"{symbol}_news_{i}",
                        'date': dates[i].strftime('%Y-%m-%d'),
                        'title': f"{symbol} {'exceeds' if sentiment == 'positive' else 'misses' if sentiment == 'negative' else 'meets'} earnings expectations",
                        'source': 'Financial Times',
                        'symbols': [symbol],
                        'content': f"Synthetic news article about {symbol} reporting {'strong' if sentiment == 'positive' else 'disappointing' if sentiment == 'negative' else 'mixed'} financial results."
                    }
                    self.news_data.append(news_item)
        
        # Create synthetic filings data
        for symbol in self.symbols:
            for i in range(0, len(dates), 90):  # Create filings every quarter
                if i < len(dates):
                    filing = {
                        'type': np.random.choice(['10-Q', '10-K']),
                        'company': f"{symbol} Corporation",
                        'symbol': symbol,
                        'date_filed': dates[i].strftime('%Y-%m-%d'),
                        'period_ending': dates[i].strftime('%Y-%m-%d'),
                        'mda': f"Management discussion and analysis for {symbol} reporting period showing {'growth' if np.random.random() > 0.5 else 'challenges'} in {'core business' if np.random.random() > 0.5 else 'new markets'}."
                    }
                    self.filings_data.append(filing)
        
        # Create synthetic earnings call data
        for symbol in self.symbols:
            for i in range(0, len(dates), 90):  # Create earnings calls every quarter
                if i < len(dates):
                    tone = np.random.choice(['POSITIVE', 'NEGATIVE', 'NEUTRAL'], p=[0.4, 0.2, 0.4])
                    call = {
                        'company': f"{symbol} Corporation",
                        'symbol': symbol,
                        'date': dates[i].strftime('%Y-%m-%d'),
                        'quarter': f"Q{i//90 + 1} 2022",
                        'transcript': f"Synthetic earnings call transcript for {symbol}. CEO discusses {'strong performance' if tone == 'POSITIVE' else 'market challenges' if tone == 'NEGATIVE' else 'mixed results'}.",
                        'audio_analysis': {
                            'tone': tone,
                            'confidence': np.random.choice(['HIGH', 'MEDIUM', 'LOW']),
                            'pace': np.random.choice(['FAST', 'NORMAL', 'SLOW'])
                        }
                    }
                    self.ecc_data.append(call)
        
        logger.info(f"Created synthetic data: {len(self.market_data)} market, "
                   f"{len(self.news_data)} news, {len(self.filings_data)} filings, {len(self.ecc_data)} ECC")
        
    def load_data(self):
        """Load synthetic data."""
        logger.info("Loading synthetic data")
        self.create_synthetic_data()
        logger.info("Data loading completed")
        
    def process_data(self):
        """Process data with analyst agents."""
        logger.info("Processing data with analyst agents")
        
        # Process market data with data analyst
        market_analysis = {}
        if self.market_data:
            logger.info("Processing market data")
            market_analysis = self.data_analyst.process(self.market_data)
        
        # Process news with news analyst
        news_analysis = {}
        if self.news_data:
            logger.info("Processing news data")
            news_analysis = self.news_analyst.process(self.news_data)
        
        # Process filings with filing analyst
        filing_analysis = {}
        if self.filings_data:
            logger.info("Processing filings data")
            filing_analysis = self.filing_analyst.process(self.filings_data)
        
        # Process earnings calls with ECC analyst
        ecc_analysis = {}
        if self.ecc_data:
            logger.info("Processing earnings call data")
            ecc_analysis = self.ecc_analyst.process(self.ecc_data)
        
        # Combine all analyses
        combined_analysis = {
            "data_analyst": market_analysis,
            "news_analyst": news_analysis,
            "filing_analyst": filing_analysis,
            "ecc_analyst": ecc_analysis
        }
        
        logger.info("Data processing completed")
        return combined_analysis
        
    def make_decisions(self, analysis):
        """Make trading decisions with manager agent."""
        logger.info("Making trading decisions")
        decision = self.manager_agent.process(analysis)
        logger.info("Trading decisions completed")
        return decision
        
    def run_system(self):
        """Run the complete FINCON system."""
        print("="*80)
        print("RUNNING FINCON SYSTEM")
        print("="*80)
        print(f"Symbols: {', '.join(self.symbols)}")
        print(f"Period: {self.start_date} to {self.end_date}")
        print()
        
        # Load data
        print("1. Loading synthetic data...")
        self.load_data()
        
        # Process data
        print("2. Processing data with analyst agents...")
        analysis = self.process_data()
        
        # Make decisions
        print("3. Making trading decisions...")
        decision = self.make_decisions(analysis)
        
        # Display results
        print("\n" + "="*80)
        print("FINCON SYSTEM RESULTS")
        print("="*80)
        
        print("\nMarket Analysis Summary:")
        if "technical_indicators" in analysis.get("data_analyst", {}):
            for symbol in self.symbols:
                if symbol in analysis["data_analyst"]["technical_indicators"]:
                    indicators = analysis["data_analyst"]["technical_indicators"][symbol]
                    print(f"  {symbol}:")
                    print(f"    Close Price: {indicators.get('Close', 'N/A'):.2f}")
                    print(f"    RSI: {indicators.get('RSI', 'N/A'):.2f}")
                    print(f"    20-day SMA: {indicators.get('SMA20', 'N/A'):.2f}")
        
        print(f"\nTrading Decision:")
        print(f"  Decision: {decision.get('decision', 'N/A')}")
        print(f"  Position Size: {decision.get('position_size', 'N/A')}")
        reasoning = decision.get('reasoning', 'N/A')
        print(f"  Reasoning: {reasoning[:200]}{'...' if len(reasoning) > 200 else ''}")
        
        print(f"\nData Summary:")
        print(f"  Market Data: {len(self.market_data)} symbols")
        print(f"  News Articles: {len(self.news_data)}")
        print(f"  SEC Filings: {len(self.filings_data)}")
        print(f"  Earnings Calls: {len(self.ecc_data)}")
        
        print("\n" + "="*80)
        print("FINCON SYSTEM EXECUTION COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        return {
            "analysis": analysis,
            "decision": decision,
            "data_summary": {
                "market_data": len(self.market_data),
                "news_data": len(self.news_data),
                "filings_data": len(self.filings_data),
                "ecc_data": len(self.ecc_data)
            }
        }

def main():
    """Main function to run the FINCON system."""
    # Configuration
    symbols = ["TECH", "FIN", "HEALTH"]
    start_date = "2022-01-01"
    end_date = "2022-12-31"
    
    # Initialize and run FINCON
    fincon = FINCONRunner(symbols=symbols, start_date=start_date, end_date=end_date)
    results = fincon.run_system()
    
    # Optionally save results
    try:
        with open("fincon_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to fincon_results.json")
    except Exception as e:
        print(f"\nCould not save results to file: {e}")

if __name__ == "__main__":
    main()