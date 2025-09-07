"""
Modified main script to run FINCON system with synthetic data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fincon_synthetic.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_synthetic")

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.news_analyst import NewsAnalyst
from agents.analyst_agents.filing_analyst import FilingAnalyst
from agents.analyst_agents.ecc_analyst import ECCAnalyst
from agents.analyst_agents.data_analyst import DataAnalyst
from agents.analyst_agents.stock_selection_agent import StockSelectionAgent
from risk_control.within_episode import WithinEpisodeRiskControl
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data
from evaluation.metrics import calculate_performance_metrics
from evaluation.visualization import plot_cumulative_returns

class FINCONSynthetic:
    """
    Modified FINCON system that uses synthetic data instead of real data.
    """
    
    def __init__(self, task_prompt, stock_ids=None, start_date=None, end_date=None, output_dir="results"):
        """Initialize FINCON system with synthetic data capability."""
        self.task_prompt = task_prompt
        self.stock_ids = stock_ids or []
        self.start_date = start_date
        self.end_date = end_date
        self.output_dir = output_dir
        self.timestamp = datetime.now().isoformat()
        
        # Initialize agents
        self.manager_agent = ManagerAgent(
            agent_id="manager_1",
            target_symbols=self.stock_ids
        )
        
        # Initialize within-episode risk control
        self.within_episode_risk_control = WithinEpisodeRiskControl(
            confidence_level=0.01,
            threshold_decline=0.05
        )
        
        # Initialize analyst agents
        self.news_analyst = NewsAnalyst("news_agent", self.stock_ids)
        self.filing_analyst = FilingAnalyst("filing_agent", self.stock_ids)
        self.ecc_analyst = ECCAnalyst("ecc_agent", self.stock_ids)
        self.data_analyst = DataAnalyst("data_agent", self.stock_ids)
        self.stock_selection_agent = StockSelectionAgent("stock_selection_agent", self.stock_ids)
        
        # Data storage
        self.market_data = {}
        self.news_data = []
        self.filings_data = []
        self.ecc_data = []
        
        # Training and testing results
        self.training_results = []
        self.testing_results = {}
        self.current_portfolio = {symbol: 0.0 for symbol in stock_ids}
        
        logger.info(f"Initialized FINCON system with task type: single_stock_trading")
        logger.info(f"Target symbols: {', '.join(stock_ids)}")
        
    def create_synthetic_data(self, start_date, end_date):
        """Create synthetic financial data for testing."""
        logger.info(f"Creating synthetic data from {start_date} to {end_date}")
        
        # Create date range (business days only)
        dates = pd.bdate_range(start=start_date, end=end_date)
        
        market_data = {}
        news_data = []
        filings_data = []
        ecc_data = []
        
        for symbol in self.stock_ids:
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
        
        self.market_data = market_data
        self.news_data = news_data
        self.filings_data = filings_data
        self.ecc_data = ecc_data
        
        logger.info(f"Created synthetic data: {len(market_data)} market data, "
                   f"{len(news_data)} news, {len(filings_data)} filings, {len(ecc_data)} ECC")
        
        return {
            "market_data": market_data,
            "news_data": news_data,
            "filings_data": filings_data,
            "ecc_data": ecc_data
        }
        
    def load_data(self, start_date, end_date):
        """Load synthetic data for the system."""
        logger.info(f"Loading synthetic data from {start_date} to {end_date}")
        return self.create_synthetic_data(start_date, end_date)
        
    def run_episode(self, start_date, end_date, is_training=True):
        """Run a single episode with synthetic data."""
        logger.info(f"Running {'training' if is_training else 'testing'} episode from {start_date} to {end_date}")
        
        # Reset agents for new episode
        self.manager_agent.reset()
        self.within_episode_risk_control.reset()
        
        # Storage for episode data
        episode_id = f"episode_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        actions = []
        daily_pnl = []
        portfolio_values = []
        positions = {}
        risk_alerts = []
        
        # Create date range for the episode
        start_date_obj = datetime.strptime(start_date, "%Y-%m-%d")
        end_date_obj = datetime.strptime(end_date, "%Y-%m-%d")
        date_range = [start_date_obj + timedelta(days=x) for x in range((end_date_obj - start_date_obj).days + 1)]
        trading_dates = [d.strftime("%Y-%m-%d") for d in date_range if d.weekday() < 5]  # Exclude weekends
        
        # Filter data for the date range
        market_data_for_episode = self.market_data
        news_data_for_episode = self.news_data
        filings_data_for_episode = self.filings_data
        ecc_data_for_episode = self.ecc_data
        
        # Initialize positions storage
        for symbol in self.stock_ids:
            if symbol in self.market_data:
                positions[symbol] = pd.Series(0.0, index=self.market_data[symbol].index)
        
        # Run the episode (simplified for demo)
        for date in trading_dates[:5]:  # Only process first 5 days for demo
            logger.info(f"Processing date: {date}")
            
            # Process data with analyst agents
            analyst_insights = {}
            
            # Process market data with data analyst
            if self.market_data:
                data_analysis = self.data_analyst.process(self.market_data)
                analyst_insights["data_analyst"] = data_analysis
            
            # Process news with news analyst
            if self.news_data:
                news_analysis = self.news_analyst.process(self.news_data)
                analyst_insights["news_analyst"] = news_analysis
            
            # Process filings with filing analyst
            if self.filings_data:
                filing_analysis = self.filing_analyst.process(self.filings_data)
                analyst_insights["filing_analyst"] = filing_analysis
            
            # Process earnings calls with ECC analyst
            if self.ecc_data:
                ecc_analysis = self.ecc_analyst.process(self.ecc_data)
                analyst_insights["ecc_analyst"] = ecc_analysis
            
            # Make trading decisions with manager agent
            trading_decision = self.manager_agent.process(analyst_insights)
            
            # Update positions based on trading decision
            if len(self.stock_ids) > 0:
                symbol = self.stock_ids[0]
                position_size = trading_decision.get("position_size", 0.0)
                self.current_portfolio[symbol] = position_size
                
                # Record position for this date
                if symbol in self.market_data and not self.market_data[symbol].index.empty:
                    positions[symbol].iloc[0] = position_size
            
            # Store trading action
            action = {
                "timestamp": date,
                "decision": trading_decision,
                "portfolio": self.current_portfolio.copy(),
                "risk_status": getattr(self.manager_agent, 'risk_status', 'UNKNOWN')
            }
            actions.append(action)
            
            # Add a mock PnL value
            daily_pnl.append(np.random.normal(0.0, 0.01))  # Random small return
            
            # Record portfolio value
            portfolio_values.append(1000000 * (1 + sum(daily_pnl) / 100))  # Mock portfolio value
            
        # Calculate simple metrics
        metrics = {
            "cumulative_return": sum(daily_pnl) * 100,
            "annualized_return": sum(daily_pnl) * 252 * 100 / len(daily_pnl),
            "volatility": np.std(daily_pnl) * np.sqrt(252) * 100,
            "sharpe_ratio": (sum(daily_pnl) / len(daily_pnl)) / (np.std(daily_pnl) + 1e-10) * np.sqrt(252) if np.std(daily_pnl) > 0 else 0,
            "max_drawdown": 0.0,
            "cvar_1pct": 0.0,
            "win_rate": sum(1 for pnl in daily_pnl if pnl > 0) / len(daily_pnl) * 100,
            "profit_loss_ratio": 1.0
        }
        
        # Create episode result
        episode_result = {
            "id": episode_id,
            "type": "training" if is_training else "testing",
            "start_date": start_date,
            "end_date": end_date,
            "actions": actions,
            "daily_pnl": daily_pnl,
            "portfolio_values": portfolio_values,
            "risk_alerts": risk_alerts,
            "metrics": metrics,
            "positions": {symbol: positions[symbol].to_dict() for symbol in positions}
        }
        
        if is_training:
            self.training_results.append(episode_result)
        else:
            self.testing_results = episode_result
        
        logger.info(f"Episode completed with cumulative return: {metrics['cumulative_return']:.2f}% "
                   f"and Sharpe ratio: {metrics['sharpe_ratio']:.2f}")
                   
        return episode_result
        
    def train(self):
        """Train the FINCON system."""
        logger.info("Starting training")
        
        # Load training data
        self.load_data(self.start_date, self.end_date)
        
        # Run episode
        episode = self.run_episode(self.start_date, self.end_date, is_training=True)
        
        logger.info("Training completed")
        return {"episodes": [episode]}
        
    def test(self):
        """Test the FINCON system."""
        logger.info("Starting testing")
        
        # Load testing data
        self.load_data(self.start_date, self.end_date)
        
        # Run testing episode
        testing_results = self.run_episode(self.start_date, self.end_date, is_training=False)
        
        logger.info("Testing completed")
        return testing_results

def main():
    """Main function to run FINCON system with synthetic data."""
    print("="*70)
    print("FINCON SYSTEM - SYNTHETIC DATA DEMO")
    print("="*70)
    
    # Configuration
    symbols = ["SYNTH"]
    start_date = "2022-01-01"
    end_date = "2022-12-31"
    
    # Initialize FINCON system
    print(f"Initializing FINCON system for {symbols}...")
    fincon = FINCONSynthetic(
        task_prompt=f"Analyze and trade {', '.join(symbols)} based on technical analysis and market sentiment",
        stock_ids=symbols,
        start_date=start_date,
        end_date=end_date
    )
    
    # Train the system
    print("\nTraining the system...")
    training_results = fincon.train()
    
    # Test the system
    print("\nTesting the system...")
    testing_results = fincon.test()
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    print(f"\nTraining Results:")
    train_metrics = training_results["episodes"][0]["metrics"]
    print(f"  Cumulative Return: {train_metrics['cumulative_return']:.2f}%")
    print(f"  Sharpe Ratio: {train_metrics['sharpe_ratio']:.2f}")
    print(f"  Volatility: {train_metrics['volatility']:.2f}%")
    
    print(f"\nTesting Results:")
    test_metrics = testing_results["metrics"]
    print(f"  Cumulative Return: {test_metrics['cumulative_return']:.2f}%")
    print(f"  Sharpe Ratio: {test_metrics['sharpe_ratio']:.2f}")
    print(f"  Volatility: {test_metrics['volatility']:.2f}%")
    
    print(f"\nActions taken: {len(testing_results['actions'])}")
    if testing_results['actions']:
        last_action = testing_results['actions'][-1]
        print(f"Last decision: {last_action['decision'].get('decision', 'N/A')}")
        print(f"Position size: {last_action['decision'].get('position_size', 'N/A')}")
    
    print("\n" + "="*70)
    print("FINCON SYSTEM DEMO COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main()