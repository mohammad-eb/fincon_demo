"""
Main script for FINCON system.
Implements a synthesized LLM multi-agent system with conceptual verbal reinforcement
for enhanced financial decision making.
"""

import os
import json
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# Import FINCON components
from agents.manager_agent import ManagerAgent
from agents.analyst_agents.news_analyst import NewsAnalyst
from agents.analyst_agents.filing_analyst import FilingAnalyst
from agents.analyst_agents.ecc_analyst import ECCAnalyst
from agents.analyst_agents.data_analyst import DataAnalyst
from agents.analyst_agents.stock_selection_agent import StockSelectionAgent
from agents.risk_control_agent import RiskControlAgent
from risk_control.within_episode import WithinEpisodeRiskControl
from risk_control.over_episode import OverEpisodeRiskControl
from utils.data_utils import load_stock_data, load_news_data, load_filings_data, load_ecc_data
from utils.financial_metrics import evaluate_trading_performance
from utils.llm_utils import LLMClient
from utils.cross_validation import WalkForwardCV, validate_data_quality, handle_missing_data, create_data_validation_report
from evaluation.metrics import calculate_performance_metrics
from evaluation.visualization import plot_cumulative_returns, plot_trading_positions, create_performance_report

import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fincon.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_main")

class FINCON:
    """
    FINCON system main class.
    
    Orchestrates the interaction between manager agent, analyst agents,
    and risk control components for financial decision making.
    """
    
    def __init__(
        self,
        task_prompt,
        stock_ids=None,
        start_date=None,
        end_date=None,
        max_time_steps=None,
        max_episode_steps=None,
        output_dir=None
    ):
        """Initialize FINCON system."""
        self.task_prompt = task_prompt
        self.stock_ids = stock_ids or []
        self.start_date = start_date
        self.end_date = end_date
        self.max_time_steps = max_time_steps or config.MAX_TIME_STEPS
        self.max_episode_steps = max_episode_steps or config.MAX_EPISODE_STEPS
        self.output_dir = output_dir or config.RESULTS_DIR
        self.timestamp = datetime.now().isoformat()  # Add timestamp attribute
        
        # Add max_episodes attribute
        self.max_episodes = config.MAX_EPISODES
        
        # Initialize agents
        self.manager_agent = ManagerAgent(
            agent_id="manager_1",
            target_symbols=self.stock_ids
        )
        
        # Initialize within-episode risk control
        self.within_episode_risk_control = WithinEpisodeRiskControl(
            confidence_level=config.CVAR_CONFIDENCE_LEVEL,
            threshold_decline=config.CVAR_THRESHOLD_DECLINE
        )
        
        # Initialize analyst agents - removed agent_type parameter since it's defined in the classes
        self.news_analyst = NewsAnalyst("news_agent", self.stock_ids)
        self.filing_analyst = FilingAnalyst("filing_agent", self.stock_ids)
        self.ecc_analyst = ECCAnalyst("ecc_agent", self.stock_ids)
        self.data_analyst = DataAnalyst("data_agent", self.stock_ids)
        self.stock_selection_agent = StockSelectionAgent("stock_selection_agent", self.stock_ids)
        
        # Set task type for manager
        self.manager_agent.task_type = config.TASK_TYPE
        
        # Data storage
        self.market_data = {}
        self.news_data = []
        self.filings_data = []
        self.ecc_data = []
        
        # Training and testing results
        self.training_results = []
        self.testing_results = {}
        self.current_portfolio = {symbol: 0.0 for symbol in stock_ids}
        
        logger.info(f"Initialized FINCON system with task type: {config.TASK_TYPE}")
        logger.info(f"Target symbols: {', '.join(stock_ids)}")
        
    def load_data(self, start_date, end_date, use_cache=True, validate_quality=True):
        """
        Load data for the system.
        
        Args:
            start_date (str): Start date for data loading
            end_date (str): End date for data loading
            use_cache (bool): Whether to use cached data
            validate_quality (bool): Whether to validate data quality
            
        Returns:
            dict: Loaded data
        """
        logger.info(f"Loading data from {start_date} to {end_date}")
        
        # Load stock price data
        self.market_data = load_stock_data(
            self.stock_ids, start_date, end_date, 
            data_dir=os.path.join(config.DATA_DIR, "stock_data"),
            use_cache=use_cache
        )
        
        # Validate data quality if requested
        if validate_quality and self.market_data:
            logger.info("Validating data quality...")
            issues = validate_data_quality(self.market_data)
            validation_report = create_data_validation_report(issues)
            logger.info(validation_report)
            
            # Handle missing data
            for symbol in self.market_data:
                self.market_data[symbol] = handle_missing_data(self.market_data[symbol], method='interpolate')
        
        # Load news data
        self.news_data = load_news_data(
            self.stock_ids, start_date, end_date,
            data_dir=os.path.join(config.DATA_DIR, "news_data"),
            use_cache=use_cache
        )
        
        # Load filings data
        self.filings_data = load_filings_data(
            self.stock_ids, start_date, end_date,
            data_dir=os.path.join(config.DATA_DIR, "filings"),
            use_cache=use_cache
        )
        
        # Load ECC data
        self.ecc_data = load_ecc_data(
            self.stock_ids, start_date, end_date,
            data_dir=os.path.join(config.DATA_DIR, "ecc_audio"),
            use_cache=use_cache
        )
        
        logger.info(f"Loaded {len(self.market_data)} stock prices, {len(self.news_data)} news articles, "
                   f"{len(self.filings_data)} SEC filings, and {len(self.ecc_data)} earnings calls")
                   
        return {
            "market_data": self.market_data,
            "news_data": self.news_data,
            "filings_data": self.filings_data,
            "ecc_data": self.ecc_data
        }
        
    def run_episode(self, start_date, end_date, is_training=True):
        """
        Run a single episode.
        
        Args:
            start_date (str): Start date for the episode
            end_date (str): End date for the episode
            is_training (bool): Whether this is a training episode
            
        Returns:
            dict: Episode results
        """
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
        market_data_for_episode = {}
        for symbol, data in self.market_data.items():
            mask = (data.index >= start_date) & (data.index <= end_date)
            market_data_for_episode[symbol] = data[mask]
        
        news_data_for_episode = [news for news in self.news_data if start_date <= news["date"] <= end_date]
        filings_data_for_episode = [filing for filing in self.filings_data if start_date <= filing["date_filed"] <= end_date]
        ecc_data_for_episode = [call for call in self.ecc_data if start_date <= call["date"] <= end_date]
        
        # Initialize positions storage
        for symbol in self.stock_ids:
            positions[symbol] = pd.Series(0.0, index=market_data_for_episode[symbol].index)
        
        # Initialize portfolio selection for portfolio management
        portfolio_stocks = self.stock_ids
        if config.TASK_TYPE == "portfolio_management" and len(self.stock_ids) > 3:
            # Select a subset of stocks for portfolio
            portfolio_selection = self.stock_selection_agent.process(
                market_data_for_episode, 
                num_stocks=min(3, len(self.stock_ids))
            )
            portfolio_stocks = portfolio_selection["selected_stocks"]
            
            logger.info(f"Selected portfolio stocks: {', '.join(portfolio_stocks)}")
        
        # Run the episode day by day
        for date in trading_dates:
            # Get data for the current date
            current_date_data = self._get_data_for_date(date, market_data_for_episode, news_data_for_episode, 
                                                      filings_data_for_episode, ecc_data_for_episode)
            
            # Skip days with missing data
            if not current_date_data["market_data"]:
                continue
                
            # Process data with analyst agents
            analyst_insights = self._run_analyst_agents(current_date_data)
            
            # Check for risk alerts
            risk_alert = None
            if len(daily_pnl) > 0:
                last_pnl = daily_pnl[-1]
                cvar = self.within_episode_risk_control.update_pnl(last_pnl)
                risk_alert = self.within_episode_risk_control.check_risk_alert()
                
                if risk_alert:
                    risk_alerts.append(risk_alert)
                    logger.warning(f"Risk alert triggered on {date}: {risk_alert['level']}")
            
            # Make trading decisions with manager agent
            observations = {**analyst_insights}
            if risk_alert:
                observations["risk_alert"] = risk_alert
                
            trading_decision = self.manager_agent.process(observations)
            
            # Update positions based on trading decision
            if config.TASK_TYPE == "single_stock_trading":
                symbol = self.stock_ids[0]
                position_size = trading_decision["position_size"]
                self.current_portfolio[symbol] = position_size
                
                # Record position for this date
                date_idx = current_date_data["market_data"][symbol].index
                if not date_idx.empty:
                    positions[symbol].loc[date_idx[0]] = position_size
                
            else:  # Portfolio management
                for symbol, weight in trading_decision["weights"].items():
                    self.current_portfolio[symbol] = weight
                    
                    # Record position for this date
                    if symbol in current_date_data["market_data"]:
                        date_idx = current_date_data["market_data"][symbol].index
                        if not date_idx.empty:
                            positions[symbol].loc[date_idx[0]] = weight
            
            # Store trading action
            action = {
                "timestamp": date,
                "decision": trading_decision,
                "portfolio": self.current_portfolio.copy(),
                "risk_status": self.manager_agent.risk_status
            }
            actions.append(action)
            
            # Calculate PnL for the day
            day_pnl = self._calculate_daily_pnl(date, positions, market_data_for_episode)
            
            # Ensure day_pnl is a float before appending
            try:
                day_pnl = float(day_pnl)
            except (ValueError, TypeError):
                logger.warning(f"Could not convert day_pnl to float: {day_pnl}. Using 0.0 instead.")
                day_pnl = 0.0
                
            daily_pnl.append(day_pnl)
            
            # Record portfolio value
            portfolio_value = self._calculate_portfolio_value(date, positions, market_data_for_episode)
            portfolio_values.append(portfolio_value)
            
            # Perform self-reflection if PnL is negative or risk alert is triggered
            if day_pnl < 0 or risk_alert:
                reflection = self.manager_agent.self_reflect(day_pnl)
                logger.info(f"Self-reflection on {date}: {reflection[:100]}...")
                
            # Send feedback to analysts based on performance
            feedback = self.manager_agent.send_feedback_to_analysts(day_pnl)
            for analyst_id, analyst_feedback in feedback.items():
                if analyst_id == "news_analyst":
                    self.news_analyst.receive_feedback(analyst_feedback)
                elif analyst_id == "filing_analyst":
                    self.filing_analyst.receive_feedback(analyst_feedback)
                elif analyst_id == "ecc_analyst":
                    self.ecc_analyst.receive_feedback(analyst_feedback)
                elif analyst_id == "data_analyst":
                    self.data_analyst.receive_feedback(analyst_feedback)
        
        # Calculate overall performance metrics
        metrics = self._calculate_episode_metrics(daily_pnl, positions, market_data_for_episode)
        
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
        
        # If it's a training episode, store in episodic memory
        if is_training:
            self.manager_agent.episodic_memory.add_episode(
                episode_id, start_date, end_date, actions, daily_pnl, metrics
            )
            self.training_results.append(episode_result)
        else:
            self.testing_results = episode_result
        
        logger.info(f"Episode completed with cumulative return: {metrics['cumulative_return']:.2f}% "
                   f"and Sharpe ratio: {metrics['sharpe_ratio']:.2f}")
                   
        return episode_result
        
    def train(self, use_cross_validation=False, n_cv_splits=3):
        """
        Train the FINCON system for multiple episodes.
        
        Args:
            use_cross_validation (bool): Whether to use cross-validation
            n_cv_splits (int): Number of cross-validation splits
            
        Returns:
            dict: Training results
        """
        if use_cross_validation:
            return self._train_with_cross_validation(n_cv_splits)
        else:
            return self._train_standard()
            
    def _train_standard(self):
        """
        Standard training without cross-validation.
        
        Returns:
            dict: Training results
        """
        logger.info(f"Starting standard training with {self.max_episodes} episodes")
        
        # Load training data
        self.load_data(self.start_date, self.end_date)
        
        # Run episodes
        for i in range(self.max_episodes):
            logger.info(f"Starting training episode {i+1}/{self.max_episodes}")
            
            # Run episode
            episode = self.run_episode(self.start_date, self.end_date, is_training=True)
            
            # Skip belief update for first episode
            if i == 0:
                continue
                
            # Compare with previous episode and update beliefs
            prev_episode = self.training_results[i-1]
            
            # For now, skip the episode comparison since RiskControlAgent is abstract
            # comparison = self.risk_control_agent.process_episode_comparison(
            #     episode, prev_episode
            # )
            
            # Create a simple comparison with required fields
            belief_update_id = f"belief_update_{datetime.now().strftime('%Y%m%d%H%M%S')}"

            performance_delta = episode["metrics"]["sharpe_ratio"] - prev_episode["metrics"]["sharpe_ratio"]
            comparison = {
                "id": belief_update_id,
                "timestamp": datetime.now().isoformat(),
                "type": "performance_comparison",
                "performance_delta": performance_delta,
                "beliefs_update": {
                    "id": belief_update_id,
                    "metrics_delta": {
                        "sharpe_ratio": performance_delta,
                        "cumulative_return": episode["metrics"]["cumulative_return"] - prev_episode["metrics"]["cumulative_return"]
                    },
                    "propagation_map": {
                        "data_analyst": {"weight": 0.25},
                        "news_analyst": {"weight": 0.25},
                        "filing_analyst": {"weight": 0.25},
                        "ecc_analyst": {"weight": 0.25}
                    },
                    "action_adjustments": [],  # Empty list for now
                    "updated_beliefs": {  # Add the updated beliefs structure
                        "market_conditions": {},
                        "risk_appetite": 1.0 if performance_delta > 0 else 0.5,
                        "strategy_adjustments": []
                    }
                }
            }
            
            # Update manager's investment beliefs
            self.manager_agent.update_investment_beliefs(comparison["beliefs_update"])
            
            # Log results
            logger.info(f"Episode {i+1} completed with return: {episode['metrics']['cumulative_return']:.2f}% "
                       f"and Sharpe ratio: {episode['metrics']['sharpe_ratio']:.2f}")
            
            # Save intermediate results every few episodes
            if (i + 1) % 5 == 0 or (i + 1) == self.max_episodes:
                try:
                    self._save_training_results()
                except Exception as e:
                    logger.error(f"Error saving training results: {e}")
                    # Continue with training even if saving fails
        
        logger.info("Training completed")
        
        # Get best episode by Sharpe ratio
        best_episode = max(self.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])
        logger.info(f"Best training episode: {best_episode['id']} with "
                   f"Sharpe ratio: {best_episode['metrics']['sharpe_ratio']:.2f}")
        
        return {
            "episodes": self.training_results,
            "best_episode": best_episode
        }
        
    def _train_with_cross_validation(self, n_cv_splits=3):
        """
        Train the FINCON system using walk-forward cross-validation.
        
        Args:
            n_cv_splits (int): Number of cross-validation splits
            
        Returns:
            dict: Cross-validation training results
        """
        logger.info(f"Starting cross-validation training with {n_cv_splits} splits")
        
        # Initialize cross-validation
        cv = WalkForwardCV(n_splits=n_cv_splits, train_size=0.6, test_size=0.2)
        splits = cv.split(self.start_date, self.end_date)
        
        # Validate splits
        if not cv.validate_splits(splits):
            logger.error("Invalid cross-validation splits. Falling back to standard training.")
            return self._train_standard()
            
        cv_results = []
        
        # Run cross-validation
        for i, split in enumerate(splits):
            logger.info(f"Starting CV fold {i+1}/{len(splits)}")
            logger.info(f"Train: {split['train_start']} to {split['train_end']}")
            logger.info(f"Test: {split['test_start']} to {split['test_end']}")
            
            # Reset training results for this fold
            self.training_results = []
            
            # Load training data for this fold
            self.load_data(split["train_start"], split["train_end"])
            
            # Run training episodes for this fold
            fold_episodes = []
            for j in range(self.max_episodes):
                logger.info(f"Starting training episode {j+1}/{self.max_episodes} for fold {i+1}")
                
                # Run episode
                episode = self.run_episode(split["train_start"], split["train_end"], is_training=True)
                fold_episodes.append(episode)
                
                # Skip belief update for first episode
                if j == 0:
                    continue
                    
                # Compare with previous episode and update beliefs
                prev_episode = fold_episodes[j-1]
                
                # Create a simple comparison with required fields
                belief_update_id = f"belief_update_{datetime.now().strftime('%Y%m%d%H%M%S')}"

                performance_delta = episode["metrics"]["sharpe_ratio"] - prev_episode["metrics"]["sharpe_ratio"]
                comparison = {
                    "id": belief_update_id,
                    "timestamp": datetime.now().isoformat(),
                    "type": "performance_comparison",
                    "performance_delta": performance_delta,
                    "beliefs_update": {
                        "id": belief_update_id,
                        "metrics_delta": {
                            "sharpe_ratio": performance_delta,
                            "cumulative_return": episode["metrics"]["cumulative_return"] - prev_episode["metrics"]["cumulative_return"]
                        },
                        "propagation_map": {
                            "data_analyst": {"weight": 0.25},
                            "news_analyst": {"weight": 0.25},
                            "filing_analyst": {"weight": 0.25},
                            "ecc_analyst": {"weight": 0.25}
                        },
                        "action_adjustments": [],  # Empty list for now
                        "updated_beliefs": {  # Add the updated beliefs structure
                            "market_conditions": {},
                            "risk_appetite": 1.0 if performance_delta > 0 else 0.5,
                            "strategy_adjustments": []
                        }
                    }
                }
                
                # Update manager's investment beliefs
                self.manager_agent.update_investment_beliefs(comparison["beliefs_update"])
                
                # Log results
                logger.info(f"Episode {j+1} completed with return: {episode['metrics']['cumulative_return']:.2f}% "
                           f"and Sharpe ratio: {episode['metrics']['sharpe_ratio']:.2f}")
            
            # Test on out-of-sample data
            logger.info(f"Testing fold {i+1} on out-of-sample data")
            self.load_data(split["test_start"], split["test_end"])
            test_episode = self.run_episode(split["test_start"], split["test_end"], is_training=False)
            
            # Calculate fold metrics
            fold_result = {
                "fold": i+1,
                "train_period": {
                    "start": split["train_start"],
                    "end": split["train_end"]
                },
                "test_period": {
                    "start": split["test_start"],
                    "end": split["test_end"]
                },
                "train_episodes": fold_episodes,
                "test_episode": test_episode,
                "train_metrics": [ep["metrics"] for ep in fold_episodes],
                "test_metrics": test_episode["metrics"]
            }
            
            cv_results.append(fold_result)
            
            # Log fold results
            logger.info(f"Fold {i+1} completed. Test Sharpe ratio: {test_episode['metrics']['sharpe_ratio']:.2f}")
        
        # Calculate cross-validation statistics
        test_sharpe_ratios = [fold["test_metrics"]["sharpe_ratio"] for fold in cv_results]
        mean_sharpe = np.mean(test_sharpe_ratios)
        std_sharpe = np.std(test_sharpe_ratios)
        
        logger.info(f"Cross-validation completed. Mean Sharpe ratio: {mean_sharpe:.2f} (+/- {std_sharpe:.2f})")
        
        # Set training results to the last fold's results for consistency
        self.training_results = cv_results[-1]["train_episodes"]
        
        return {
            "cv_results": cv_results,
            "mean_test_sharpe": mean_sharpe,
            "std_test_sharpe": std_sharpe,
            "best_fold": max(cv_results, key=lambda x: x["test_metrics"]["sharpe_ratio"])
        }
        
    def _convert_timestamps_to_strings(self, obj):
        """
        Recursively convert any pandas Timestamp objects to strings in nested structures.
        
        Args:
            obj: Object to process
            
        Returns:
            Object with Timestamps converted to strings
        """
        if isinstance(obj, dict):
            new_dict = {}
            for key, value in obj.items():
                # Convert key if it's a Timestamp
                new_key = str(key) if isinstance(key, pd.Timestamp) else key
                # Recursively process the value
                new_value = self._convert_timestamps_to_strings(value)
                new_dict[new_key] = new_value
            return new_dict
        elif isinstance(obj, (list, tuple)):
            return [self._convert_timestamps_to_strings(item) for item in obj]
        elif isinstance(obj, pd.Timestamp):
            return str(obj)
        elif isinstance(obj, pd.Series):
            # Convert Series to dict and handle Timestamp indices
            series_dict = obj.to_dict()
            if not obj.empty and isinstance(obj.index[0], pd.Timestamp):
                return {str(k): v for k, v in series_dict.items()}
            else:
                return series_dict
        elif isinstance(obj, pd.DataFrame):
            # Convert DataFrame using the utility function
            try:
                return obj.to_dict()
            except:
                return str(obj)
        else:
            return obj
        
    def test(self):
        """
        Test the FINCON system after training.
        
        Returns:
            dict: Testing results
        """
        logger.info("Starting testing")
        
        # Load testing data
        self.load_data(self.start_date, self.end_date)
        
        # Run testing episode
        testing_results = self.run_episode(self.start_date, self.end_date, is_training=False)
        
        # Log results
        logger.info(f"Testing completed with return: {testing_results['metrics']['cumulative_return']:.2f}% " +
                   f"and Sharpe ratio: {testing_results['metrics']['sharpe_ratio']:.2f}")
        
        # Save testing results
        self._save_testing_results()
        
        return testing_results
        
    def _run_analyst_agents(self, data):
        """
        Run all analyst agents on the given data.
        
        Args:
            data (dict): Data for the current date
            
        Returns:
            dict: Insights from analyst agents
        """
        insights = {}
        
        # Process market data with data analyst
        if data["market_data"]:
            data_analysis = self.data_analyst.process(data["market_data"])
            insights["data_analyst"] = data_analysis
        
        # Process news with news analyst
        if data["news_data"]:
            news_analysis = self.news_analyst.process(data["news_data"])
            insights["news_analyst"] = news_analysis
        
        # Process filings with filing analyst
        if data["filings_data"]:
            filing_analysis = self.filing_analyst.process(data["filings_data"])
            insights["filing_analyst"] = filing_analysis
        
        # Process earnings calls with ECC analyst
        if data["ecc_data"]:
            ecc_analysis = self.ecc_analyst.process(data["ecc_data"])
            insights["ecc_analyst"] = ecc_analysis
        
        return insights
        
    def _get_data_for_date(self, date, market_data, news_data, filings_data, ecc_data):
        """
        Get data for a specific date.
        
        Args:
            date (str): Date in YYYY-MM-DD format
            market_data (dict): Market data dictionary
            news_data (list): News data list
            filings_data (list): Filings data list
            ecc_data (list): ECC data list
            
        Returns:
            dict: Data for the date
        """
        # Convert date string to datetime object
        date_obj = pd.to_datetime(date)
        
        # Filter market data for the date
        market_data_for_date = {}
        for symbol, data in market_data.items():
            # Convert index to datetime if it's not already
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # Filter for the date
            date_data = data[data.index.date == date_obj.date()]
            if not date_data.empty:
                market_data_for_date[symbol] = date_data
        
        # Filter news data for the date
        news_data_for_date = [news for news in news_data if news["date"] == date]
        
        # Filter filings data for the date
        filings_data_for_date = [filing for filing in filings_data if filing["date_filed"] == date]
        
        # Filter ECC data for the date
        ecc_data_for_date = [call for call in ecc_data if call["date"] == date]
        
        return {
            "date": date,
            "market_data": market_data_for_date,
            "news_data": news_data_for_date,
            "filings_data": filings_data_for_date,
            "ecc_data": ecc_data_for_date
        }
        
    def _calculate_daily_pnl(self, date, positions, market_data):
        """
        Calculate daily PnL.
        
        Args:
            date (str): Date in YYYY-MM-DD format
            positions (dict): Dictionary of positions for each symbol
            market_data (dict): Market data dictionary
            
        Returns:
            float: Daily PnL percentage
        """
        pnl = 0.0
        position_count = 0
        
        for symbol in self.stock_ids:
            if symbol in positions and symbol in market_data:
                # Get position and return for the date
                position_series = positions[symbol]
                price_series = market_data[symbol]["Close"]
                
                # Skip if price series is empty
                if price_series.empty:
                    continue
                
                # Calculate returns
                price_returns = price_series.pct_change()
                
                # Skip if price returns is empty
                if price_returns.empty:
                    continue
                
                # Get date's return and previous position
                date_mask = price_returns.index.strftime("%Y-%m-%d") == date
                if not any(date_mask):
                    continue
                
                date_return = price_returns[date_mask].iloc[0]
                
                # Get previous day's position
                date_indices = price_returns.index[date_mask]
                if len(date_indices) == 0:
                    continue
                    
                date_index = date_indices[0]
                position_indices = list(position_series.index)
                if date_index not in position_indices:
                    continue
                    
                date_position_idx = position_indices.index(date_index)
                if date_position_idx > 0:
                    prev_position = position_series.iloc[date_position_idx - 1]
                else:
                    prev_position = 0.0
                
                # Calculate PnL
                symbol_pnl = date_return * prev_position
                pnl += symbol_pnl
                position_count += 1
        
        # Average PnL across positions
        if position_count > 0:
            pnl /= position_count
            
        # Ensure return value is a proper float
        try:
            return float(pnl * 100)  # Convert to percentage
        except (ValueError, TypeError):
            return 0.0
        
    def _calculate_portfolio_value(self, date, positions, market_data):
        """
        Calculate portfolio value.
        
        Args:
            date (str): Date in YYYY-MM-DD format
            positions (dict): Dictionary of positions for each symbol
            market_data (dict): Market data dictionary
            
        Returns:
            float: Portfolio value
        """
        # Initial investment amount
        initial_investment = config.INITIAL_INVESTMENT
        
        # Calculate daily returns
        daily_returns = []
        
        for symbol in self.stock_ids:
            if symbol in positions and symbol in market_data:
                # Get position and return for the date
                position_series = positions[symbol]
                price_series = market_data[symbol]["Close"]
                
                # Calculate returns
                price_returns = price_series.pct_change()
                
                # Get date's return and previous position
                date_mask = price_returns.index.strftime("%Y-%m-%d") == date
                if not any(date_mask):
                    continue
                
                date_return = price_returns[date_mask].iloc[0]
                
                # Get previous day's position
                prev_day_idx = list(position_series.index).index(price_returns.index[date_mask][0]) - 1
                if prev_day_idx >= 0:
                    prev_position = position_series.iloc[prev_day_idx]
                else:
                    prev_position = 0.0
                
                # Add to daily returns weighted by position
                daily_returns.append(date_return * prev_position)
        
        # Calculate portfolio return
        if daily_returns:
            portfolio_return = sum(daily_returns) / len(daily_returns)
        else:
            portfolio_return = 0.0
            
        # Calculate cumulative return up to this day
        cumulative_returns = np.array(self._get_cumulative_returns_to_date(date, positions, market_data))
        if len(cumulative_returns) > 0:
            portfolio_value = initial_investment * (1 + cumulative_returns[-1] / 100)
        else:
            portfolio_value = initial_investment
            
        return portfolio_value
        
    def _get_cumulative_returns_to_date(self, end_date, positions, market_data):
        """
        Get cumulative returns up to a specific date.
        
        Args:
            end_date (str): End date in YYYY-MM-DD format
            positions (dict): Dictionary of positions for each symbol
            market_data (dict): Market data dictionary
            
        Returns:
            list: Daily cumulative returns up to the date
        """
        daily_pnl = []
        
        # Get date range
        all_dates = []
        for symbol, data in market_data.items():
            dates = data.index.strftime("%Y-%m-%d").tolist()
            all_dates.extend(dates)
        
        all_dates = sorted(list(set(all_dates)))
        date_range = [d for d in all_dates if d <= end_date]
        
        # Calculate daily PnL for each date
        for date in date_range:
            daily_pnl.append(self._calculate_daily_pnl(date, positions, market_data))
            
        # Calculate cumulative returns
        cumulative_returns = []
        cumulative_return = 0.0
        
        for pnl in daily_pnl:
            cumulative_return = (1 + cumulative_return / 100) * (1 + pnl / 100) * 100 - 100
            cumulative_returns.append(cumulative_return)
            
        return cumulative_returns
        
    def _calculate_episode_metrics(self, daily_pnl, positions, market_data):
        """
        Calculate performance metrics for an episode using evaluation metrics module.
        
        Args:
            daily_pnl (list): List of daily PnL percentages
            positions (dict): Dictionary of positions for each symbol
            market_data (dict): Market data dictionary
            
        Returns:
            dict: Performance metrics
        """
        # Convert positions to DataFrame
        positions_df = {}
        for symbol, pos in positions.items():
            positions_df[symbol] = pos
        positions_df = pd.DataFrame(positions_df)
            
        # Convert market data to DataFrame for prices
        prices_df = {}
        for symbol, data in market_data.items():
            prices_df[symbol] = data["Close"]
        prices_df = pd.DataFrame(prices_df)
            
        # Use evaluation metrics to calculate performance
        from evaluation.metrics import calculate_strategy_returns, calculate_performance_metrics
        
        # Debug: Check if dataframes are valid
        logger.debug(f"Prices DataFrame shape: {prices_df.shape}")
        logger.debug(f"Positions DataFrame shape: {positions_df.shape}")
        
        # Handle empty dataframes
        if prices_df.empty or positions_df.empty:
            logger.warning("Empty dataframes detected, returning default metrics")
            return {
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "volatility": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "cvar_1pct": 0.0,
                "win_rate": 0.0,
                "profit_loss_ratio": 0.0
            }
        
        # Calculate returns using the evaluation module
        try:
            strategy_returns = calculate_strategy_returns(prices_df, positions_df)
        except Exception as e:
            logger.error(f"Error calculating strategy returns: {e}")
            # Return default metrics
            return {
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "volatility": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "cvar_1pct": 0.0,
                "win_rate": 0.0,
                "profit_loss_ratio": 0.0
            }
        
        # Debug: Print type and content of strategy_returns
        logger.debug(f"Strategy returns type: {type(strategy_returns)}")
        logger.debug(f"Strategy returns length: {len(strategy_returns) if hasattr(strategy_returns, '__len__') else 'N/A'}")
        
        # Ensure strategy_returns is in the correct format
        if not isinstance(strategy_returns, (pd.Series, list, tuple, np.ndarray)):
            logger.warning(f"Unexpected type for strategy_returns: {type(strategy_returns)}. Converting to Series.")
            if hasattr(strategy_returns, 'values'):
                # If it's a DataFrame or similar, try to get values
                strategy_returns = pd.Series(strategy_returns.values.flatten())
            else:
                # Convert to Series
                strategy_returns = pd.Series([strategy_returns] if np.isscalar(strategy_returns) else strategy_returns)
        
        # Calculate performance metrics
        try:
            metrics = calculate_performance_metrics(strategy_returns, risk_free_rate=config.RISK_FREE_RATE)
        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            # Return default metrics
            metrics = {
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "volatility": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
                "cvar_1pct": 0.0,
                "win_rate": 0.0,
                "profit_loss_ratio": 0.0
            }
        
        return metrics
        
    def _save_training_results(self):
        """Save training results to disk."""
        results_path = os.path.join(self.output_dir, "training_results.json")
        
        # Use the utility function to convert all Timestamps to strings
        serializable_results = self._convert_timestamps_to_strings(self.training_results)
        
        # Save to disk with custom serializer for handling special types
        try:
            with open(results_path, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            logger.info(f"Saved training results to {results_path}")
        except Exception as e:
            logger.error(f"Error saving training results to {results_path}: {e}")
    
    def _save_testing_results(self):
        """Save testing results to disk."""
        results_path = os.path.join(self.output_dir, "testing_results.json")
        
        # Use the utility function to convert all Timestamps to strings
        serializable_results = self._convert_timestamps_to_strings(self.testing_results)
        
        # Save to disk with custom serializer for handling special types
        try:
            with open(results_path, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            logger.info(f"Saved testing results to {results_path}")
        except Exception as e:
            logger.error(f"Error saving testing results to {results_path}: {e}")
        
    def visualize_results(self):
        """
        Create visualizations of the results using the evaluation visualization module.
        
        Returns:
            dict: Paths to generated visualizations
        """
        logger.info("Generating visualizations")
        
        # Create directory for visualizations
        viz_dir = os.path.join(self.output_dir, "visualizations")
        os.makedirs(viz_dir, exist_ok=True)
        
        visualization_paths = {}
        
        # Import visualization functions
        from evaluation.visualization import (
            plot_cumulative_returns, 
            plot_drawdowns, 
            plot_trading_positions, 
            plot_rolling_sharpe,
            plot_monthly_returns,
            create_performance_report
        )
        
        # Visualize training results if available
        if self.training_results:
            # Extract best episode based on Sharpe ratio
            best_episode = max(self.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])
            
            # Create returns dictionary for each episode
            episode_returns = {}
            for i, episode in enumerate(self.training_results):
                # Convert positions to DataFrame
                positions_df = {}
                for symbol, pos in episode["positions"].items():
                    if isinstance(pos, dict):
                        positions_df[symbol] = pd.Series(pos)
                    else:
                        positions_df[symbol] = pos
                positions_df = pd.DataFrame(positions_df)
                
                # Convert daily PnL to returns Series
                daily_returns = pd.Series(episode["daily_pnl"], name=f"Episode {i+1}") / 100
                episode_returns[f"Episode {i+1}"] = daily_returns
            
            # Plot cumulative returns
            cr_path = os.path.join(viz_dir, "training_cumulative_returns.png")
            fig = plot_cumulative_returns(
                episode_returns, 
                title="Training: Cumulative Returns Across Episodes",
                save_path=cr_path
            )
            visualization_paths["training_cumulative_returns"] = cr_path
            
            # Plot positions for best episode
            pos_path = os.path.join(viz_dir, "training_best_positions.png")
            positions_df = {}
            for symbol, pos in best_episode["positions"].items():
                if isinstance(pos, dict):
                    positions_df[symbol] = pd.Series(pos)
                else:
                    positions_df[symbol] = pos
            positions_df = pd.DataFrame(positions_df)
            
            fig = plot_trading_positions(
                positions_df,
                title=f"Training: Positions for Best Episode ({best_episode['id']})",
                save_path=pos_path
            )
            visualization_paths["training_best_positions"] = pos_path
            
            # Extract market data for the best episode
            market_data_best = {}
            for symbol in self.stock_ids:
                start_date = best_episode["start_date"]
                end_date = best_episode["end_date"]
                if symbol in self.market_data:
                    mask = (self.market_data[symbol].index >= start_date) & (self.market_data[symbol].index <= end_date)
                    market_data_best[symbol] = self.market_data[symbol][mask]["Close"]
            market_data_df = pd.DataFrame(market_data_best)
            
            # Create drawdowns plot
            dd_path = os.path.join(viz_dir, "training_best_drawdowns.png")
            daily_returns = pd.Series(best_episode["daily_pnl"]) / 100
            fig = plot_drawdowns(
                daily_returns,
                title=f"Training: Drawdowns for Best Episode ({best_episode['id']})",
                save_path=dd_path
            )
            visualization_paths["training_best_drawdowns"] = dd_path
            
            # Create rolling Sharpe ratio plot
            rs_path = os.path.join(viz_dir, "training_best_rolling_sharpe.png")
            fig = plot_rolling_sharpe(
                daily_returns,
                window=30,
                title=f"Training: 30-Day Rolling Sharpe Ratio for Best Episode ({best_episode['id']})",
                save_path=rs_path
            )
            visualization_paths["training_best_rolling_sharpe"] = rs_path
            
            # Create comprehensive performance report for best episode
            report_paths = create_performance_report(
                daily_returns,
                positions_df,
                market_data_df,
                output_dir=os.path.join(viz_dir, "training_best_report")
            )
            visualization_paths.update({f"training_best_{k}": v for k, v in report_paths.items()})
        
        # Visualize testing results if available
        if self.testing_results:
            # Convert positions to DataFrame
            positions_df = {}
            for symbol, pos in self.testing_results["positions"].items():
                if isinstance(pos, dict):
                    positions_df[symbol] = pd.Series(pos)
                else:
                    positions_df[symbol] = pos
            positions_df = pd.DataFrame(positions_df)
            
            # Convert daily PnL to returns Series
            daily_returns = pd.Series(self.testing_results["daily_pnl"], name="FINCON Strategy") / 100
            
            # Plot cumulative returns
            cr_path = os.path.join(viz_dir, "testing_cumulative_returns.png")
            fig = plot_cumulative_returns(
                {"FINCON Strategy": daily_returns},
                title="Testing: Cumulative Returns",
                save_path=cr_path
            )
            visualization_paths["testing_cumulative_returns"] = cr_path
            
            # Plot positions
            pos_path = os.path.join(viz_dir, "testing_positions.png")
            fig = plot_trading_positions(
                positions_df,
                title="Testing: Trading Positions",
                save_path=pos_path
            )
            visualization_paths["testing_positions"] = pos_path
            
            # Extract market data for testing period
            market_data_test = {}
            for symbol in self.stock_ids:
                start_date = self.testing_results["start_date"]
                end_date = self.testing_results["end_date"]
                if symbol in self.market_data:
                    mask = (self.market_data[symbol].index >= start_date) & (self.market_data[symbol].index <= end_date)
                    market_data_test[symbol] = self.market_data[symbol][mask]["Close"]
            market_data_df = pd.DataFrame(market_data_test)
            
            # Create drawdowns plot
            dd_path = os.path.join(viz_dir, "testing_drawdowns.png")
            fig = plot_drawdowns(
                daily_returns,
                title="Testing: Drawdowns",
                save_path=dd_path
            )
            visualization_paths["testing_drawdowns"] = dd_path
            
            # Create rolling Sharpe ratio plot
            rs_path = os.path.join(viz_dir, "testing_rolling_sharpe.png")
            fig = plot_rolling_sharpe(
                daily_returns,
                window=30,
                title="Testing: 30-Day Rolling Sharpe Ratio",
                save_path=rs_path
            )
            visualization_paths["testing_rolling_sharpe"] = rs_path
            
            # Create monthly returns plot if sufficient data
            if len(daily_returns) >= 60:  # Need at least 2 months of data
                mr_path = os.path.join(viz_dir, "testing_monthly_returns.png")
                try:
                    fig = plot_monthly_returns(
                        daily_returns,
                        title="Testing: Monthly Returns",
                        save_path=mr_path
                    )
                    visualization_paths["testing_monthly_returns"] = mr_path
                except Exception as e:
                    logger.warning(f"Could not create monthly returns plot: {str(e)}")
            
            # Create comprehensive performance report
            report_paths = create_performance_report(
                daily_returns,
                positions_df,
                market_data_df,
                output_dir=os.path.join(viz_dir, "testing_report")
            )
            visualization_paths.update({f"testing_{k}": v for k, v in report_paths.items()})
        
        logger.info(f"Generated {len(visualization_paths)} visualizations")
        return visualization_paths
    
    def run_full_pipeline(self):
        """
        Run the complete pipeline: training and testing.
        
        Returns:
            dict: Results from the pipeline
        """
        # Train the system (standard training)
        training_results = self.train()
        
        # Test the system
        testing_results = self.test()
        
        # Generate visualizations
        visualization_paths = self.visualize_results()
        
        # Generate summary report
        summary = {
            "timestamp": datetime.now().isoformat(),
            "task_type": config.TASK_TYPE,
            "target_symbols": self.stock_ids,
            "training_period": f"{self.start_date} to {self.end_date}",
            "testing_period": f"{self.start_date} to {self.end_date}",
            "training_episodes": len(self.training_results),
            "best_training_episode": {
                "id": max(self.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])["id"],
                "metrics": max(self.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])["metrics"]
            } if self.training_results else None,
            "testing_metrics": self.testing_results["metrics"] if self.testing_results else None,
            "visualization_paths": visualization_paths
        }
        
        # Save summary report
        summary_path = os.path.join(self.output_dir, "summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        logger.info(f"Saved summary report to {summary_path}")
        
        return {
            "training_results": training_results,
            "testing_results": testing_results,
            "visualizations": visualization_paths,
            "summary": summary
        }


def main():
    """Main function to run FINCON system."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="FINCON: LLM Multi-Agent System for Financial Decision Making")
    
    # Task configuration
    parser.add_argument("--task_type", type=str, default="single_stock_trading",
                       choices=["single_stock_trading", "portfolio_management"],
                       help="Type of financial decision-making task")
    parser.add_argument("--symbols", type=str, nargs="+", required=True,
                       help="Stock symbols to trade")
    
    # Date ranges
    parser.add_argument("--training_start", type=str, default=config.TRAINING_START_DATE,
                       help="Training start date (YYYY-MM-DD)")
    parser.add_argument("--training_end", type=str, default=config.TRAINING_END_DATE,
                       help="Training end date (YYYY-MM-DD)")
    parser.add_argument("--testing_start", type=str, default=config.TESTING_START_DATE,
                       help="Testing start date (YYYY-MM-DD)")
    parser.add_argument("--testing_end", type=str, default=config.TESTING_END_DATE,
                       help="Testing end date (YYYY-MM-DD)")
    
    # Training settings
    parser.add_argument("--max_episodes", type=int, default=config.MAX_EPISODES,
                       help="Maximum number of training episodes")
    
    # Cross-validation settings
    parser.add_argument("--use_cv", action="store_true",
                       help="Use cross-validation for training")
    parser.add_argument("--cv_splits", type=int, default=3,
                       help="Number of cross-validation splits")
    
    # Output settings
    parser.add_argument("--results_dir", type=str, default=config.RESULTS_DIR,
                       help="Directory to save results")
    
    # Parse arguments
    args = parser.parse_args()

    # Set task type and max episodes in config
    config.TASK_TYPE = args.task_type
    config.MAX_EPISODES = args.max_episodes
    
    # Initialize FINCON system with the correct parameter names
    fincon = FINCON(
        task_prompt=f"Analyze and trade {', '.join(args.symbols)} based on technical analysis and market sentiment",
        stock_ids=args.symbols,
        start_date=args.training_start,
        end_date=args.training_end,
        max_time_steps=config.MAX_TIME_STEPS,  # Use from config
        max_episode_steps=config.MAX_EPISODE_STEPS,  # Use from config
        output_dir=args.results_dir
    )
    
    # Run pipeline with or without cross-validation
    if args.use_cv:
        logger.info("Running with cross-validation")
        training_results = fincon.train(use_cross_validation=True, n_cv_splits=args.cv_splits)
    else:
        logger.info("Running standard training")
        training_results = fincon.train()
        
    # Test the system
    testing_results = fincon.test()
    
    # Generate visualizations
    visualization_paths = fincon.visualize_results()
    
    # Generate summary report
    summary = {
        "timestamp": datetime.now().isoformat(),
        "task_type": config.TASK_TYPE,
        "target_symbols": fincon.stock_ids,
        "training_period": f"{args.training_start} to {args.training_end}",
        "testing_period": f"{args.testing_start} to {args.testing_end}",
        "use_cross_validation": args.use_cv,
        "cv_splits": args.cv_splits if args.use_cv else None,
        "training_episodes": len(fincon.training_results),
        "best_training_episode": {
            "id": max(fincon.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])["id"],
            "metrics": max(fincon.training_results, key=lambda x: x["metrics"]["sharpe_ratio"])["metrics"]
        } if fincon.training_results else None,
        "testing_metrics": fincon.testing_results["metrics"] if fincon.testing_results else None,
        "visualization_paths": visualization_paths
    }
    
    # Save summary report
    summary_path = os.path.join(args.results_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
        
    logger.info(f"Saved summary report to {summary_path}")
    
    results = {
        "training_results": training_results,
        "testing_results": testing_results,
        "visualizations": visualization_paths,
        "summary": summary
    }
    
    # Log final results
    logger.info("=" * 50)
    logger.info("FINCON pipeline completed successfully")
    logger.info(f"Results saved to: {args.results_dir}")
    logger.info("=" * 50)
    if results["summary"]["best_training_episode"]:
        logger.info("Best Training Episode Metrics:")
        for metric, value in results["summary"]["best_training_episode"]["metrics"].items():
            logger.info(f"  {metric}: {value}")
    logger.info("=" * 50)
    if results["summary"]["testing_metrics"]:
        logger.info("Testing Metrics:")
        for metric, value in results["summary"]["testing_metrics"].items():
            logger.info(f"  {metric}: {value}")
    logger.info("=" * 50)
    
    return results

if __name__ == "__main__":
    main()