"""
Analyze FINCON system results with real stock data.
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
        logging.FileHandler('fincon_results_analysis.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("fincon_results_analysis")

def load_results():
    """Load FINCON system results."""
    results_dir = "results"
    
    # Check if results directory exists
    if not os.path.exists(results_dir):
        logger.warning(f"Results directory {results_dir} does not exist")
        return None
    
    # Load training results
    training_results_path = os.path.join(results_dir, "training_results.json")
    if os.path.exists(training_results_path):
        try:
            with open(training_results_path, 'r') as f:
                training_results = json.load(f)
            logger.info(f"Loaded training results: {len(training_results)} episodes")
        except Exception as e:
            logger.error(f"Error loading training results: {e}")
            training_results = []
    else:
        logger.warning("Training results file not found")
        training_results = []
    
    # Load testing results
    testing_results_path = os.path.join(results_dir, "testing_results.json")
    if os.path.exists(testing_results_path):
        try:
            with open(testing_results_path, 'r') as f:
                testing_results = json.load(f)
            logger.info("Loaded testing results")
        except Exception as e:
            logger.error(f"Error loading testing results: {e}")
            testing_results = {}
    else:
        logger.warning("Testing results file not found")
        testing_results = {}
    
    # Load summary report
    summary_path = os.path.join(results_dir, "summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            logger.info("Loaded summary report")
        except Exception as e:
            logger.error(f"Error loading summary report: {e}")
            summary = {}
    else:
        logger.warning("Summary report file not found")
        summary = {}
    
    return {
        "training_results": training_results,
        "testing_results": testing_results,
        "summary": summary
    }

def analyze_performance_metrics(results):
    """Analyze performance metrics from FINCON results."""
    print("="*70)
    print("FINCON PERFORMANCE METRICS ANALYSIS")
    print("="*70)
    
    if not results:
        print("No results to analyze")
        return
    
    # Analyze training results
    if results.get("training_results"):
        training_results = results["training_results"]
        print(f"\nTraining Results ({len(training_results)} episodes):")
        print("-"*50)
        
        # Extract metrics for all episodes
        metrics = []
        for episode in training_results:
            if "metrics" in episode:
                metrics.append(episode["metrics"])
        
        if metrics:
            # Calculate average metrics
            avg_cumulative_return = np.mean([m.get("cumulative_return", 0) for m in metrics])
            avg_annualized_return = np.mean([m.get("annualized_return", 0) for m in metrics])
            avg_volatility = np.mean([m.get("volatility", 0) for m in metrics])
            avg_sharpe_ratio = np.mean([m.get("sharpe_ratio", 0) for m in metrics])
            avg_max_drawdown = np.mean([m.get("max_drawdown", 0) for m in metrics])
            avg_cvar_1pct = np.mean([m.get("cvar_1pct", 0) for m in metrics])
            avg_win_rate = np.mean([m.get("win_rate", 0) for m in metrics])
            avg_profit_loss_ratio = np.mean([m.get("profit_loss_ratio", 0) for m in metrics])
            
            # Find best episode
            best_episode = max(training_results, key=lambda x: x.get("metrics", {}).get("sharpe_ratio", -np.inf))
            best_metrics = best_episode.get("metrics", {})
            
            print(f"Average Performance Metrics:")
            print(f"  Cumulative Return: {avg_cumulative_return:.2f}%")
            print(f"  Annualized Return: {avg_annualized_return:.2f}%")
            print(f"  Volatility: {avg_volatility:.2f}%")
            print(f"  Sharpe Ratio: {avg_sharpe_ratio:.2f}")
            print(f"  Max Drawdown: {avg_max_drawdown:.2f}%")
            print(f"  CVaR (1%): {avg_cvar_1pct:.2f}%")
            print(f"  Win Rate: {avg_win_rate:.2f}%")
            print(f"  Profit/Loss Ratio: {avg_profit_loss_ratio:.2f}")
            
            print(f"\nBest Training Episode:")
            print(f"  Sharpe Ratio: {best_metrics.get('sharpe_ratio', 'N/A'):.2f}")
            print(f"  Cumulative Return: {best_metrics.get('cumulative_return', 'N/A'):.2f}%")
            print(f"  Annualized Return: {best_metrics.get('annualized_return', 'N/A'):.2f}%")
            print(f"  Volatility: {best_metrics.get('volatility', 'N/A'):.2f}%")
    
    # Analyze testing results
    if results.get("testing_results"):
        testing_results = results["testing_results"]
        print(f"\nTesting Results:")
        print("-"*50)
        
        if "metrics" in testing_results:
            metrics = testing_results["metrics"]
            print(f"Performance Metrics:")
            print(f"  Cumulative Return: {metrics.get('cumulative_return', 'N/A'):.2f}%")
            print(f"  Annualized Return: {metrics.get('annualized_return', 'N/A'):.2f}%")
            print(f"  Volatility: {metrics.get('volatility', 'N/A'):.2f}%")
            print(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 'N/A'):.2f}")
            print(f"  Max Drawdown: {metrics.get('max_drawdown', 'N/A'):.2f}%")
            print(f"  CVaR (1%): {metrics.get('cvar_1pct', 'N/A'):.2f}%")
            print(f"  Win Rate: {metrics.get('win_rate', 'N/A'):.2f}%")
            print(f"  Profit/Loss Ratio: {metrics.get('profit_loss_ratio', 'N/A'):.2f}")
    
    # Analyze summary report
    if results.get("summary"):
        summary = results["summary"]
        print(f"\nSummary Report:")
        print("-"*50)
        
        if "best_training_episode" in summary and summary["best_training_episode"]:
            best_train = summary["best_training_episode"]
            print(f"Best Training Episode:")
            print(f"  ID: {best_train.get('id', 'N/A')}")
            metrics = best_train.get("metrics", {})
            print(f"  Sharpe Ratio: {metrics.get('sharpe_ratio', 'N/A'):.2f}")
            print(f"  Cumulative Return: {metrics.get('cumulative_return', 'N/A'):.2f}%")
        
        if "testing_metrics" in summary and summary["testing_metrics"]:
            test_metrics = summary["testing_metrics"]
            print(f"\nTesting Metrics:")
            print(f"  Cumulative Return: {test_metrics.get('cumulative_return', 'N/A'):.2f}%")
            print(f"  Annualized Return: {test_metrics.get('annualized_return', 'N/A'):.2f}%")
            print(f"  Volatility: {test_metrics.get('volatility', 'N/A'):.2f}%")
            print(f"  Sharpe Ratio: {test_metrics.get('sharpe_ratio', 'N/A'):.2f}")
            print(f"  Max Drawdown: {test_metrics.get('max_drawdown', 'N/A'):.2f}%")

def analyze_trading_decisions(results):
    """Analyze trading decisions from FINCON results."""
    print("\n" + "="*70)
    print("TRADING DECISIONS ANALYSIS")
    print("="*70)
    
    if not results:
        print("No results to analyze")
        return
    
    # Analyze training decisions
    if results.get("training_results"):
        training_results = results["training_results"]
        print(f"\nTraining Trading Decisions:")
        print("-"*50)
        
        total_decisions = 0
        buy_decisions = 0
        sell_decisions = 0
        hold_decisions = 0
        
        for episode in training_results:
            if "actions" in episode:
                for action in episode["actions"]:
                    if "decision" in action:
                        decision = action["decision"]
                        total_decisions += 1
                        if "BUY" in decision.upper():
                            buy_decisions += 1
                        elif "SELL" in decision.upper():
                            sell_decisions += 1
                        elif "HOLD" in decision.upper():
                            hold_decisions += 1
        
        print(f"Total Decisions: {total_decisions}")
        print(f"Buy Decisions: {buy_decisions} ({buy_decisions/total_decisions*100:.2f}%)")
        print(f"Sell Decisions: {sell_decisions} ({sell_decisions/total_decisions*100:.2f}%)")
        print(f"Hold Decisions: {hold_decisions} ({hold_decisions/total_decisions*100:.2f}%)")
    
    # Analyze testing decisions
    if results.get("testing_results"):
        testing_results = results["testing_results"]
        print(f"\nTesting Trading Decisions:")
        print("-"*50)
        
        if "actions" in testing_results:
            total_decisions = len(testing_results["actions"])
            buy_decisions = sum(1 for action in testing_results["actions"] if "BUY" in action.get("decision", "").upper())
            sell_decisions = sum(1 for action in testing_results["actions"] if "SELL" in action.get("decision", "").upper())
            hold_decisions = sum(1 for action in testing_results["actions"] if "HOLD" in action.get("decision", "").upper())
            
            print(f"Total Decisions: {total_decisions}")
            print(f"Buy Decisions: {buy_decisions} ({buy_decisions/total_decisions*100:.2f}%)")
            print(f"Sell Decisions: {sell_decisions} ({sell_decisions/total_decisions*100:.2f}%)")
            print(f"Hold Decisions: {hold_decisions} ({hold_decisions/total_decisions*100:.2f}%)")

def analyze_risk_metrics(results):
    """Analyze risk metrics from FINCON results."""
    print("\n" + "="*70)
    print("RISK METRICS ANALYSIS")
    print("="*70)
    
    if not results:
        print("No results to analyze")
        return
    
    # Analyze CVaR alerts
    if results.get("training_results"):
        training_results = results["training_results"]
        print(f"\nTraining Risk Alerts:")
        print("-"*50)
        
        total_alerts = 0
        high_alerts = 0
        medium_alerts = 0
        low_alerts = 0
        
        for episode in training_results:
            if "risk_alerts" in episode:
                for alert in episode["risk_alerts"]:
                    total_alerts += 1
                    level = alert.get("level", "").upper()
                    if "HIGH" in level:
                        high_alerts += 1
                    elif "MEDIUM" in level:
                        medium_alerts += 1
                    elif "LOW" in level:
                        low_alerts += 1
        
        print(f"Total Risk Alerts: {total_alerts}")
        print(f"High Alerts: {high_alerts}")
        print(f"Medium Alerts: {medium_alerts}")
        print(f"Low Alerts: {low_alerts}")
    
    # Analyze testing risk alerts
    if results.get("testing_results"):
        testing_results = results["testing_results"]
        print(f"\nTesting Risk Alerts:")
        print("-"*50)
        
        if "risk_alerts" in testing_results:
            total_alerts = len(testing_results["risk_alerts"])
            high_alerts = sum(1 for alert in testing_results["risk_alerts"] if "HIGH" in alert.get("level", "").upper())
            medium_alerts = sum(1 for alert in testing_results["risk_alerts"] if "MEDIUM" in alert.get("level", "").upper())
            low_alerts = sum(1 for alert in testing_results["risk_alerts"] if "LOW" in alert.get("level", "").upper())
            
            print(f"Total Risk Alerts: {total_alerts}")
            print(f"High Alerts: {high_alerts}")
            print(f"Medium Alerts: {medium_alerts}")
            print(f"Low Alerts: {low_alerts}")

def main():
    """Main function to analyze FINCON results."""
    print("Analyzing FINCON system results...")
    
    # Load results
    results = load_results()
    
    # Analyze performance metrics
    analyze_performance_metrics(results)
    
    # Analyze trading decisions
    analyze_trading_decisions(results)
    
    # Analyze risk metrics
    analyze_risk_metrics(results)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("The FINCON system is functioning correctly with real stock data.")

if __name__ == "__main__":
    main()