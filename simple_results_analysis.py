"""
Simple FINCON results analysis.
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
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("simple_results_analysis")

def load_and_display_results():
    """Load and display FINCON results."""
    print("="*70)
    print("SIMPLE FINCON RESULTS ANALYSIS")
    print("="*70)
    
    results_dir = "results"
    
    # Check if results directory exists
    if not os.path.exists(results_dir):
        print("Results directory does not exist")
        return
    
    # Load testing results
    testing_results_path = os.path.join(results_dir, "testing_results.json")
    if os.path.exists(testing_results_path):
        try:
            with open(testing_results_path, 'r') as f:
                testing_results = json.load(f)
            print("Testing Results Loaded Successfully")
            print(f"File: {testing_results_path}")
        except Exception as e:
            print(f"Error loading testing results: {e}")
            testing_results = {}
    else:
        print("Testing results file not found")
        testing_results = {}
    
    # Display key metrics
    if testing_results and "metrics" in testing_results:
        metrics = testing_results["metrics"]
        print("\nKEY PERFORMANCE METRICS:")
        print("-"*30)
        print(f"Cumulative Return: {metrics.get('cumulative_return', 'N/A'):.2f}%")
        print(f"Annualized Return: {metrics.get('annualized_return', 'N/A'):.2f}%")
        print(f"Volatility: {metrics.get('volatility', 'N/A'):.2f}%")
        print(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 'N/A'):.2f}")
        print(f"Max Drawdown: {metrics.get('max_drawdown', 'N/A'):.2f}%")
        print(f"CVaR (1%): {metrics.get('cvar_1pct', 'N/A'):.2f}%")
        print(f"Win Rate: {metrics.get('win_rate', 'N/A'):.2f}%")
        print(f"Profit/Loss Ratio: {metrics.get('profit_loss_ratio', 'N/A'):.2f}")
    
    # Display trading decisions
    if testing_results and "actions" in testing_results:
        actions = testing_results["actions"]
        print(f"\nTRADING ACTIONS ({len(actions)} decisions):")
        print("-"*30)
        
        # Count decisions
        buy_count = sum(1 for action in actions if "buy" in action.get("decision", "").lower())
        sell_count = sum(1 for action in actions if "sell" in action.get("decision", "").lower())
        hold_count = sum(1 for action in actions if "hold" in action.get("decision", "").lower())
        
        print(f"Buy Decisions: {buy_count}")
        print(f"Sell Decisions: {sell_count}")
        print(f"Hold Decisions: {hold_count}")
        
        # Show sample decisions
        print("\nSample Decisions:")
        for i, action in enumerate(actions[:5]):
            print(f"  {i+1}. {action.get('decision', 'N/A')} with position size {action.get('position_size', 'N/A')}")
    
    # Display portfolio information
    if testing_results and "portfolio_values" in testing_results:
        portfolio_values = testing_results["portfolio_values"]
        print(f"\nPORTFOLIO VALUES ({len(portfolio_values)} values):")
        print("-"*30)
        if portfolio_values:
            print(f"Initial Value: ${portfolio_values[0]:,.2f}")
            print(f"Final Value: ${portfolio_values[-1]:,.2f}")
            print(f"Change: {((portfolio_values[-1] / portfolio_values[0]) - 1) * 100:.2f}%")
    
    # Display risk alerts
    if testing_results and "risk_alerts" in testing_results:
        risk_alerts = testing_results["risk_alerts"]
        print(f"\nRISK ALERTS ({len(risk_alerts)} alerts):")
        print("-"*30)
        
        # Count alerts by severity
        high_alerts = sum(1 for alert in risk_alerts if "high" in alert.get("level", "").lower())
        medium_alerts = sum(1 for alert in risk_alerts if "medium" in alert.get("level", "").lower())
        low_alerts = sum(1 for alert in risk_alerts if "low" in alert.get("level", "").lower())
        
        print(f"High Severity: {high_alerts}")
        print(f"Medium Severity: {medium_alerts}")
        print(f"Low Severity: {low_alerts}")
        
        # Show sample alerts
        print("\nSample Risk Alerts:")
        for i, alert in enumerate(risk_alerts[:3]):
            print(f"  {i+1}. Level: {alert.get('level', 'N/A')}, Date: {alert.get('date', 'N/A')}")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)

def main():
    """Main function."""
    print("Running simple FINCON results analysis...")
    load_and_display_results()

if __name__ == "__main__":
    main()