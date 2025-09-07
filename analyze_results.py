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

def load_and_analyze_results():
    """Load and analyze FINCON system results."""
    print("="*80)
    print("FINCON SYSTEM RESULTS ANALYSIS")
    print("="*80)
    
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
    
    if not testing_results:
        print("No results to analyze")
        return
    
    # Display key metrics
    if "metrics" in testing_results:
        metrics = testing_results["metrics"]
        print("\nKEY PERFORMANCE METRICS:")
        print("-"*40)
        print(f"Cumulative Return: {metrics.get('cumulative_return', 0):.2f}%")
        print(f"Annualized Return: {metrics.get('annualized_return', 0):.2f}%")
        print(f"Volatility: {metrics.get('volatility', 0):.2f}%")
        print(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"Max Drawdown: {metrics.get('max_drawdown', 0):.2f}%")
        print(f"CVaR (1%): {metrics.get('cvar_1pct', 0):.2f}%")
        print(f"Win Rate: {metrics.get('win_rate', 0):.2f}%")
        print(f"Profit/Loss Ratio: {metrics.get('profit_loss_ratio', 0):.2f}")
    
    # Analyze trading decisions
    if "actions" in testing_results:
        actions = testing_results["actions"]
        print(f"\nTRADING ACTIONS ({len(actions)} decisions):")
        print("-"*40)
        
        # Count decisions
        buy_count = 0
        sell_count = 0
        hold_count = 0
        
        for action in actions:
            decision_data = action.get("decision", {})
            if isinstance(decision_data, dict):
                decision = decision_data.get("decision", "")
            else:
                decision = decision_data
            
            if "buy" in decision.lower():
                buy_count += 1
            elif "sell" in decision.lower():
                sell_count += 1
            elif "hold" in decision.lower():
                hold_count += 1
        
        total_decisions = buy_count + sell_count + hold_count
        if total_decisions > 0:
            print(f"Buy Decisions: {buy_count} ({buy_count/total_decisions*100:.1f}%)")
            print(f"Sell Decisions: {sell_count} ({sell_count/total_decisions*100:.1f}%)")
            print(f"Hold Decisions: {hold_count} ({hold_count/total_decisions*100:.1f}%)")
        
        # Show sample decisions
        print("\nSample Decisions:")
        for i, action in enumerate(actions[:10]):
            decision_data = action.get("decision", {})
            if isinstance(decision_data, dict):
                decision = decision_data.get("decision", "N/A")
                position_size = decision_data.get("position_size", "N/A")
            else:
                decision = decision_data
                position_size = "N/A"
            timestamp = action.get("timestamp", "N/A")
            print(f"  {i+1:2d}. {timestamp} - {decision} (Position: {position_size})")
    
    # Analyze risk alerts
    if "risk_alerts" in testing_results:
        risk_alerts = testing_results["risk_alerts"]
        print(f"\nRISK ALERTS ({len(risk_alerts)} alerts):")
        print("-"*40)
        
        # Count alerts by severity
        high_alerts = sum(1 for alert in risk_alerts if "high" in alert.get("level", "").lower())
        medium_alerts = sum(1 for alert in risk_alerts if "medium" in alert.get("level", "").lower())
        low_alerts = sum(1 for alert in risk_alerts if "low" in alert.get("level", "").lower())
        
        print(f"High Severity: {high_alerts}")
        print(f"Medium Severity: {medium_alerts}")
        print(f"Low Severity: {low_alerts}")
        
        # Show sample alerts
        print("\nSample Risk Alerts:")
        for i, alert in enumerate(risk_alerts[:5]):
            level = alert.get("level", "N/A")
            description = alert.get("description", "N/A")
            print(f"  {i+1}. Level: {level} - {description}")
    
    # Analyze portfolio positions
    if "positions" in testing_results:
        positions = testing_results["positions"]
        print(f"\nPORTFOLIO POSITIONS:")
        print("-"*40)
        
        for symbol, symbol_positions in positions.items():
            print(f"\n{symbol}:")
            # Get non-zero positions
            non_zero_positions = {date: pos for date, pos in symbol_positions.items() if pos != 0}
            if non_zero_positions:
                print(f"  Total position changes: {len(non_zero_positions)}")
                # Show last few positions
                sorted_positions = sorted(non_zero_positions.items(), key=lambda x: x[0])
                for date, pos in sorted_positions[-5:]:
                    print(f"    {date}: {pos}")
            else:
                print("  No positions held")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)

def main():
    """Main function."""
    print("Analyzing FINCON system results...")
    load_and_analyze_results()

if __name__ == "__main__":
    main()