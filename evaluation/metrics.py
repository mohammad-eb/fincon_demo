"""
Evaluation metrics for FINCON system.
Implements metrics for evaluating trading performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

def calculate_cumulative_return(daily_returns):
    """
    Calculate cumulative return from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        
    Returns:
        pd.Series: Cumulative returns
    """
    # Handle empty series
    if len(daily_returns) == 0:
        return pd.Series([0.0])
    
    # Ensure daily_returns is a Series
    if not isinstance(daily_returns, pd.Series):
        try:
            daily_returns = pd.Series(daily_returns)
        except:
            return pd.Series([0.0])
    
    # Convert to numeric and drop NaNs
    daily_returns = pd.to_numeric(daily_returns, errors='coerce').dropna()
    
    # Handle case where all values are NaN
    if len(daily_returns) == 0:
        return pd.Series([0.0])
    
    try:
        return (1 + daily_returns).cumprod() - 1
    except:
        return pd.Series([0.0])

def calculate_annualized_return(daily_returns):
    """
    Calculate annualized return from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        
    Returns:
        float: Annualized return
    """
    # Calculate total return
    total_return = (1 + daily_returns).prod() - 1
    
    # Annualize based on number of trading days
    num_days = len(daily_returns)
    annualized_return = (1 + total_return) ** (252 / num_days) - 1
    
    return annualized_return

def calculate_volatility(daily_returns, annualized=True):
    """
    Calculate volatility from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        annualized (bool): Whether to annualize volatility
        
    Returns:
        float: Volatility
    """
    volatility = daily_returns.std()
    
    if annualized:
        volatility *= np.sqrt(252)
        
    return volatility

def calculate_sharpe_ratio(daily_returns, risk_free_rate=0.01):
    """
    Calculate Sharpe ratio from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        risk_free_rate (float): Annualized risk-free rate
        
    Returns:
        float: Sharpe ratio
    """
    # Convert annual risk-free rate to daily
    daily_risk_free = (1 + risk_free_rate) ** (1 / 252) - 1
    
    # Calculate excess returns
    excess_returns = daily_returns - daily_risk_free
    
    # Calculate Sharpe ratio
    mean_excess_return = excess_returns.mean()
    std_excess_return = excess_returns.std()
    
    # Handle case where std_excess_return might be a Series or scalar
    if hasattr(std_excess_return, 'all'):
        # It's a Series, check if all values are zero
        if (std_excess_return == 0).all():
            return 0.0
    else:
        # It's a scalar
        if std_excess_return == 0:
            return 0.0
        
    sharpe_ratio = mean_excess_return / std_excess_return * np.sqrt(252)
    
    return sharpe_ratio

def calculate_max_drawdown(daily_returns):
    """
    Calculate maximum drawdown from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        
    Returns:
        float: Maximum drawdown as percentage
    """
    # Calculate cumulative returns
    cumulative_returns = (1 + daily_returns).cumprod()
    
    # Calculate running maximum
    running_max = cumulative_returns.cummax()
    
    # Calculate drawdown
    drawdown = (cumulative_returns / running_max - 1) * 100
    
    # Get maximum drawdown
    max_drawdown = drawdown.min()
    
    return max_drawdown

def calculate_cvar(daily_returns, confidence_level=0.01):
    """
    Calculate Conditional Value at Risk (CVaR) from daily returns.
    
    Args:
        daily_returns (pd.Series): Daily returns
        confidence_level (float): Confidence level
        
    Returns:
        float: CVaR value
    """
    # Handle empty data
    if len(daily_returns) == 0:
        return 0.0
    
    # Convert to numeric values, coercing errors to NaN
    try:
        numeric_returns = pd.to_numeric(daily_returns, errors='coerce')
    except (TypeError, ValueError):
        return 0.0
    
    # Remove NaN values
    numeric_returns = numeric_returns.dropna()
    
    # Return 0.0 if no valid numeric values remain
    if len(numeric_returns) == 0:
        return 0.0
    
    # Sort returns in ascending order
    sorted_returns = sorted(numeric_returns)
    
    # Calculate the index for VaR
    var_index = int(len(sorted_returns) * confidence_level)
    
    # Ensure at least one value
    var_index = max(1, var_index)
    
    # Ensure index is not larger than array length
    var_index = min(var_index, len(sorted_returns))
    
    # Calculate CVaR as the average of the worst var_index values
    cvar = np.mean(sorted_returns[:var_index])
    
    return cvar

def calculate_win_rate(daily_returns):
    """
    Calculate win rate (percentage of positive returns).
    
    Args:
        daily_returns (pd.Series): Daily returns
        
    Returns:
        float: Win rate as percentage
    """
    positive_days = (daily_returns > 0).sum()
    total_days = len(daily_returns)
    
    if total_days == 0:
        return 0.0
        
    win_rate = positive_days / total_days * 100
    
    return win_rate

def calculate_profit_loss_ratio(daily_returns):
    """
    Calculate profit/loss ratio.
    
    Args:
        daily_returns (pd.Series): Daily returns
        
    Returns:
        float: Profit/loss ratio
    """
    # Separate positive and negative returns
    positive_returns = daily_returns[daily_returns > 0]
    negative_returns = daily_returns[daily_returns < 0]
    
    # Calculate average profit and loss
    avg_profit = positive_returns.mean() if len(positive_returns) > 0 else 0
    avg_loss = abs(negative_returns.mean()) if len(negative_returns) > 0 else 1
    
    # Calculate profit/loss ratio
    if avg_loss == 0:
        return float('inf')
        
    profit_loss_ratio = avg_profit / avg_loss
    
    return profit_loss_ratio

def calculate_performance_metrics(daily_returns, risk_free_rate=0.01):
    """
    Calculate comprehensive performance metrics.
    
    Args:
        daily_returns (pd.Series, list, tuple, or 1-d array): Daily returns
        risk_free_rate (float): Annualized risk-free rate
        
    Returns:
        dict: Performance metrics
    """
    # Handle empty data
    if daily_returns is None or (hasattr(daily_returns, '__len__') and len(daily_returns) == 0):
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
    
    # Convert to pandas Series if not already
    try:
        if isinstance(daily_returns, pd.Series):
            # Already a Series, convert to numeric
            numeric_returns = pd.to_numeric(daily_returns, errors='coerce')
        elif isinstance(daily_returns, pd.DataFrame):
            # If it's a DataFrame, flatten it first
            if daily_returns.shape[1] == 1:
                # Single column DataFrame
                numeric_returns = pd.to_numeric(daily_returns.iloc[:, 0], errors='coerce')
            else:
                # Multiple columns, take the mean
                numeric_returns = pd.to_numeric(daily_returns.mean(axis=1), errors='coerce')
        elif isinstance(daily_returns, np.ndarray):
            # If it's a numpy array, ensure it's 1D
            if daily_returns.ndim > 1:
                if daily_returns.shape[1] == 1:
                    # Flatten column vector
                    daily_returns = daily_returns.flatten()
                else:
                    # Take mean across columns
                    daily_returns = np.mean(daily_returns, axis=1)
            # Convert to Series
            numeric_returns = pd.to_numeric(pd.Series(daily_returns), errors='coerce')
        elif isinstance(daily_returns, (list, tuple)):
            # Convert list/tuple to Series
            numeric_returns = pd.to_numeric(pd.Series(daily_returns), errors='coerce')
        elif np.isscalar(daily_returns):
            # Convert scalar to Series with one element
            numeric_returns = pd.Series([float(daily_returns)])
        else:
            # Try to convert whatever it is to a Series
            numeric_returns = pd.to_numeric(pd.Series([daily_returns]), errors='coerce')
    except (TypeError, ValueError, AttributeError) as e:
        logger.warning(f"Could not convert daily_returns to numeric Series: {e}")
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
    
    # Remove NaN values
    numeric_returns = numeric_returns.dropna()
    
    # Return default metrics if no valid numeric values remain
    if len(numeric_returns) == 0:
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
    
    try:
        metrics = {
            "cumulative_return": calculate_cumulative_return(numeric_returns).iloc[-1] * 100,
            "annualized_return": calculate_annualized_return(numeric_returns) * 100,
            "volatility": calculate_volatility(numeric_returns) * 100,
            "sharpe_ratio": calculate_sharpe_ratio(numeric_returns, risk_free_rate),
            "max_drawdown": calculate_max_drawdown(numeric_returns),
            "cvar_1pct": calculate_cvar(numeric_returns) * 100,
            "win_rate": calculate_win_rate(numeric_returns),
            "profit_loss_ratio": calculate_profit_loss_ratio(numeric_returns)
        }
    except Exception as e:
        logger.warning(f"Error calculating performance metrics: {e}")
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
    
    return metrics

def evaluate_trading_strategy(prices, positions):
    """
    Evaluate trading strategy performance.
    
    Args:
        prices (pd.DataFrame): Historical prices
        positions (pd.DataFrame): Trading positions
        
    Returns:
        dict: Performance evaluation
    """
    # Calculate daily returns
    daily_returns = calculate_strategy_returns(prices, positions)
    
    # Calculate performance metrics
    metrics = calculate_performance_metrics(daily_returns)
    
    # Calculate cumulative returns
    cumulative_returns = calculate_cumulative_return(daily_returns)
    
    return {
        "metrics": metrics,
        "daily_returns": daily_returns,
        "cumulative_returns": cumulative_returns
    }

def calculate_strategy_returns(prices, positions):
    """
    Calculate strategy returns based on prices and positions.
    
    Args:
        prices (pd.DataFrame): Historical prices
        positions (pd.DataFrame): Trading positions
        
    Returns:
        pd.Series: Strategy returns
    """
    # Handle empty data
    if prices.empty or positions.empty:
        return pd.Series(dtype=float)
    
    # Calculate price returns
    price_returns = prices.pct_change()
    
    # Align positions with next day's returns
    aligned_positions = positions.shift(1)
    
    # Calculate strategy returns (element-wise multiplication)
    strategy_returns = price_returns * aligned_positions
    
    # For multi-asset strategies, take the mean across assets
    if isinstance(strategy_returns, pd.DataFrame) and strategy_returns.shape[1] > 1:
        strategy_returns = strategy_returns.mean(axis=1)
    
    # Drop NaNs
    strategy_returns = strategy_returns.dropna()
    
    # Ensure it's a 1D Series
    if isinstance(strategy_returns, pd.DataFrame):
        # If it's still a DataFrame, flatten it
        if strategy_returns.shape[1] == 1:
            # Single column DataFrame, extract the column as Series
            strategy_returns = strategy_returns.iloc[:, 0]
        else:
            # Multiple columns, take the mean
            strategy_returns = strategy_returns.mean(axis=1)
    elif isinstance(strategy_returns, np.ndarray):
        # If it's a numpy array, ensure it's 1D
        if strategy_returns.ndim > 1:
            if strategy_returns.shape[1] == 1:
                # Flatten column vector
                strategy_returns = strategy_returns.flatten()
            else:
                # Take mean across columns
                strategy_returns = np.mean(strategy_returns, axis=1)
        # Convert to Series
        strategy_returns = pd.Series(strategy_returns)
    elif not isinstance(strategy_returns, pd.Series):
        # Convert to Series if it's not already
        strategy_returns = pd.Series(strategy_returns if not np.isscalar(strategy_returns) else [strategy_returns])
    
    # Ensure it's a proper 1D Series
    if isinstance(strategy_returns, pd.Series):
        return strategy_returns
    else:
        # Last resort: try to convert whatever it is to a 1D Series
        try:
            return pd.Series(np.array(strategy_returns).flatten())
        except:
            return pd.Series(dtype=float)

def compare_strategies(strategy_returns_dict, benchmark_returns=None, risk_free_rate=0.01):
    """
    Compare multiple trading strategies.
    
    Args:
        strategy_returns_dict (dict): Dictionary of strategy returns
        benchmark_returns (pd.Series, optional): Benchmark returns
        risk_free_rate (float): Annualized risk-free rate
        
    Returns:
        pd.DataFrame: Comparison of strategies
    """
    # Initialize results dictionary
    results = {}
    
    # Calculate metrics for each strategy
    for name, returns in strategy_returns_dict.items():
        metrics = calculate_performance_metrics(returns, risk_free_rate)
        results[name] = metrics
    
    # Add benchmark if provided
    if benchmark_returns is not None:
        benchmark_metrics = calculate_performance_metrics(benchmark_returns, risk_free_rate)
        results["Benchmark"] = benchmark_metrics
    
    # Convert to DataFrame
    comparison_df = pd.DataFrame(results).T
    
    return comparison_df