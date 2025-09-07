"""
Cross-validation utilities for FINCON system.
Implements walk-forward analysis and other validation techniques.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger("cross_validation")

class WalkForwardCV:
    """
    Walk-forward cross-validation for financial time series data.
    
    Implements a walk-forward analysis approach that respects the temporal
    nature of financial data by training on historical data and testing
    on future data.
    """
    
    def __init__(self, n_splits: int = 5, train_size: float = 0.6, test_size: float = 0.2):
        """
        Initialize walk-forward cross-validation.
        
        Args:
            n_splits (int): Number of splits for cross-validation
            train_size (float): Proportion of data to use for training (0-1)
            test_size (float): Proportion of data to use for testing (0-1)
        """
        self.n_splits = n_splits
        self.train_size = train_size
        self.test_size = test_size
        self.logger = logging.getLogger("walk_forward_cv")
        
    def split(self, start_date: str, end_date: str) -> List[Dict[str, str]]:
        """
        Generate train/test splits for walk-forward analysis.
        
        Args:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            List[Dict]: List of dictionaries containing train/test date ranges
        """
        # Convert string dates to datetime objects
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        # Calculate total days
        total_days = (end_dt - start_dt).days
        
        # Calculate window sizes
        train_days = int(total_days * self.train_size)
        test_days = int(total_days * self.test_size)
        gap_days = int((total_days - train_days - test_days) / (self.n_splits - 1)) if self.n_splits > 1 else 0
        
        splits = []
        
        for i in range(self.n_splits):
            # Calculate train period
            train_start = start_dt + timedelta(days=i * (train_days + gap_days))
            train_end = train_start + timedelta(days=train_days - 1)
            
            # Calculate test period
            test_start = train_end + timedelta(days=1)
            test_end = test_start + timedelta(days=test_days - 1)
            
            # Ensure we don't exceed the overall end date
            if test_end > end_dt:
                test_end = end_dt
                test_start = test_end - timedelta(days=test_days - 1)
                if test_start < train_end:
                    test_start = train_end + timedelta(days=1)
                    
            # Ensure we don't go before the overall start date
            if train_start < start_dt:
                train_start = start_dt
            if test_start < start_dt:
                test_start = start_dt
                
            # Check if we have valid date ranges
            if train_end <= train_start or test_end <= test_start:
                continue
                
            splits.append({
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d")
            })
            
        self.logger.info(f"Generated {len(splits)} walk-forward splits")
        return splits
        
    def validate_splits(self, splits: List[Dict[str, str]]) -> bool:
        """
        Validate that splits are properly ordered and non-overlapping.
        
        Args:
            splits (List[Dict]): List of train/test splits
            
        Returns:
            bool: True if splits are valid, False otherwise
        """
        for i, split in enumerate(splits):
            train_start = datetime.strptime(split["train_start"], "%Y-%m-%d")
            train_end = datetime.strptime(split["train_end"], "%Y-%m-%d")
            test_start = datetime.strptime(split["test_start"], "%Y-%m-%d")
            test_end = datetime.strptime(split["test_end"], "%Y-%m-%d")
            
            # Check that train period is valid
            if train_end <= train_start:
                self.logger.error(f"Invalid train period in split {i}")
                return False
                
            # Check that test period is valid
            if test_end <= test_start:
                self.logger.error(f"Invalid test period in split {i}")
                return False
                
            # Check that train period comes before test period
            if test_start <= train_start:
                self.logger.error(f"Train period must come before test period in split {i}")
                return False
                
            # Check that there's no overlap between train and test
            if test_start <= train_end:
                self.logger.error(f"No gap between train and test periods in split {i}")
                return False
                
            # Check that consecutive splits are properly ordered
            if i > 0:
                prev_split = splits[i-1]
                prev_test_end = datetime.strptime(prev_split["test_end"], "%Y-%m-%d")
                if train_start <= prev_test_end:
                    self.logger.warning(f"Overlapping or out-of-order splits detected in split {i}")
                    
        return True

def validate_data_quality(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, List[str]]:
    """
    Validate data quality and identify issues.
    
    Args:
        data_dict (Dict): Dictionary of data with symbol as key and DataFrame as value
        
    Returns:
        Dict: Dictionary of issues found for each symbol
    """
    issues = {}
    
    for symbol, df in data_dict.items():
        symbol_issues = []
        
        # Check for empty dataframes
        if df.empty:
            symbol_issues.append("Empty dataframe")
            issues[symbol] = symbol_issues
            continue
            
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            for col, count in missing_values.items():
                if count > 0:
                    percentage = (count / len(df)) * 100
                    symbol_issues.append(f"{col}: {count} missing values ({percentage:.2f}%)")
                    
        # Check for extreme outliers in price data
        if 'Close' in df.columns:
            # Calculate z-scores
            close_prices = df['Close'].dropna()
            if len(close_prices) > 0:
                z_scores = np.abs((close_prices - close_prices.mean()) / close_prices.std())
                outliers = z_scores[z_scores > 3]
                if len(outliers) > 0:
                    symbol_issues.append(f"Found {len(outliers)} extreme price outliers (z-score > 3)")
                    
        # Check for negative prices
        if 'Close' in df.columns:
            negative_prices = df[df['Close'] < 0]
            if len(negative_prices) > 0:
                symbol_issues.append(f"Found {len(negative_prices)} negative close prices")
                
        # Check for unrealistic price changes
        if 'Close' in df.columns:
            price_changes = df['Close'].pct_change().dropna()
            extreme_changes = price_changes[np.abs(price_changes) > 0.5]  # >50% change
            if len(extreme_changes) > 0:
                symbol_issues.append(f"Found {len(extreme_changes)} extreme price changes (>50%)")
                
        # Check for data gaps (missing dates)
        if not df.empty and isinstance(df.index, pd.DatetimeIndex):
            # Create expected date range (business days only)
            expected_dates = pd.bdate_range(start=df.index.min(), end=df.index.max())
            actual_dates = df.index.normalize()
            missing_dates = expected_dates.difference(actual_dates)
            if len(missing_dates) > 0:
                percentage = (len(missing_dates) / len(expected_dates)) * 100
                symbol_issues.append(f"Missing {len(missing_dates)} business days ({percentage:.2f}%)")
                
        issues[symbol] = symbol_issues
        
    return issues

def handle_missing_data(df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
    """
    Handle missing data in a DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame with potential missing values
        method (str): Method to handle missing data ('interpolate', 'forward_fill', 'backward_fill', 'drop')
        
    Returns:
        pd.DataFrame: DataFrame with missing values handled
    """
    df_clean = df.copy()
    
    if method == 'interpolate':
        # Interpolate missing values
        df_clean = df_clean.interpolate(method='linear')
    elif method == 'forward_fill':
        # Forward fill missing values
        df_clean = df_clean.fillna(method='ffill')
    elif method == 'backward_fill':
        # Backward fill missing values
        df_clean = df_clean.fillna(method='bfill')
    elif method == 'drop':
        # Drop rows with missing values
        df_clean = df_clean.dropna()
        
    return df_clean

def create_data_validation_report(issues: Dict[str, List[str]]) -> str:
    """
    Create a data validation report.
    
    Args:
        issues (Dict): Dictionary of issues found for each symbol
        
    Returns:
        str: Formatted validation report
    """
    report = "DATA VALIDATION REPORT\n"
    report += "=" * 50 + "\n\n"
    
    total_issues = 0
    symbols_with_issues = 0
    
    for symbol, symbol_issues in issues.items():
        if symbol_issues:
            symbols_with_issues += 1
            report += f"{symbol}:\n"
            for issue in symbol_issues:
                report += f"  - {issue}\n"
                total_issues += 1
            report += "\n"
            
    report += f"Summary: {symbols_with_issues} symbols with issues, {total_issues} total issues found.\n"
    
    if total_issues == 0:
        report += "No data quality issues detected.\n"
        
    return report