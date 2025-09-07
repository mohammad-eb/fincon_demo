"""
Configuration file for FINCON system.
Contains parameters for training, testing, LLM settings, and agent configuration.
"""

import os
from datetime import datetime
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch

# General settings
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Task type
TASK_TYPE = "single_stock_trading"  # Default task type

# Training and testing periods
TRAINING_START_DATE = "2022-01-03"
TRAINING_END_DATE = "2022-10-04"
TESTING_START_DATE = "2022-10-05"
TESTING_END_DATE = "2023-06-10"

# LLM settings
LLM_MODEL = "openhermes"  # Using local OpenHermes model via Ollama
LLM_TEMPERATURE = 0.3
LLM_BELIEF_TEMPERATURE = 0.0  # For consistent belief generation
LLM_MAX_TOKENS = 1024
LLM_API_KEY = None  # Not needed for local Ollama models

# Memory settings
MAX_MEMORY_EVENTS = 5  # Number of top memory events retrieved for each agent
MEMORY_DECAY_RATES = {
    "news_analyst": 0.9,     # Daily decay rate for news (fast decay)
    "filing_analyst": 0.99,  # Decay rate for SEC filings (slow decay)
    "ecc_analyst": 0.97,     # Decay rate for earnings calls (medium decay)
    "data_analyst": 0.95,    # Decay rate for market data (medium-fast decay)
}

# Risk control settings
CVAR_CONFIDENCE_LEVEL = 0.01  # Bottom 1% of daily PnLs
CVAR_THRESHOLD_DECLINE = 0.05  # 5% decline in CVaR triggers risk alert

# Portfolio management settings
MAX_PORTFOLIO_SIZE = 10
PORTFOLIO_REBALANCE_FREQUENCY = "daily"

# Stocks for testing
SINGLE_STOCKS = [
    "TSLA", "AMZN", "NIO", "MSFT", 
    "AAPL", "GOOG", "NFLX", "COIN"
]

# Portfolios for testing
PORTFOLIOS = {
    "Portfolio1": ["TSLA", "MSFT", "PFE"],
    "Portfolio2": ["AMZN", "GM", "LLY"]
}

# Training settings
MAX_EPISODES = 4
INITIAL_INVESTMENT = 1000000  # $1M initial investment

# Evaluation metrics settings
RISK_FREE_RATE = 0.01  # 1% risk-free rate for Sharpe Ratio calculation

# File paths for data sources
STOCK_DATA_PATH = os.path.join(DATA_DIR, "stock_data")
NEWS_DATA_PATH = os.path.join(DATA_DIR, "news_data")
FILINGS_PATH = os.path.join(DATA_DIR, "filings")
ECC_AUDIO_PATH = os.path.join(DATA_DIR, "ecc_audio")

# Create necessary directories
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(STOCK_DATA_PATH, exist_ok=True)
os.makedirs(NEWS_DATA_PATH, exist_ok=True)
os.makedirs(FILINGS_PATH, exist_ok=True)
os.makedirs(ECC_AUDIO_PATH, exist_ok=True)

# Ollama configuration
OLLAMA_MODEL = "openhermes"  # Default Ollama model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CUDA settings
if torch.cuda.is_available():
    print(f"CUDA is available. Using device: {torch.cuda.get_device_name(0)}")
    CUDA_DEVICE = torch.device("cuda")
    TORCH_DTYPE = torch.float16  # Use float16 for better performance on GPU
else:
    print("CUDA is not available. Using CPU.")
    CUDA_DEVICE = torch.device("cpu")
    TORCH_DTYPE = torch.float32  # Use float32 for CPU

# Initialize Ollama client (no model loading needed)
print("Using Ollama with local OpenHermes model")
model = None  # No model object needed for Ollama
tokenizer = None  # No tokenizer needed for Ollama

# Other configurations
MAX_TIME_STEPS = 252  # Trading days in a year
MAX_EPISODE_STEPS = 21  # Trading days in a month

# Risk control parameters
CVAR_ALPHA = 0.95
RISK_THRESHOLD = 0.02

# Initial investment amount
INITIAL_CAPITAL = 1000000  # $1M USD