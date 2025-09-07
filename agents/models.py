"""
Pydantic models for structured agent outputs in FINCON system.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Union
from datetime import datetime

class NewsInsight(BaseModel):
    """Structured output for news analysis"""
    summary: str = Field(..., min_length=10, max_length=500, 
                        description="Concise summary of key points")
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, 
                                  description="Sentiment score between -1.0 and 1.0")
    key_entities: List[str] = Field(default_factory=list, 
                                   description="Important entities mentioned")
    market_impact: str = Field(..., description="Assessed market impact (low/medium/high)")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0,
                             description="Confidence in analysis")

class TechnicalIndicators(BaseModel):
    """Technical indicators for a stock"""
    symbol: str = Field(..., description="Stock symbol")
    sma20: Optional[float] = Field(None, description="20-day Simple Moving Average")
    sma50: Optional[float] = Field(None, description="50-day Simple Moving Average")
    sma200: Optional[float] = Field(None, description="200-day Simple Moving Average")
    rsi: Optional[float] = Field(None, ge=0, le=100, description="Relative Strength Index")
    macd: Optional[float] = Field(None, description="MACD value")
    macd_signal: Optional[float] = Field(None, description="MACD Signal value")
    momentum: Optional[float] = Field(None, description="Momentum indicator")
    volume: Optional[float] = Field(None, description="Trading volume")
    price_change_pct_1d: Optional[float] = Field(None, description="1-day price change %")

class TechnicalAnalysis(BaseModel):
    """Structured output for technical analysis"""
    symbol: str = Field(..., description="Stock symbol")
    trend: str = Field(..., description="Market trend assessment (UPWARD/DOWNWARD/SIDEWAYS/NEUTRAL)")
    strength: float = Field(..., ge=0.0, le=1.0, description="Trend strength")
    indicators: TechnicalIndicators = Field(..., description="Key technical indicators")
    volatility: float = Field(..., ge=0.0, description="Volatility measure")
    support_levels: List[float] = Field(default_factory=list, description="Support price levels")
    resistance_levels: List[float] = Field(default_factory=list, description="Resistance price levels")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in analysis")

class RiskMetrics(BaseModel):
    """Risk metrics for portfolio/stock"""
    volatility_daily: float = Field(..., ge=0.0, description="Daily volatility")
    volatility_annualized: float = Field(..., ge=0.0, description="Annualized volatility")
    var_95: float = Field(..., description="Value at Risk at 95% confidence")
    cvar_95: float = Field(..., description="Conditional Value at Risk at 95% confidence")
    max_drawdown: float = Field(..., description="Maximum drawdown")
    downside_risk: float = Field(..., ge=0.0, description="Downside risk")
    overall_assessment: str = Field(..., description="Overall risk level (LOW/MEDIUM/HIGH)")

class TradingRecommendation(BaseModel):
    """Structured output for trading decisions"""
    symbol: str = Field(..., description="Stock symbol")
    action: str = Field(..., description="Trading action (BUY/SELL/HOLD)")
    position_size: float = Field(..., ge=-1.0, le=1.0, description="Position size")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence level")
    reasoning: str = Field(..., min_length=20, description="Explanation for the decision")
    risk_level: str = Field(..., description="Risk assessment (LOW/MEDIUM/HIGH)")
    expected_return: Optional[float] = Field(None, description="Expected return")

class RiskAlert(BaseModel):
    """Structured output for risk alerts"""
    type: str = Field(..., description="Type of risk alert")
    severity: str = Field(..., description="Severity level (LOW/MEDIUM/HIGH)")
    description: str = Field(..., min_length=10, description="Detailed description")
    timestamp: datetime = Field(default_factory=datetime.now, description="Alert timestamp")
    affected_symbols: List[str] = Field(default_factory=list, description="Affected stock symbols")
    suggested_action: str = Field(..., description="Suggested risk mitigation action")

class MarketInsights(BaseModel):
    """Combined market insights from multiple analysis sources"""
    timestamp: datetime = Field(default_factory=datetime.now, description="Analysis timestamp")
    symbols: List[str] = Field(..., description="Analyzed stock symbols")
    news_insights: Optional[NewsInsight] = Field(None, description="News analysis")
    technical_analysis: Dict[str, TechnicalAnalysis] = Field(..., description="Technical analysis per symbol")
    risk_metrics: Dict[str, RiskMetrics] = Field(..., description="Risk metrics per symbol")
    recommendations: Dict[str, TradingRecommendation] = Field(..., description="Trading recommendations")
    overall_market_sentiment: str = Field(..., description="Overall market sentiment")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence in analysis")