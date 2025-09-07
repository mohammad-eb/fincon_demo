"""
Enhanced FINCON system with improved LLM integration best practices
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, validator
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewsAnalysis(BaseModel):
    """Structured output for news analysis"""
    summary: str = Field(..., description="Concise summary of the article")
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, description="Sentiment score between -1.0 and 1.0")
    key_points: List[str] = Field(default_factory=list, description="Key points from the article")
    
    @validator('summary')
    def summary_not_empty(cls, v):
        if not v.strip():
            raise ValueError('Summary cannot be empty')
        return v

class TechnicalAnalysis(BaseModel):
    """Structured output for technical analysis"""
    symbol: str = Field(..., description="Stock symbol")
    sma20: Optional[float] = Field(None, description="20-day Simple Moving Average")
    sma50: Optional[float] = Field(None, description="50-day Simple Moving Average")
    sma200: Optional[float] = Field(None, description="200-day Simple Moving Average")
    rsi: Optional[float] = Field(None, ge=0, le=100, description="Relative Strength Index")
    macd: Optional[float] = Field(None, description="MACD value")
    macd_signal: Optional[float] = Field(None, description="MACD Signal value")
    momentum: Optional[float] = Field(None, description="Momentum indicator")
    change_from_sma20: Optional[float] = Field(None, description="Percentage change from SMA20")
    
    class Config:
        extra = "forbid"  # Prevent additional fields

class RiskAlert(BaseModel):
    """Structured output for risk alerts"""
    type: str = Field(..., description="Type of risk alert")
    current_cvar: float = Field(..., description="Current Conditional Value at Risk")
    previous_cvar: float = Field(..., description="Previous Conditional Value at Risk")
    percentage_change: float = Field(..., description="Percentage change in CVaR")
    level: str = Field(..., description="Risk level (HIGH/MEDIUM/LOW)")
    description: str = Field(..., description="Detailed description of the risk alert")

class TradingDecision(BaseModel):
    """Structured output for trading decisions"""
    symbol: str = Field(..., description="Stock symbol")
    decision: str = Field(..., description="Trading decision (BUY/SELL/HOLD)")
    position_size: float = Field(..., ge=-1.0, le=1.0, description="Position size between -1.0 and 1.0")
    reasoning: str = Field(..., description="Explanation for the decision")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence level in the decision")
    risk_status: str = Field(..., description="Current risk status")

class BatchProcessor:
    """Handles batching of similar LLM requests for performance optimization"""
    
    def __init__(self, max_batch_size: int = 10):
        self.max_batch_size = max_batch_size
    
    def batch_news_analysis(self, articles: List[str]) -> List[NewsAnalysis]:
        """Process multiple news articles in batches"""
        results = []
        
        # In a real implementation, this would batch API calls to the LLM
        for i in range(0, len(articles), self.max_batch_size):
            batch = articles[i:i + self.max_batch_size]
            # Simulate batch processing
            batch_results = self._process_news_batch(batch)
            results.extend(batch_results)
        
        return results
    
    def _process_news_batch(self, articles: List[str]) -> List[NewsAnalysis]:
        """Process a batch of news articles"""
        # This would contain the actual LLM call in a real implementation
        results = []
        for article in articles:
            # Simulated response - in reality this would come from LLM
            analysis = NewsAnalysis(
                summary=f"Analysis of article: {article[:50]}...",
                sentiment_score=0.1,
                key_points=["Key point 1", "Key point 2"]
            )
            results.append(analysis)
        return results

class StructuredPrompter:
    """Creates structured prompts with explicit JSON output requirements"""
    
    @staticmethod
    def create_news_analysis_prompt(article_text: str) -> str:
        """Create a structured prompt for news analysis"""
        return f"""
        Analyze the following financial news article and provide your response in valid JSON format.
        
        Response Format:
        {{
            "summary": "Concise summary of the article (string)",
            "sentiment_score": sentiment score between -1.0 (very negative) and 1.0 (very positive) (number),
            "key_points": ["list of key points from the article (array of strings)"]
        }}
        
        Article:
        ---
        {article_text}
        ---
        
        JSON Response:
        """
    
    @staticmethod
    def create_technical_analysis_prompt(symbol: str, data: Dict[str, Any]) -> str:
        """Create a structured prompt for technical analysis"""
        return f"""
        Analyze the technical indicators for {symbol} and provide your response in valid JSON format.
        
        Response Format:
        {{
            "symbol": "{symbol}",
            "sma20": 20-day Simple Moving Average (number or null),
            "sma50": 50-day Simple Moving Average (number or null),
            "sma200": 200-day Simple Moving Average (number or null),
            "rsi": Relative Strength Index (number between 0-100 or null),
            "macd": MACD value (number or null),
            "macd_signal": MACD Signal value (number or null),
            "momentum": Momentum indicator (number or null),
            "change_from_sma20": Percentage change from SMA20 (number or null)
        }}
        
        Technical Data:
        {json.dumps(data, indent=2)}
        
        JSON Response:
        """
    
    @staticmethod
    def create_trading_decision_prompt(context: Dict[str, Any]) -> str:
        """Create a structured prompt for trading decisions"""
        return f"""
        Based on the provided context, make a trading decision and provide your response in valid JSON format.
        
        Response Format:
        {{
            "symbol": "Stock symbol (string)",
            "decision": "Trading decision (BUY/SELL/HOLD) (string)",
            "position_size": Position size between -1.0 (maximum short) and 1.0 (maximum long) (number),
            "reasoning": "Explanation for the decision (string)",
            "confidence": Confidence level between 0.0 and 1.0 (number),
            "risk_status": "Current risk status (string)"
        }}
        
        Context:
        {json.dumps(context, indent=2)}
        
        JSON Response:
        """

class OutputValidator:
    """Validates LLM outputs using Pydantic models"""
    
    @staticmethod
    def validate_news_analysis(json_response: str) -> NewsAnalysis:
        """Validate news analysis output"""
        try:
            data = json.loads(json_response)
            return NewsAnalysis(**data)
        except Exception as e:
            logger.warning(f"News analysis validation failed: {e}")
            # Return a default response in case of validation failure
            return NewsAnalysis(
                summary="Validation failed - using default response",
                sentiment_score=0.0,
                key_points=[]
            )
    
    @staticmethod
    def validate_technical_analysis(json_response: str) -> TechnicalAnalysis:
        """Validate technical analysis output"""
        try:
            data = json.loads(json_response)
            return TechnicalAnalysis(**data)
        except Exception as e:
            logger.warning(f"Technical analysis validation failed: {e}")
            # Return a default response in case of validation failure
            return TechnicalAnalysis(symbol="UNKNOWN")
    
    @staticmethod
    def validate_trading_decision(json_response: str) -> TradingDecision:
        """Validate trading decision output"""
        try:
            data = json.loads(json_response)
            return TradingDecision(**data)
        except Exception as e:
            logger.warning(f"Trading decision validation failed: {e}")
            # Return a default response in case of validation failure
            return TradingDecision(
                symbol="UNKNOWN",
                decision="HOLD",
                position_size=0.0,
                reasoning="Validation failed - using default response",
                confidence=0.5,
                risk_status="NORMAL"
            )

# Example usage
def main():
    """Demonstrate the enhanced FINCON components"""
    
    # Initialize components
    batch_processor = BatchProcessor(max_batch_size=5)
    prompter = StructuredPrompter()
    validator = OutputValidator()
    
    # Example news articles
    articles = [
        "Apple Inc. reported strong quarterly earnings, beating analyst expectations by 10%.",
        "Microsoft announced a new partnership with a major cloud provider, shares rose 5%.",
        "Tech sector faces new regulatory challenges as government announces stricter oversight."
    ]
    
    print("=== Enhanced FINCON System Demo ===\n")
    
    # Batch process news articles
    print("1. Batch Processing News Articles:")
    news_analyses = batch_processor.batch_news_analysis(articles)
    for i, analysis in enumerate(news_analyses):
        print(f"   Article {i+1}: {analysis.summary}")
        print(f"   Sentiment: {analysis.sentiment_score}")
        print(f"   Key Points: {', '.join(analysis.key_points)}\n")
    
    # Create structured prompts
    print("2. Structured Prompts:")
    news_prompt = prompter.create_news_analysis_prompt(articles[0])
    print(f"   News Analysis Prompt (first 200 chars): {news_prompt[:200]}...\n")
    
    tech_data = {
        "price": 150.0,
        "sma20": 145.0,
        "sma50": 140.0,
        "rsi": 65.0,
        "macd": 2.5,
        "macd_signal": 1.8
    }
    tech_prompt = prompter.create_technical_analysis_prompt("AAPL", tech_data)
    print(f"   Technical Analysis Prompt (first 200 chars): {tech_prompt[:200]}...\n")
    
    # Validate outputs (simulated)
    print("3. Output Validation:")
    sample_news_response = '''
    {
        "summary": "Apple reports strong earnings",
        "sentiment_score": 0.7,
        "key_points": ["Beat expectations", "Strong quarterly performance"]
    }
    '''
    
    validated_news = validator.validate_news_analysis(sample_news_response)
    print(f"   Validated News Summary: {validated_news.summary}")
    print(f"   Validated Sentiment: {validated_news.sentiment_score}\n")
    
    print("=== Enhanced FINCON System Ready ===")

if __name__ == "__main__":
    main()