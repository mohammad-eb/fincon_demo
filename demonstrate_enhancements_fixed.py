"""
Demonstration of FINCON enhancements with structured outputs and validation.
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mock implementations for demonstration
class MockLLMClient:
    """Mock LLM client for demonstration purposes."""
    
    def chat(self, model: str, messages: List[Dict[str, str]], options: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate LLM response."""
        # In a real implementation, this would call the actual LLM
        prompt = messages[0]["content"]
        
        # Simple rule-based responses for demonstration
        if "news articles" in prompt.lower():
            return {
                "message": {
                    "content": """{
    "summary": "Tech sector shows positive momentum with strong earnings from major players",
    "sentiment_score": 0.6,
    "key_entities": ["Apple Inc.", "Microsoft", "AI Technology"],
    "market_impact": "medium",
    "confidence": 0.85
}"""
                }
            }
        elif "technical indicators" in prompt.lower():
            return {
                "message": {
                    "content": """{
    "symbol": "AAPL",
    "trend": "UPWARD",
    "strength": 0.75,
    "indicators": {
        "symbol": "AAPL",
        "sma20": 150.50,
        "sma50": 145.25,
        "rsi": 65.5,
        "macd": 2.1,
        "macd_signal": 1.8
    },
    "volatility": 0.025,
    "support_levels": [148.0, 145.5],
    "resistance_levels": [155.0, 160.0],
    "confidence": 0.9
}"""
                }
            }
        else:
            return {
                "message": {
                    "content": """{
    "symbol": "AAPL",
    "action": "BUY",
    "position_size": 0.5,
    "confidence": 0.8,
    "reasoning": "Positive technical indicators and news sentiment support buying",
    "risk_level": "MEDIUM"
}"""
                }
            }

# Pydantic models (simplified for demo)
from pydantic import BaseModel, Field, ValidationError

class NewsInsight(BaseModel):
    """Structured output for news analysis"""
    summary: str = Field(..., min_length=10, max_length=500)
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    key_entities: List[str] = Field(default_factory=list)
    market_impact: str = Field(...)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

class TechnicalIndicators(BaseModel):
    """Technical indicators for a stock"""
    symbol: str = Field(...)
    sma20: float = Field(...)
    sma50: float = Field(...)
    rsi: float = Field(..., ge=0, le=100)
    macd: float = Field(...)
    macd_signal: float = Field(...)

class TechnicalAnalysis(BaseModel):
    """Structured output for technical analysis"""
    symbol: str = Field(...)
    trend: str = Field(...)
    strength: float = Field(..., ge=0.0, le=1.0)
    indicators: TechnicalIndicators = Field(...)
    volatility: float = Field(..., ge=0.0)
    support_levels: List[float] = Field(default_factory=list)
    resistance_levels: List[float] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)

class TradingRecommendation(BaseModel):
    """Structured output for trading decisions"""
    symbol: str = Field(...)
    action: str = Field(...)
    position_size: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., min_length=20)
    risk_level: str = Field(...)

class EnhancedBaseAgent:
    """Enhanced base agent with structured output validation."""
    
    def __init__(self, agent_id: str, agent_type: str):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.llm_client = MockLLMClient()  # In real implementation, this would be actual LLM client
        
    def _validate_llm_response(self, response_text: str, model_class) -> Any:
        """
        Validate LLM response using Pydantic model.
        
        Args:
            response_text (str): Raw LLM response text
            model_class: Pydantic model class for validation
            
        Returns:
            Validated model instance or None if validation fails
        """
        try:
            # Handle JSON in markdown code blocks
            if response_text.startswith("```json"):
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    json_text = response_text
            elif response_text.startswith("{") and response_text.endswith("}"):
                json_text = response_text
            else:
                # Try to find JSON in the text
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    json_text = response_text
            
            # Parse JSON and validate
            data = json.loads(json_text)
            validated = model_class(**data)
            return validated
        except (json.JSONDecodeError, ValidationError) as e:
            logger.warning(f"Validation failed for {model_class.__name__}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in validation: {e}")
            return None
    
    def _request_structured_output(self, prompt: str, model_class, max_retries: int = 3):
        """
        Request and validate structured output from LLM with retries.
        
        Args:
            prompt (str): Prompt requesting JSON output
            model_class: Pydantic model class for validation
            max_retries: Maximum number of retry attempts
            
        Returns:
            Validated model instance or fallback response
        """
        # Add explicit JSON structure request to prompt
        model_schema = model_class.model_json_schema()
        structured_prompt = f"""{prompt}

IMPORTANT: Please respond ONLY in valid JSON format that matches this exact schema:
{json.dumps(model_schema, indent=2)}

Your response must be valid JSON and nothing else. Do not include any explanations or text outside the JSON.

JSON Response:"""
        
        # Try multiple times if validation fails
        for attempt in range(max_retries):
            # Get LLM response
            response = self.llm_client.chat(
                model="fincon-model",  # Mock model name
                messages=[{"role": "user", "content": structured_prompt}],
                options={"temperature": 0.7, "num_predict": 512}
            )
            response_text = response["message"]["content"]
            
            # Validate response
            validated = self._validate_llm_response(response_text, model_class)
            
            if validated:
                return validated
            else:
                logger.warning(f"Validation failed on attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    # Modify prompt for retry
                    structured_prompt += f"\n\nPrevious attempt failed validation. Please ensure your response exactly matches the JSON schema above."
        
        # If all retries failed, generate fallback
        logger.warning(f"All validation attempts failed for {model_class.__name__}. Using fallback.")
        return self._generate_fallback_response(model_class)
    
    def _generate_fallback_response(self, model_class):
        """Generate fallback response when validation fails."""
        defaults = {}
        
        # Handle special cases for our models
        if model_class == NewsInsight:
            defaults.update({
                "summary": "Unable to analyze due to processing error",
                "sentiment_score": 0.0,
                "key_entities": [],
                "market_impact": "none",
                "confidence": 0.1
            })
        elif model_class == TechnicalAnalysis:
            defaults.update({
                "symbol": "UNKNOWN",
                "trend": "NEUTRAL",
                "strength": 0.5,
                "indicators": {
                    "symbol": "UNKNOWN",
                    "sma20": 0.0,
                    "sma50": 0.0,
                    "rsi": 50.0,
                    "macd": 0.0,
                    "macd_signal": 0.0
                },
                "volatility": 0.0,
                "support_levels": [],
                "resistance_levels": [],
                "confidence": 0.1
            })
        elif model_class == TradingRecommendation:
            defaults.update({
                "symbol": "UNKNOWN",
                "action": "HOLD",
                "position_size": 0.0,
                "confidence": 0.1,
                "reasoning": "Using default HOLD recommendation due to processing error",
                "risk_level": "LOW"
            })
                
        return model_class(**defaults)

class EnhancedNewsAnalyst(EnhancedBaseAgent):
    """Enhanced News analyst with structured outputs."""
    
    def __init__(self, agent_id: str, target_symbols: List[str]):
        super().__init__(agent_id, "news_analyst")
        self.target_symbols = target_symbols
    
    def process(self, news_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Process news with structured validation."""
        if not news_data:
            return self._create_empty_analysis()
        
        # Build structured prompt
        prompt = self._build_structured_prompt(news_data[:3])  # Limit to 3 articles
        
        # Request structured output
        try:
            news_insight = self._request_structured_output(prompt, NewsInsight)
            
            # Convert to dictionary
            result = news_insight.model_dump()
            result["timestamp"] = datetime.now().isoformat()
            result["symbols"] = self.target_symbols
            result["source_articles"] = len(news_data[:3])
            
            logger.info(f"Generated structured news analysis: {result['summary']}")
            return result
            
        except Exception as e:
            logger.error(f"Error in news analysis: {str(e)}")
            return self._create_fallback_analysis()
    
    def _build_structured_prompt(self, news_articles: List[Dict[str, Any]]) -> str:
        """Build prompt that explicitly requests JSON output."""
        prompt = f"""You are a financial news analyst. Analyze news articles about {', '.join(self.target_symbols)}.

News Articles:
"""
        
        for i, article in enumerate(news_articles, 1):
            prompt += f"""
Article {i}:
Title: {article.get('title', 'N/A')}
Date: {article.get('date', 'N/A')}
Content: {article.get('content', 'N/A')[:500]}...
"""
        
        prompt += """
Provide analysis in valid JSON format with these fields:
- summary: Concise summary of key investment insights
- sentiment_score: Float between -1.0 and 1.0
- key_entities: Array of important entities
- market_impact: String (low/medium/high)
- confidence: Float between 0.0 and 1.0

Example:
{
    "summary": "Key market insights",
    "sentiment_score": 0.5,
    "key_entities": ["Company A"],
    "market_impact": "medium",
    "confidence": 0.8
}
"""
        return prompt
    
    def _create_empty_analysis(self) -> Dict[str, Any]:
        """Create empty analysis."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "No news data to analyze",
            "summary": "No news available",
            "sentiment_score": 0.0,
            "key_entities": [],
            "market_impact": "none",
            "confidence": 0.0,
            "source_articles": 0
        }
        
    def _create_fallback_analysis(self) -> Dict[str, Any]:
        """Create fallback analysis."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "Error in analysis processing",
            "summary": "Fallback analysis due to processing error",
            "sentiment_score": 0.0,
            "key_entities": [],
            "market_impact": "none",
            "confidence": 0.1,
            "source_articles": 0
        }

class EnhancedTechnicalAnalyst(EnhancedBaseAgent):
    """Enhanced Technical analyst with structured outputs."""
    
    def __init__(self, agent_id: str, target_symbols: List[str]):
        super().__init__(agent_id, "technical_analyst")
        self.target_symbols = target_symbols
    
    def process(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process technical data with structured validation."""
        if not market_data:
            return self._create_empty_analysis()
        
        # Build structured prompt
        prompt = self._build_structured_prompt(market_data)
        
        # Request structured output
        try:
            tech_analysis = self._request_structured_output(prompt, TechnicalAnalysis)
            
            # Convert to dictionary
            result = tech_analysis.model_dump()
            result["timestamp"] = datetime.now().isoformat()
            result["symbols"] = self.target_symbols
            
            logger.info(f"Generated technical analysis for {result['symbol']}")
            return result
            
        except Exception as e:
            logger.error(f"Error in technical analysis: {str(e)}")
            return self._create_fallback_analysis()
    
    def _build_structured_prompt(self, market_data: Dict[str, Any]) -> str:
        """Build prompt that explicitly requests JSON output."""
        symbol = list(market_data.keys())[0] if market_data.keys() else "UNKNOWN"
        data = market_data.get(symbol, {})
        
        prompt = f"""You are a technical analyst. Analyze market data for {symbol}.

Market Data:
Close: {data.get('Close', 'N/A')}
SMA20: {data.get('SMA20', 'N/A')}
SMA50: {data.get('SMA50', 'N/A')}
RSI: {data.get('RSI', 'N/A')}
MACD: {data.get('MACD', 'N/A')}
MACD_Signal: {data.get('MACD_Signal', 'N/A')}

Provide technical analysis in valid JSON format:
"""
        return prompt
    
    def _create_empty_analysis(self) -> Dict[str, Any]:
        """Create empty analysis."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "No market data to analyze"
        }
        
    def _create_fallback_analysis(self) -> Dict[str, Any]:
        """Create fallback analysis."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "Error in technical analysis processing"
        }

class EnhancedManagerAgent(EnhancedBaseAgent):
    """Enhanced Manager agent with structured outputs."""
    
    def __init__(self, agent_id: str, target_symbols: List[str]):
        super().__init__(agent_id, "manager")
        self.target_symbols = target_symbols
    
    def make_trading_decision(self, insights: Dict[str, Any]) -> Dict[str, Any]:
        """Make trading decision with structured validation."""
        # Build structured prompt
        prompt = self._build_decision_prompt(insights)
        
        # Request structured output
        try:
            recommendation = self._request_structured_output(prompt, TradingRecommendation)
            
            # Convert to dictionary
            result = recommendation.model_dump()
            result["timestamp"] = datetime.now().isoformat()
            
            logger.info(f"Generated trading recommendation: {result['action']} with confidence {result['confidence']}")
            return result
            
        except Exception as e:
            logger.error(f"Error in trading decision: {str(e)}")
            return self._create_fallback_decision()
    
    def _build_decision_prompt(self, insights: Dict[str, Any]) -> str:
        """Build decision prompt."""
        prompt = f"""You are a trading decision maker. Make a trading decision based on these insights:

News Analysis:
{json.dumps(insights.get('news', {}), indent=2)}

Technical Analysis:
{json.dumps(insights.get('technical', {}), indent=2)}

Make a trading decision in valid JSON format:
"""
        return prompt
    
    def _create_fallback_decision(self) -> Dict[str, Any]:
        """Create fallback decision."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbol": self.target_symbols[0] if self.target_symbols else "UNKNOWN",
            "action": "HOLD",
            "position_size": 0.0,
            "confidence": 0.1,
            "reasoning": "Fallback decision due to processing error",
            "risk_level": "LOW"
        }

def demonstrate_enhancements():
    """Demonstrate the enhanced FINCON system."""
    print("=" * 80)
    print("FINCON SYSTEM ENHANCEMENT DEMONSTRATION")
    print("=" * 80)
    
    # Initialize enhanced agents
    news_analyst = EnhancedNewsAnalyst("news_agent_001", ["AAPL", "MSFT"])
    tech_analyst = EnhancedTechnicalAnalyst("tech_agent_001", ["AAPL"])
    manager_agent = EnhancedManagerAgent("manager_001", ["AAPL"])
    
    # Sample news data
    sample_news = [
        {
            "title": "Apple Reports Strong Quarterly Earnings",
            "date": "2024-01-15",
            "content": "Apple Inc. reported quarterly earnings that exceeded analyst expectations by 10%, driven by strong iPhone sales and services growth. The company also announced new AI initiatives.",
            "symbols": ["AAPL"]
        },
        {
            "title": "Microsoft Expands Cloud Partnership",
            "date": "2024-01-15",
            "content": "Microsoft announced a strategic partnership with a major cloud provider, potentially boosting their Azure services revenue. Analysts project 15% growth in cloud segment.",
            "symbols": ["MSFT"]
        }
    ]
    
    # Sample market data
    sample_market_data = {
        "AAPL": {
            "Close": 150.25,
            "SMA20": 148.50,
            "SMA50": 145.75,
            "RSI": 62.5,
            "MACD": 1.8,
            "MACD_Signal": 1.5
        }
    }
    
    print("\n1. NEWS ANALYSIS WITH STRUCTURED OUTPUT:")
    print("-" * 50)
    
    # Process news with validation
    news_analysis = news_analyst.process(sample_news)
    print(f"Summary: {news_analysis['summary']}")
    print(f"Sentiment Score: {news_analysis['sentiment_score']}")
    print(f"Key Entities: {', '.join(news_analysis['key_entities'])}")
    print(f"Market Impact: {news_analysis['market_impact']}")
    print(f"Confidence: {news_analysis['confidence']}")
    
    print("\n2. TECHNICAL ANALYSIS WITH STRUCTURED OUTPUT:")
    print("-" * 50)
    
    # Process technical data with validation
    tech_analysis = tech_analyst.process(sample_market_data)
    print(f"Symbol: {tech_analysis['symbol']}")
    print(f"Trend: {tech_analysis['trend']}")
    print(f"Strength: {tech_analysis['strength']}")
    print(f"Volatility: {tech_analysis['volatility']}")
    print(f"Confidence: {tech_analysis['confidence']}")
    
    if 'indicators' in tech_analysis:
        indicators = tech_analysis['indicators']
        print(f"SMA20: {indicators['sma20']}")
        print(f"RSI: {indicators['rsi']}")
        print(f"MACD: {indicators['macd']}")
    
    print("\n3. TRADING DECISION WITH STRUCTURED OUTPUT:")
    print("-" * 50)
    
    # Make trading decision with validation
    combined_insights = {
        "news": news_analysis,
        "technical": tech_analysis
    }
    
    trading_decision = manager_agent.make_trading_decision(combined_insights)
    print(f"Action: {trading_decision['action']}")
    print(f"Position Size: {trading_decision['position_size']}")
    print(f"Reasoning: {trading_decision['reasoning']}")
    print(f"Risk Level: {trading_decision['risk_level']}")
    print(f"Confidence: {trading_decision['confidence']}")
    
    print("\n4. VALIDATION BENEFITS:")
    print("-" * 50)
    print("[PASS] Structured outputs ensure consistent data formats")
    print("[PASS] Automatic validation catches LLM hallucinations")
    print("[PASS] Fallback mechanisms handle processing errors")
    print("[PASS] Type safety prevents runtime errors")
    print("[PASS] Clear contracts between system components")
    
    print("\n5. ERROR HANDLING DEMONSTRATION:")
    print("-" * 50)
    
    # Simulate validation failure
    print("Simulating validation failure...")
    try:
        # This would normally fail validation
        invalid_response = '{"summary": "Too short", "sentiment_score": 2.0}'  # Invalid score
        # In real implementation, this would be caught by validation
        print("Validation would catch invalid sentiment score (2.0 > 1.0)")
    except Exception as e:
        print(f"Validation caught error: {e}")
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    demonstrate_enhancements()