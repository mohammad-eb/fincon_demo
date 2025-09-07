# FINCON System Enhancement: Implementation Phase 1

This document provides the implementation details for Phase 1 of the FINCON enhancement plan,
focusing on adding structured outputs and validation using Pydantic.

## Pydantic Models for Agent Outputs

First, let's implement the Pydantic models for structured agent outputs:

```python
# File: agents/models.py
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
```

## Enhanced Base Agent with Validation

Now let's enhance the BaseAgent with validation capabilities:

```python
# File: agents/base_agent.py (enhanced version)
"""
Enhanced base agent class for FINCON system with structured output validation.
"""

import os
import json
from abc import ABC, abstractmethod
from datetime import datetime
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Type, Union
import torch
import hashlib
import ollama
from pydantic import BaseModel, ValidationError

from memory.working_memory import WorkingMemory
from memory.procedural_memory import ProceduralMemory
from memory.episodic_memory import EpisodicMemory
from modules.general_config import GeneralConfigModule
from modules.profiling import ProfilingModule
from modules.perception import PerceptionModule
from modules.action import ActionModule
import config

# Import our new models
from agents.models import NewsInsight, TechnicalAnalysis, TradingRecommendation, RiskAlert

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

class BaseAgent(ABC):
    """Enhanced base agent class for FINCON system with structured validation."""
    
    def __init__(self, agent_id, agent_type, target_symbols=None):
        """
        Initialize the enhanced base agent.
        
        Args:
            agent_id (str): Unique identifier for the agent
            agent_type (str): Type of agent (manager, analyst, risk_control)
            target_symbols (list): List of stock symbols the agent focuses on
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.target_symbols = target_symbols or []
        self.logger = logging.getLogger(f"{agent_type}_{agent_id}")
        
        # Initialize simple embedding model (using hash-based approach)
        self.embedding_model = None  # We'll use a simple hash-based approach for embeddings
        
        # Initialize modules
        self.general_config = GeneralConfigModule()
        self.profiling = ProfilingModule(agent_type)
        self.perception = PerceptionModule(agent_type)
        self.action = ActionModule(agent_type)
        
        # Initialize memory components
        self.working_memory = WorkingMemory()
        self.procedural_memory = self._initialize_procedural_memory()
        
        # Only manager agent has episodic memory
        self.episodic_memory = None
        if agent_type == "manager":
            self.episodic_memory = EpisodicMemory()
            
        # Ollama doesn't need tokenizer or model objects
        self.device = config.DEVICE
            
        self.logger.info(f"Initialized {agent_type} agent with ID: {agent_id}")
    
    def _initialize_procedural_memory(self):
        """Initialize procedural memory with appropriate decay rate."""
        decay_rate = 0.95  # Default decay rate
        
        # Set decay rate based on agent type
        if self.agent_type in config.MEMORY_DECAY_RATES:
            decay_rate = config.MEMORY_DECAY_RATES[self.agent_type]
            
        return ProceduralMemory(decay_rate=decay_rate)
    
    def get_completion(self, messages):
        """
        Get completion from the LLM using Ollama.
        
        Args:
            messages (list): List of messages for the LLM
            
        Returns:
            dict: Response from the LLM
        """
        try:
            # Format the messages for Ollama
            # Ollama expects a simple string prompt, not a messages array
            prompt = ""
            for msg in messages:
                if msg["role"] == "system":
                    prompt += f"System: {msg['content']}\n\n"
                elif msg["role"] == "user":
                    prompt += f"User: {msg['content']}\n\n"
                elif msg["role"] == "assistant":
                    prompt += f"Assistant: {msg['content']}\n\n"
            
            # Call Ollama
            response = ollama.chat(
                model=config.OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": 0.7,
                    "num_predict": 512  # Increased for structured responses
                }
            )
            
            return {
                "choices": [{
                    "message": {
                        "content": response["message"]["content"]
                    }
                }]
            }
            
        except Exception as e:
            self.logger.error(f"Error in getting completion from Ollama: {str(e)}")
            # Return a default response instead of None
            return {
                "choices": [{
                    "message": {
                        "content": "Error in LLM processing. HOLD position recommended."
                    }
                }]
            }
    
    def _get_llm_response(self, prompt):
        """
        Get response from the LLM for a given prompt.
        
        Args:
            prompt (str): Prompt to send to the LLM
            
        Returns:
            str: LLM response
        """
        messages = [{"role": "user", "content": prompt}]
        response = self.get_completion(messages)
        return response["choices"][0]["message"]["content"] if response and "choices" in response else "No response from LLM. HOLD position recommended with reasoning based on technical indicators."
    
    def _validate_llm_response(self, response_text: str, model_class: Type[BaseModel]) -> Optional[BaseModel]:
        """
        Validate LLM response using Pydantic model.
        
        Args:
            response_text (str): Raw LLM response text
            model_class: Pydantic model class for validation
            
        Returns:
            Validated model instance or None if validation fails
        """
        try:
            # Handle different response formats
            # Try to extract JSON if it's embedded in text
            if response_text.startswith("```json"):
                # Extract JSON from markdown code block
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    json_text = response_text
            elif response_text.startswith("{") and response_text.endswith("}"):
                # Already JSON
                json_text = response_text
            else:
                # Try to find JSON in the text
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    json_text = response_text[json_start:json_end]
                else:
                    # Try to parse as-is
                    json_text = response_text
            
            # Parse JSON
            data = json.loads(json_text)
            
            # Validate against model
            validated = model_class(**data)
            return validated
        except (json.JSONDecodeError, ValidationError) as e:
            self.logger.warning(f"Validation failed for {model_class.__name__}: {e}")
            self.logger.debug(f"Response text: {response_text}")
            return None
        except Exception as e:
            self.logger.error(f"Unexpected error in validation: {e}")
            return None
    
    def _request_structured_output(self, prompt: str, model_class: Type[BaseModel], 
                                 max_retries: int = 3) -> BaseModel:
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
        model_schema = model_class.schema_json(indent=2)
        structured_prompt = f"""{prompt}

IMPORTANT: Please respond ONLY in valid JSON format that matches this exact schema:
{model_schema}

Your response must be valid JSON and nothing else. Do not include any explanations or text outside the JSON.

JSON Response:"""
        
        # Try multiple times if validation fails
        for attempt in range(max_retries):
            # Get LLM response
            response = self._get_llm_response(structured_prompt)
            
            # Validate response
            validated = self._validate_llm_response(response, model_class)
            
            if validated:
                return validated
            else:
                self.logger.warning(f"Validation failed on attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    # Modify prompt for retry
                    structured_prompt += f"\n\nPrevious attempt failed validation. Please ensure your response exactly matches the JSON schema above."
        
        # If all retries failed, generate fallback
        self.logger.warning(f"All validation attempts failed for {model_class.__name__}. Using fallback.")
        return self._generate_fallback_response(model_class)
    
    def _generate_fallback_response(self, model_class: Type[BaseModel]) -> BaseModel:
        """
        Generate fallback response when validation fails.
        
        Args:
            model_class: Pydantic model class
            
        Returns:
            Default instance of the model
        """
        # Create default values based on model fields
        defaults = {}
        
        for field_name, field_info in model_class.__fields__.items():
            if field_info.default is not None:
                defaults[field_name] = field_info.default
            elif field_info.default_factory is not None:
                defaults[field_name] = field_info.default_factory()
            elif field_info.type_ == str:
                defaults[field_name] = f"Validation failed - default {field_name}"
            elif field_info.type_ == float:
                defaults[field_name] = 0.0
            elif field_info.type_ == int:
                defaults[field_name] = 0
            elif field_info.type_ == bool:
                defaults[field_name] = False
            elif field_info.type_ == list:
                defaults[field_name] = []
            elif field_info.type_ == dict:
                defaults[field_name] = {}
            else:
                defaults[field_name] = None
                
        # Handle special cases for our models
        if model_class == NewsInsight:
            defaults.update({
                "summary": "Unable to analyze news due to processing error",
                "sentiment_score": 0.0,
                "key_entities": [],
                "market_impact": "none",
                "confidence": 0.1
            })
        elif model_class == TechnicalAnalysis:
            defaults.update({
                "symbol": self.target_symbols[0] if self.target_symbols else "UNKNOWN",
                "trend": "NEUTRAL",
                "strength": 0.5,
                "indicators": {},
                "volatility": 0.0,
                "support_levels": [],
                "resistance_levels": [],
                "confidence": 0.1
            })
        elif model_class == TradingRecommendation:
            defaults.update({
                "symbol": self.target_symbols[0] if self.target_symbols else "UNKNOWN",
                "action": "HOLD",
                "position_size": 0.0,
                "confidence": 0.1,
                "reasoning": "Using default HOLD recommendation due to processing error",
                "risk_level": "LOW"
            })
        elif model_class == RiskAlert:
            defaults.update({
                "type": "VALIDATION_ERROR",
                "severity": "LOW",
                "description": "Validation error occurred in LLM response processing",
                "affected_symbols": self.target_symbols,
                "suggested_action": "Continue monitoring"
            })
                
        return model_class(**defaults)
    
    def _generate_embedding(self, text):
        """
        Generate embedding for text using a simple hash-based approach.
        
        Args:
            text (str): Text to embed
            
        Returns:
            numpy.ndarray: Embedding vector (simplified)
        """
        # Simple hash-based embedding for demonstration purposes
        # In a real implementation, you would use a proper embedding model
        if not text:
            return np.zeros(384)  # Return a zero vector of typical embedding size
            
        # Create a hash of the text
        hash_object = hashlib.md5(text.encode())
        hex_dig = hash_object.hexdigest()
        
        # Convert hash to a fixed-size vector
        # This is a simplified approach for demonstration
        embedding = np.array([int(hex_dig[i:i+2], 16) for i in range(0, min(len(hex_dig), 768), 2)])
        
        # Pad or truncate to fixed size (384 dimensions)
        if len(embedding) < 384:
            embedding = np.pad(embedding, (0, 384 - len(embedding)))
        else:
            embedding = embedding[:384]
            
        # Normalize the embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        return embedding
    
    def add_to_procedural_memory(self, content, event_type, importance=1.0):
        """
        Add event to procedural memory.
        
        Args:
            content (str): Content of the memory event
            event_type (str): Type of event
            importance (float): Initial importance score
            
        Returns:
            str: ID of the memory event
        """
        embedding = self._generate_embedding(content)
        return self.procedural_memory.add_event(content, event_type, embedding, importance)
    
    def retrieve_from_procedural_memory(self, query, top_k=None):
        """
        Retrieve top-k events from procedural memory based on query.
        
        Args:
            query (str): Query to search for
            top_k (int, optional): Number of events to retrieve
            
        Returns:
            list: List of memory events
        """
        if top_k is None:
            top_k = config.MAX_MEMORY_EVENTS
            
        query_embedding = self._generate_embedding(query)
        return self.procedural_memory.retrieve_events(query_embedding, top_k)
    
    def update_event_importance(self, event_id, importance_change):
        """
        Update importance score of a memory event.
        
        Args:
            event_id (str): ID of the memory event
            importance_change (float): Change in importance score
        """
        self.procedural_memory.update_importance(event_id, importance_change)
    
    @abstractmethod
    def process(self, observation):
        """
        Process an observation and produce output.
        
        Args:
            observation: Input observation for the agent to process
            
        Returns:
            dict: Agent's output
        """
        pass
    
    def save_state(self, path):
        """
        Save agent state to disk.
        
        Args:
            path (str): Path to save state to
        """
        state = {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "target_symbols": self.target_symbols,
            "procedural_memory": self.procedural_memory.to_dict()
        }
        
        if self.episodic_memory:
            state["episodic_memory"] = self.episodic_memory.to_dict()
            
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(state, f)
            
        self.logger.info(f"Saved agent state to {path}")
    
    def load_state(self, path):
        """
        Load agent state from disk.
        
        Args:
            path (str): Path to load state from
        """
        with open(path, 'r') as f:
            state = json.load(f)
            
        self.agent_id = state["agent_id"]
        self.agent_type = state["agent_type"]
        self.target_symbols = state["target_symbols"]
        
        self.procedural_memory.from_dict(state["procedural_memory"])
        
        if self.episodic_memory and "episodic_memory" in state:
            self.episodic_memory.from_dict(state["episodic_memory"])
            
        self.logger.info(f"Loaded agent state from {path}")
```

## Enhanced News Analyst Implementation

Now let's implement an enhanced version of the NewsAnalyst that uses our new structured outputs:

```python
# File: agents/analyst_agents/news_analyst_enhanced.py
"""
Enhanced News analyst agent for FINCON with structured output validation.
"""

import logging
from datetime import datetime
import json
import re
from typing import List, Dict, Any

from agents.base_agent import BaseAgent
from agents.models import NewsInsight

class NewsAnalyst(BaseAgent):
    """
    Enhanced News analyst agent for FINCON with structured output validation.
    
    Specializes in extracting investment insights and sentiments from daily financial news.
    """
    
    def __init__(self, agent_id, target_symbols):
        """
        Initialize enhanced news analyst agent.
        
        Args:
            agent_id (str): Unique identifier for the agent
            target_symbols (list): List of stock symbols to analyze
        """
        super().__init__(agent_id, "news_analyst", target_symbols)
        
        # Initialize sentiment dictionary
        self.sentiment_history = {symbol: [] for symbol in target_symbols}
        
        # Track processed news IDs to avoid duplicates
        self.processed_news_ids = set()
        
    def process(self, news_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process financial news data and extract insights with structured validation.
        
        Args:
            news_data (list): List of news articles
            
        Returns:
            dict: Extracted insights and sentiment analysis
        """
        if not news_data:
            return self._create_empty_analysis()
        
        # Filter news related to target symbols
        relevant_news = self._filter_relevant_news(news_data)
        
        # If no relevant news, return empty insights
        if not relevant_news:
            return self._create_empty_analysis()
            
        # Store relevant news in working memory
        for article in relevant_news:
            self.working_memory.add_item(article, "news_article")
            
        # Build structured prompt
        prompt = self._build_structured_analysis_prompt(relevant_news)
        
        # Request structured output with validation
        try:
            news_insight = self._request_structured_output(prompt, NewsInsight)
            
            # Convert to dictionary for compatibility
            analysis = news_insight.dict() if hasattr(news_insight, 'dict') else vars(news_insight)
            analysis["timestamp"] = datetime.now().isoformat()
            analysis["symbols"] = self.target_symbols
            analysis["source_articles"] = len(relevant_news)
            
            # Store analysis in procedural memory
            self._store_analysis_in_memory(analysis)
            
            # Update sentiment history
            self._update_sentiment_history(analysis)
            
            self.logger.info(f"Generated news analysis with {len(relevant_news)} articles")
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error in news analysis: {str(e)}")
            return self._create_fallback_analysis()
        
    def _filter_relevant_news(self, news_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter news articles relevant to target symbols."""
        relevant_news = []
        
        for article in news_data:
            # Check if article is already processed
            article_id = article.get("id", article.get("url", str(hash(json.dumps(article)))))
            if article_id in self.processed_news_ids:
                continue
                
            # Check if article is relevant to any target symbol
            is_relevant = False
            article_symbols = article.get("symbols", [])
            
            # If symbols are not provided, check content
            if not article_symbols and "content" in article:
                for symbol in self.target_symbols:
                    # Check if symbol appears in content
                    if re.search(r'\b' + re.escape(symbol) + r'\b', article["content"]):
                        is_relevant = True
                        if "symbols" not in article:
                            article["symbols"] = []
                        article["symbols"].append(symbol)
                        
            # Check explicit symbols
            else:
                for symbol in self.target_symbols:
                    if symbol in article_symbols:
                        is_relevant = True
                        break
                        
            if is_relevant:
                relevant_news.append(article)
                self.processed_news_ids.add(article_id)
                
        return relevant_news
        
    def _build_structured_analysis_prompt(self, news_articles: List[Dict[str, Any]]) -> str:
        """
        Build structured prompt for news analysis that explicitly requests JSON output.
        
        Args:
            news_articles (list): List of news articles
            
        Returns:
            str: Analysis prompt
        """
        prompt = f"""You are a financial news analyst specializing in extracting investment insights from daily financial news.

Your task is to analyze the following news articles related to these stocks: {', '.join(self.target_symbols)}

Please extract key insights, sentiments, and investment implications from these articles.

News Articles:
"""

        # Add news articles (limit to 5 for performance)
        for i, article in enumerate(news_articles[:5], 1):
            prompt += f"""
ARTICLE {i}:
Date: {article.get('date', 'Unknown')}
Title: {article.get('title', 'Unknown')}
Source: {article.get('source', 'Unknown')}
Symbols: {', '.join(article.get('symbols', []))}
Content:
{article.get('content', 'No content available')[:1000]}...
"""

        prompt += """
Based on these articles, please provide your analysis in valid JSON format with the following structure:

{
    "summary": "A concise 1-2 sentence summary of the key investment-relevant insights from all articles",
    "sentiment_score": 0.5,
    "key_entities": ["Important companies, people, or concepts mentioned"],
    "market_impact": "medium",
    "confidence": 0.8
}

Guidelines for your analysis:
1. Summary: Focus on investment-relevant information only
2. Sentiment Score: -1.0 (very negative) to 1.0 (very positive)
3. Key Entities: Only include entities that are important for investment decisions
4. Market Impact: low/medium/high based on potential market effect
5. Confidence: Your confidence in the analysis (0.0 to 1.0)

Example response:
{
    "summary": "Tech sector shows mixed signals with positive earnings from major players but regulatory concerns persisting",
    "sentiment_score": 0.2,
    "key_entities": ["Apple Inc.", "Microsoft", "SEC"],
    "market_impact": "medium",
    "confidence": 0.75
}
"""
        return prompt
        
    def _create_empty_analysis(self) -> Dict[str, Any]:
        """Create empty analysis when no data available."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "No relevant news found for target symbols.",
            "summary": "No news data to analyze",
            "sentiment_score": 0.0,
            "key_entities": [],
            "market_impact": "none",
            "confidence": 0.0,
            "source_articles": 0
        }
        
    def _create_fallback_analysis(self) -> Dict[str, Any]:
        """Create fallback analysis when processing fails."""
        return {
            "timestamp": datetime.now().isoformat(),
            "symbols": self.target_symbols,
            "message": "Error in news analysis processing. Using fallback response.",
            "summary": "Unable to process news due to technical issues. Conservative approach recommended.",
            "sentiment_score": 0.0,
            "key_entities": [],
            "market_impact": "none",
            "confidence": 0.1,
            "source_articles": 0
        }
        
    def _store_analysis_in_memory(self, analysis: Dict[str, Any]):
        """Store analysis in procedural memory."""
        analysis_text = json.dumps(analysis)
        analysis_embedding = self._generate_embedding(analysis_text)
        memory_id = self.add_to_procedural_memory(
            analysis_text,
            "news_analysis",
            analysis.get("confidence", 1.0)
        )
        self.logger.info(f"Stored news analysis in memory with ID {memory_id}")
        
    def _update_sentiment_history(self, analysis: Dict[str, Any]):
        """Update sentiment history with new analysis."""
        timestamp = analysis["timestamp"]
        sentiment_score = analysis.get("sentiment_score", 0.0)
        
        # Update history for all target symbols
        for symbol in self.target_symbols:
            if symbol in self.sentiment_history:
                self.sentiment_history[symbol].append({
                    "timestamp": timestamp,
                    "sentiment": sentiment_score
                })
                
                # Keep only recent history (last 30 entries)
                if len(self.sentiment_history[symbol]) > 30:
                    self.sentiment_history[symbol] = self.sentiment_history[symbol][-30:]
        
    def receive_feedback(self, feedback):
        """
        Receive and process feedback from manager agent.
        
        Args:
            feedback (dict): Feedback from manager agent
            
        Returns:
            bool: True if feedback was processed successfully
        """
        if not feedback:
            return False
            
        # Update memory based on feedback
        importance_change = feedback.get("importance_change", 0.0)
        
        # Get recent memory events
        recent_events = self.procedural_memory.get_events_by_type("news_analysis")
        if not recent_events:
            return False
            
        # Update importance of most recent event
        recent_events.sort(key=lambda x: x["timestamp"], reverse=True)
        if recent_events:
            most_recent_event = recent_events[0]
            self.procedural_memory.update_importance(most_recent_event["id"], importance_change)
            
            self.logger.info(f"Updated importance of event {most_recent_event['id']} by {importance_change}")
            
        return True
        
    def update_beliefs(self, beliefs_update):
        """
        Update agent's beliefs based on feedback from risk control.
        
        Args:
            beliefs_update (dict): Updated beliefs
            
        Returns:
            bool: True if beliefs were updated successfully
        """
        if not beliefs_update or "news_insights" not in beliefs_update:
            return False
            
        # Create belief update prompt
        new_belief = beliefs_update["news_insights"]
        
        prompt = f"""You are a financial news analyst. You have received updated investment beliefs regarding news analysis:

{new_belief}

Based on this feedback, update your approach to analyzing financial news. Consider:
1. What specific aspects of news should you pay more attention to?
2. How should you adjust your sentiment analysis?
3. What types of news are most valuable for investment decisions?

Provide a concise summary of how you will adjust your analysis approach.
"""
        # Get response from LLM
        response = self._get_llm_response(prompt)
        
        # Store updated belief in procedural memory
        belief_text = f"Updated Belief - News Analysis: {new_belief}\n\nImplementation Plan: {response}"
        belief_embedding = self._generate_embedding(belief_text)
        
        memory_id = self.add_to_procedural_memory(
            belief_text,
            "belief_update",
            importance=2.0  # High importance for belief updates
        )
        
        self.logger.info(f"Updated news analysis beliefs with ID {memory_id}")
        return True
        
    def get_sentiment_trend(self, symbol, days=5):
        """
        Get sentiment trend for a specific symbol.
        
        Args:
            symbol (str): Stock symbol
            days (int): Number of most recent days to consider
            
        Returns:
            dict: Sentiment trend information
        """
        if symbol not in self.sentiment_history or not self.sentiment_history[symbol]:
            return {
                "symbol": symbol,
                "sentiment_trend": "NEUTRAL",
                "average_score": 0.0,
                "data_points": 0
            }
            
        # Get most recent sentiment entries
        recent_entries = sorted(self.sentiment_history[symbol], key=lambda x: x["timestamp"], reverse=True)
        recent_entries = recent_entries[:days]
        
        if not recent_entries:
            return {
                "symbol": symbol,
                "sentiment_trend": "NEUTRAL",
                "average_score": 0.0,
                "data_points": 0
            }
            
        # Calculate average sentiment score
        sentiment_scores = [entry["sentiment"] for entry in recent_entries]
        if not sentiment_scores:
            average_score = 0.0
        else:
            average_score = sum(sentiment_scores) / len(sentiment_scores)
            
        # Determine trend
        if average_score > 0.3:
            trend = "POSITIVE"
        elif average_score < -0.3:
            trend = "NEGATIVE"
        else:
            trend = "NEUTRAL"
            
        return {
            "symbol": symbol,
            "sentiment_trend": trend,
            "average_score": average_score,
            "data_points": len(recent_entries)
        }
```

This implementation provides a solid foundation for Phase 1 of the enhancement plan. It introduces structured outputs with validation, improves error handling, and maintains backward compatibility with the existing system. The next phases would involve implementing similar enhancements for other agents and adding batching/caching capabilities.