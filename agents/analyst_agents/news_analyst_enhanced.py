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
            analysis = news_insight.model_dump() if hasattr(news_insight, 'model_dump') else vars(news_insight)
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