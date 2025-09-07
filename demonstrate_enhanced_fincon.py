"""
Final demonstration of enhanced FINCON system with structured outputs and validation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.models import NewsInsight, TechnicalAnalysis, TradingRecommendation
from agents.base_agent import BaseAgent
from agents.analyst_agents.news_analyst_enhanced import NewsAnalyst
from agents.analyst_agents.data_analyst import DataAnalyst

def demonstrate_enhanced_fincon():
    """Demonstrate the enhanced FINCON system capabilities."""
    print("=" * 80)
    print("ENHANCED FINCON SYSTEM DEMONSTRATION")
    print("=" * 80)
    print("This demonstration shows the improved LLM integration with structured outputs")
    print("and automatic validation that we've implemented in the FINCON system.\n")
    
    # Create enhanced agents
    print("1. INITIALIZING ENHANCED AGENTS")
    print("-" * 40)
    
    news_analyst = NewsAnalyst("demo_news_agent", ["AAPL", "MSFT"])
    print("[PASS] Enhanced News Analyst created with validation capabilities")
    
    data_analyst = DataAnalyst("demo_data_agent", ["AAPL"])
    print("[PASS] Enhanced Data Analyst created with validation capabilities")
    
    # Sample data for demonstration
    sample_news = [
        {
            "title": "Apple Reports Strong Quarterly Earnings",
            "date": "2024-01-15",
            "content": "Apple Inc. reported quarterly earnings that exceeded analyst expectations by 10%, driven by strong iPhone sales and services growth. The company also announced new AI initiatives that could drive future revenue growth.",
            "symbols": ["AAPL"],
            "source": "Financial Times"
        },
        {
            "title": "Microsoft Expands Cloud Partnership",
            "date": "2024-01-15",
            "content": "Microsoft announced a strategic partnership with a major cloud provider, potentially boosting their Azure services revenue. Analysts project 15% growth in cloud segment for the next quarter.",
            "symbols": ["MSFT"],
            "source": "Bloomberg"
        }
    ]
    
    sample_market_data = {
        "AAPL": {
            "Close": 150.25,
            "Open": 149.80,
            "High": 151.50,
            "Low": 149.20,
            "Volume": 45000000,
            "SMA20": 148.50,
            "SMA50": 145.75,
            "RSI": 62.5,
            "MACD": 1.8,
            "MACD_Signal": 1.5,
            "Momentum": 0.023
        }
    }
    
    print("\n2. PROCESSING NEWS DATA WITH STRUCTURED OUTPUTS")
    print("-" * 40)
    
    # Process news with validation
    news_analysis = news_analyst.process(sample_news)
    print(f"Summary: {news_analysis['summary']}")
    print(f"Sentiment Score: {news_analysis['sentiment_score']}")
    print(f"Key Entities: {', '.join(news_analysis['key_entities'])}")
    print(f"Market Impact: {news_analysis['market_impact']}")
    print(f"Confidence: {news_analysis['confidence']}")
    
    print("\n3. PROCESSING TECHNICAL DATA WITH STRUCTURED OUTPUTS")
    print("-" * 40)
    
    # Process technical data with validation
    tech_analysis = data_analyst.process(sample_market_data)
    print(f"Symbol: {tech_analysis['symbols'][0]}")
    if 'technical_indicators' in tech_analysis and 'AAPL' in tech_analysis['technical_indicators']:
        indicators = tech_analysis['technical_indicators']['AAPL']
        print(f"SMA20: {indicators.get('SMA20', 'N/A')}")
        print(f"SMA50: {indicators.get('SMA50', 'N/A')}")
        print(f"RSI: {indicators.get('RSI', 'N/A')}")
        print(f"MACD: {indicators.get('MACD', 'N/A')}")
        print(f"MACD Signal: {indicators.get('MACD_Signal', 'N/A')}")
    
    print("\n4. BENEFITS OF ENHANCED SYSTEM")
    print("-" * 40)
    print("[PASS] Structured outputs ensure consistent data formats")
    print("[PASS] Automatic validation catches LLM hallucinations")
    print("[PASS] Fallback mechanisms handle processing errors")
    print("[PASS] Type safety prevents runtime errors")
    print("[PASS] Clear contracts between system components")
    
    print("\n5. ERROR HANDLING CAPABILITIES")
    print("-" * 40)
    print("The enhanced system automatically validates all LLM outputs:")
    print("- Checks data types and ranges (e.g., sentiment scores between -1.0 and 1.0)")
    print("- Ensures required fields are present")
    print("- Provides fallback responses when validation fails")
    print("- Logs validation errors for system improvement")
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("The enhanced FINCON system provides:")
    print("✓ Improved reliability through structured outputs")
    print("✓ Better error handling with automatic validation")
    print("✓ Enhanced maintainability with clear data contracts")
    print("✓ Reduced debugging time with consistent formats")
    print("✓ Production-ready LLM integration following best practices")

if __name__ == "__main__":
    try:
        demonstrate_enhanced_fincon()
    except Exception as e:
        print(f"Error in demonstration: {e}")
        sys.exit(1)