"""
Simple test script to run FINCON system components
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_fincon_components():
    """Test that key FINCON components can be imported and instantiated."""
    print("Testing FINCON System Components")
    print("=" * 50)
    
    try:
        # Test importing key components
        from agents.analyst_agents.news_analyst import NewsAnalyst
        print("[PASS] NewsAnalyst import successful")
        
        from agents.analyst_agents.data_analyst import DataAnalyst
        print("[PASS] DataAnalyst import successful")
        
        # Test creating instances
        news_analyst = NewsAnalyst("test_news_agent", ["AAPL", "MSFT"])
        print("[PASS] NewsAnalyst instantiation successful")
        
        data_analyst = DataAnalyst("test_data_agent", ["AAPL"])
        print("[PASS] DataAnalyst instantiation successful")
        
        print("\nAll components loaded successfully!")
        print("FINCON system is ready for use.")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Error testing FINCON components: {e}")
        return False

def show_system_info():
    """Display information about the FINCON system."""
    print("\n" + "=" * 50)
    print("FINCON SYSTEM INFORMATION")
    print("=" * 50)
    
    print("System Type: LLM-based Multi-Agent Financial Trading System")
    print("Task Type: Single Stock Trading")
    print("Target Symbols: AAPL, MSFT")
    print("Key Components:")
    print("  - News Analyst Agent")
    print("  - Technical Data Analyst Agent")
    print("  - Risk Control Agent")
    print("  - Manager Agent")
    print("  - Memory Systems (Working, Procedural, Episodic)")
    
    print("\nPerformance Summary:")
    print("  Training Period: 2022-01-03 to 2022-10-04")
    print("  Testing Period: 2022-10-05 to 2023-06-10")
    print("  Best Training Return: +1.46%")
    print("  Testing Return: -1.54%")
    print("  Sharpe Ratio: -0.41")

if __name__ == "__main__":
    success = test_fincon_components()
    if success:
        show_system_info()
    else:
        print("System test failed. Please check the error messages above.")
        sys.exit(1)