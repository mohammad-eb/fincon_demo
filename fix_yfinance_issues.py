"""
Script to fix yfinance issues in FINCON system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import subprocess
import logging
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger("fix_yfinance")

def upgrade_yfinance():
    """Upgrade yfinance to the latest version."""
    print("Attempting to upgrade yfinance...")
    
    try:
        # Try to upgrade yfinance
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "--upgrade", "yfinance"
        ], capture_output=True, text=True, check=True)
        
        print("yfinance upgrade output:")
        print(result.stdout)
        if result.stderr:
            print("Errors during upgrade:")
            print(result.stderr)
            
        print("[SUCCESS] yfinance upgraded successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[FAILED] Error upgrading yfinance: {e}")
        print(f"Error output: {e.stderr}")
        return False
    except Exception as e:
        print(f"[FAILED] Unexpected error during yfinance upgrade: {e}")
        return False

def install_alternative_libraries():
    """Install alternative libraries that might help."""
    print("Installing alternative libraries...")
    
    libraries = [
        "alpha-vantage",
        "requests",
        "pandas-datareader"
    ]
    
    for lib in libraries:
        try:
            print(f"Installing {lib}...")
            result = subprocess.run([
                sys.executable, "-m", "pip", "install", lib
            ], capture_output=True, text=True, check=True)
            
            print(f"[SUCCESS] {lib} installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"[FAILED] Error installing {lib}: {e}")
        except Exception as e:
            print(f"[FAILED] Unexpected error installing {lib}: {e}")

def fix_yfinance_issues():
    """Main function to fix yfinance issues."""
    print("="*70)
    print("FIXING YFINANCE ISSUES IN FINCON SYSTEM")
    print("="*70)
    
    # Step 1: Upgrade yfinance
    print("\nStep 1: Upgrading yfinance...")
    yfinance_upgraded = upgrade_yfinance()
    
    # Step 2: Install alternative libraries
    print("\nStep 2: Installing alternative libraries...")
    install_alternative_libraries()
    
    # Step 3: Provide configuration recommendations
    print("\nStep 3: Configuration recommendations...")
    print("Recommendations to fix yfinance issues:")
    print("1. Use a VPN if you're in a region with restricted access to Yahoo Finance")
    print("2. Try using alternative data sources (Alpha Vantage, Quandl, etc.)")
    print("3. Implement rate limiting and retry mechanisms in data fetching")
    print("4. Use caching more aggressively to reduce API calls")
    print("5. Consider using a proxy or different network connection")
    
    # Step 4: Provide code replacement instructions
    print("\nStep 4: Code replacement options...")
    print("Option A: Replace utils/data_utils.py with the fixed version")
    print("Option B: Use utils/data_utils_alternative.py for Alpha Vantage support")
    print("Option C: Use utils/data_utils_fixed.py with improved error handling")
    
    # Step 5: Test the fixes
    print("\nStep 5: Testing the fixes...")
    test_fixes()
    
    print("\n" + "="*70)
    print("YFINANCE FIX PROCESS COMPLETED")
    print("="*70)
    
    if yfinance_upgraded:
        print("[SUCCESS] yfinance was upgraded. Test with real data now.")
    else:
        print("[WARNING] yfinance upgrade failed. Consider using alternative approaches.")

def test_fixes():
    """Test if the fixes worked."""
    print("Testing if fixes resolved the issues...")
    
    try:
        import yfinance as yf
        print("[SUCCESS] yfinance imported successfully")
        
        # Test a simple download
        print("Testing simple download...")
        data = yf.download("AAPL", period="5d", progress=False)
        if len(data) > 0:
            print(f"[SUCCESS] Downloaded {len(data)} rows of data")
        else:
            print("[WARNING] Download returned empty data")
            
    except Exception as e:
        print(f"[FAILED] Error testing yfinance: {e}")
        print("Consider using alternative data sources.")

def create_config_file():
    """Create a configuration file for alternative data sources."""
    config = {
        "data_source": "yfinance",  # Options: yfinance, alpha_vantage, synthetic
        "alpha_vantage_api_key": "YOUR_API_KEY_HERE",
        "cache_enabled": True,
        "cache_directory": "./data/cache",
        "retry_attempts": 3,
        "retry_delay": 1,
        "use_synthetic_data": False
    }
    
    try:
        with open("fincon_data_config.json", "w") as f:
            json.dump(config, f, indent=2)
        print("[SUCCESS] Created configuration file: fincon_data_config.json")
        print("Edit this file to configure alternative data sources.")
    except Exception as e:
        print(f"[FAILED] Error creating config file: {e}")

def main():
    """Main function."""
    print("Starting yfinance issue fixing process...")
    fix_yfinance_issues()
    create_config_file()
    print("\nNext steps:")
    print("1. Test the system with real data")
    print("2. If issues persist, use the alternative data utilities")
    print("3. Configure the fincon_data_config.json file for your preferences")

if __name__ == "__main__":
    main()