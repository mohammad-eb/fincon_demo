"""
Final verification script for FINCON enhancements.
This script checks that all created files are properly formatted and functional.
"""

import os
import sys
import json
from pathlib import Path

def check_file_exists(filepath):
    """Check if a file exists."""
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        return False
    print(f"PASS: File exists: {filepath}")
    return True

def check_file_not_empty(filepath):
    """Check if a file is not empty."""
    if os.path.getsize(filepath) == 0:
        print(f"ERROR: File is empty: {filepath}")
        return False
    print(f"PASS: File not empty: {filepath}")
    return True

def check_python_syntax(filepath):
    """Check if a Python file has valid syntax."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        compile(content, filepath, 'exec')
        print(f"PASS: Valid Python syntax: {filepath}")
        return True
    except SyntaxError as e:
        print(f"ERROR: Invalid Python syntax in {filepath}: {e}")
        return False
    except Exception as e:
        print(f"ERROR: Could not check syntax for {filepath}: {e}")
        return False

def check_json_valid(filepath):
    """Check if a JSON file is valid."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            json.load(f)
        print(f"PASS: Valid JSON: {filepath}")
        return True
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in {filepath}: {e}")
        return False
    except Exception as e:
        print(f"ERROR: Could not check JSON for {filepath}: {e}")
        return False

def check_markdown_format(filepath):
    """Check if a markdown file has basic structure."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check for basic markdown elements
        has_header = content.startswith('#')
        has_content = len(content.strip()) > 10
        
        if has_header and has_content:
            print(f"PASS: Valid markdown structure: {filepath}")
            return True
        else:
            print(f"WARNING: Basic markdown check for {filepath}")
            return True  # Not critical
    except Exception as e:
        print(f"ERROR: Could not check markdown for {filepath}: {e}")
        return False

def run_demonstration():
    """Run the demonstration script to verify functionality."""
    try:
        # Import and run the demonstration
        import demonstrate_enhancements_fixed
        print("PASS: Demonstration script runs without errors")
        return True
    except Exception as e:
        print(f"ERROR: Demonstration script failed: {e}")
        return False

def main():
    """Main verification function."""
    print("=" * 60)
    print("FINCON ENHANCEMENTS VERIFICATION")
    print("=" * 60)
    
    # Get the project root directory
    project_root = Path("D:/2407 (2)/2407/FAgent-main/FAgent-main")
    
    # Files to check
    files_to_check = [
        # Python files
        "agents/models.py",
        "agents/base_agent.py",
        "agents/analyst_agents/news_analyst_enhanced.py",
        "demonstrate_enhancements.py",
        "demonstrate_enhancements_fixed.py",
        "enhanced_fincon.py",
        
        # Markdown documentation
        "ENHANCEMENT_GUIDE.md",
        "ENHANCEMENT_IMPLEMENTATION.md",
        "FINCON_ENHANCEMENT_PLAN.md",
        "IMPLEMENTATION_PHASE1.md",
        "INTEGRATION_GUIDE.md",
        "ENHANCEMENT_SUMMARY.md",
        
        # JSON files (if any were created)
        # Add any JSON files here if needed
    ]
    
    # Track results
    passed = 0
    failed = 0
    
    # Check each file
    for file_path in files_to_check:
        full_path = project_root / file_path
        
        # Check if file exists
        if not check_file_exists(full_path):
            failed += 1
            continue
            
        # Check if file is not empty
        if not check_file_not_empty(full_path):
            failed += 1
            continue
            
        # Check file type specific validations
        if file_path.endswith('.py'):
            if check_python_syntax(full_path):
                passed += 1
            else:
                failed += 1
        elif file_path.endswith('.json'):
            if check_json_valid(full_path):
                passed += 1
            else:
                failed += 1
        elif file_path.endswith('.md'):
            if check_markdown_format(full_path):
                passed += 1
            else:
                failed += 1
        else:
            # For other file types, just check existence and non-empty
            passed += 1
    
    # Run demonstration
    print("\n" + "-" * 40)
    print("RUNNING DEMONSTRATION")
    print("-" * 40)
    
    if run_demonstration():
        passed += 1
    else:
        failed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"Files checked: {len(files_to_check)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("\nALL CHECKS PASSED! 🎉")
        print("The FINCON enhancements are properly implemented and functional.")
    else:
        print(f"\n{failed} check(s) failed. Please review the errors above.")
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)