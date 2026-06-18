"""
Setup Validation Script
========================
Test that all components are properly installed and working.
"""

import sys
import os
from datetime import datetime

def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def test_python_version():
    """Test Python version."""
    print("\n1. Testing Python Version...")
    version = sys.version_info
    print(f"   Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("   ✅ Python version is compatible (3.8+)")
        return True
    else:
        print("   ❌ Python 3.8+ required")
        return False


def test_imports():
    """Test all required imports."""
    print("\n2. Testing Package Imports...")
    
    packages = {
        'pandas': 'pd',
        'numpy': 'np',
        'matplotlib.pyplot': 'plt',
        'seaborn': 'sns',
        'sklearn': None,
        'xgboost': 'xgb',
        'streamlit': 'st',
        'plotly': None
    }
    
    failed = []
    
    for package, alias in packages.items():
        try:
            if alias:
                exec(f"import {package} as {alias}")
            else:
                exec(f"import {package}")
            print(f"   ✅ {package}")
        except ImportError as e:
            print(f"   ❌ {package}: {e}")
            failed.append(package)
    
    if failed:
        print(f"\n   Missing packages: {', '.join(failed)}")
        print("   Run: pip install -r requirements.txt")
        return False
    else:
        print("\n   ✅ All packages installed successfully")
        return True


def test_directories():
    """Test required directories exist."""
    print("\n3. Testing Directory Structure...")
    
    directories = ['data', 'models', 'graphs', 'reports', 'src']
    
    all_exist = True
    for dir_name in directories:
        if os.path.exists(dir_name):
            print(f"   ✅ {dir_name}/")
        else:
            print(f"   ❌ {dir_name}/ - Missing!")
            all_exist = False
    
    if all_exist:
        print("\n   ✅ All directories present")
    else:
        print("\n   ❌ Some directories missing - creating them...")
        for dir_name in directories:
            os.makedirs(dir_name, exist_ok=True)
        print("   ✅ Directories created")
    
    return True


def test_source_files():
    """Test source files exist."""
    print("\n4. Testing Source Files...")
    
    files = [
        'src/data_generator.py',
        'src/preprocessing.py',
        'src/model_training.py',
        'src/evaluation.py',
        'src/hyperparameter_tuning.py',
        'src/prediction.py',
        'src/visualization.py'
    ]
    
    all_exist = True
    for file_path in files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"   ✅ {file_path} ({size} bytes)")
        else:
            print(f"   ❌ {file_path} - Missing!")
            all_exist = False
    
    if all_exist:
        print("\n   ✅ All source files present")
        return True
    else:
        print("\n   ❌ Some source files missing")
        return False


def test_module_imports():
    """Test custom module imports."""
    print("\n5. Testing Custom Module Imports...")
    
    sys.path.append('src')
    
    modules = [
        'data_generator',
        'preprocessing',
        'model_training',
        'evaluation',
        'hyperparameter_tuning',
        'prediction',
        'visualization'
    ]
    
    failed = []
    
    for module in modules:
        try:
            exec(f"import {module}")
            print(f"   ✅ {module}")
        except Exception as e:
            print(f"   ❌ {module}: {e}")
            failed.append(module)
    
    if failed:
        print(f"\n   Failed imports: {', '.join(failed)}")
        return False
    else:
        print("\n   ✅ All modules import successfully")
        return True


def test_quick_functionality():
    """Test basic functionality."""
    print("\n6. Testing Basic Functionality...")
    
    try:
        sys.path.append('src')
        from data_generator import DataGenerator
        
        print("   Testing data generation...")
        generator = DataGenerator(n_samples=10, random_state=42)
        df = generator.generate_dataset()
        
        if df is not None and len(df) == 10:
            print("   ✅ Data generation works")
        else:
            print("   ❌ Data generation failed")
            return False
        
        print("   Testing data structure...")
        expected_columns = ['Age', 'Gender', 'Income', 'Education', 
                          'Occupation', 'MaritalStatus', 'MonthlySpending',
                          'ProductInterestScore', 'WebsiteVisits', 
                          'PreviousPurchases', 'CustomerSegment', 'Purchased']
        
        if all(col in df.columns for col in expected_columns):
            print("   ✅ Data structure correct")
        else:
            print("   ❌ Data structure incorrect")
            return False
        
        print("\n   ✅ Basic functionality verified")
        return True
        
    except Exception as e:
        print(f"   ❌ Functionality test failed: {e}")
        return False


def test_streamlit():
    """Test Streamlit app exists."""
    print("\n7. Testing Streamlit App...")
    
    if os.path.exists('app.py'):
        size = os.path.getsize('app.py')
        print(f"   ✅ app.py exists ({size} bytes)")
        
        # Check if it's a valid Python file
        try:
            with open('app.py', 'r') as f:
                content = f.read()
                if 'streamlit' in content and 'def main' in content:
                    print("   ✅ App structure looks valid")
                    return True
                else:
                    print("   ⚠️  App may need review")
                    return True
        except:
            print("   ❌ Cannot read app.py")
            return False
    else:
        print("   ❌ app.py not found")
        return False


def run_all_tests():
    """Run all validation tests."""
    print_header("🧪 ML PROJECT SETUP VALIDATION")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = []
    
    # Run all tests
    results.append(("Python Version", test_python_version()))
    results.append(("Package Imports", test_imports()))
    results.append(("Directory Structure", test_directories()))
    results.append(("Source Files", test_source_files()))
    results.append(("Module Imports", test_module_imports()))
    results.append(("Basic Functionality", test_quick_functionality()))
    results.append(("Streamlit App", test_streamlit()))
    
    # Summary
    print_header("📊 TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\n{passed}/{total} tests passed")
    
    if passed == total:
        print_header("✅ ALL TESTS PASSED - READY TO RUN!")
        print("\nNext steps:")
        print("1. Run: python run_complete_pipeline.py")
        print("2. Then: streamlit run app.py")
        print("3. Open: http://localhost:8501")
        return True
    else:
        print_header("❌ SOME TESTS FAILED")
        print("\nPlease fix the issues above and run again.")
        print("\nCommon fixes:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Check Python version: python --version (need 3.8+)")
        print("3. Ensure all files are present")
        return False


if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Testing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
