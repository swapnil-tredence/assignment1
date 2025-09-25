"""
Test script to validate the setup and configuration
"""
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_environment_variables():
    """Test if required environment variables are set"""
    print("🔍 Testing Environment Variables...")
    
    required_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT", 
        "AZURE_OPENAI_DEPLOYMENT_NAME"
    ]
    
    optional_vars = [
        "AZURE_OPENAI_API_VERSION",
        "MLFLOW_TRACKING_URI",
        "BRAVE_SEARCH_API_KEY",
        "EXA_API_KEY"
    ]
    
    missing_required = []
    missing_optional = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_required.append(var)
        else:
            print(f"✅ {var}: Set")
    
    for var in optional_vars:
        if not os.getenv(var):
            missing_optional.append(var)
        else:
            print(f"✅ {var}: Set")
    
    if missing_required:
        print(f"❌ Missing required variables: {missing_required}")
        return False
    
    if missing_optional:
        print(f"⚠️  Missing optional variables: {missing_optional}")
    
    print("✅ All required environment variables are set!")
    return True

def test_imports():
    """Test if all required packages can be imported"""
    print("\n🔍 Testing Package Imports...")
    
    packages = [
        ("langchain", "LangChain"),
        ("langchain_openai", "LangChain OpenAI"),
        ("langchain_community", "LangChain Community"),
        ("openai", "OpenAI"),
        ("mlflow", "MLflow"),
        ("pydantic", "Pydantic"),
        ("yfinance", "Yahoo Finance"),
        ("requests", "Requests"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("streamlit", "Streamlit"),
        ("plotly", "Plotly")
    ]
    
    failed_imports = []
    
    for package, name in packages:
        try:
            __import__(package)
            print(f"✅ {name}: Imported successfully")
        except ImportError as e:
            print(f"❌ {name}: Import failed - {str(e)}")
            failed_imports.append(name)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {failed_imports}")
        print("Please install missing packages with: pip install -r requirements.txt")
        return False
    
    print("✅ All packages imported successfully!")
    return True

def test_components():
    """Test if main components can be initialized"""
    print("\n🔍 Testing Component Initialization...")
    
    try:
        from stock_extractor import StockCodeExtractor
        extractor = StockCodeExtractor()
        print("✅ Stock Extractor: Initialized")
        
        # Test stock extraction
        test_code = extractor.extract_stock_code("Microsoft")
        if test_code:
            print(f"✅ Stock Extraction: Found {test_code} for Microsoft")
        else:
            print("⚠️  Stock Extraction: Could not find code for Microsoft")
        
    except Exception as e:
        print(f"❌ Stock Extractor: Failed - {str(e)}")
        return False
    
    try:
        from news_fetcher import NewsFetcher
        fetcher = NewsFetcher()
        print("✅ News Fetcher: Initialized")
    except Exception as e:
        print(f"❌ News Fetcher: Failed - {str(e)}")
        return False
    
    try:
        from mlflow_tracker import MLflowTracker
        tracker = MLflowTracker()
        print("✅ MLflow Tracker: Initialized")
    except Exception as e:
        print(f"⚠️  MLflow Tracker: Failed - {str(e)} (Optional)")
    
    return True

def test_azure_connection():
    """Test Azure OpenAI connection"""
    print("\n🔍 Testing Azure OpenAI Connection...")
    
    try:
        from langchain_openai import AzureChatOpenAI
        
        llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            model_name="gpt-4o-mini",
            temperature=0.1,
            max_tokens=100
        )
        
        # Test with a simple prompt
        response = llm.invoke("Say 'Hello, World!' in exactly those words.")
        if response and response.content:
            print("✅ Azure OpenAI: Connection successful")
            print(f"   Response: {response.content}")
            return True
        else:
            print("❌ Azure OpenAI: No response received")
            return False
            
    except Exception as e:
        print(f"❌ Azure OpenAI: Connection failed - {str(e)}")
        return False

def main():
    """Run all tests"""
    print("🚀 Market Sentiment Analyzer - Setup Test")
    print("=" * 50)
    
    tests = [
        ("Environment Variables", test_environment_variables),
        ("Package Imports", test_imports),
        ("Component Initialization", test_components),
        ("Azure OpenAI Connection", test_azure_connection)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name}: Test failed with exception - {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your setup is ready.")
        print("\nNext steps:")
        print("1. Run: python main.py")
        print("2. Or start the web UI: streamlit run streamlit_app.py")
    else:
        print("⚠️  Some tests failed. Please fix the issues above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
