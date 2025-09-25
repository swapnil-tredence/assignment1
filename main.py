"""
Market Sentiment Analyzer - Single Company Analysis
"""
import os
import sys
import json
import logging
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from market_sentiment_chain import MarketSentimentChain

def validate_environment():
    """Validate that required environment variables are set"""
    required_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT", 
        "AZURE_OPENAI_DEPLOYMENT_NAME"
    ]
    
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f"   - {var}")
        print("\nPlease set these variables in your .env file or environment")
        return False
    
    return True

def display_analysis_result(result: Dict[str, Any]):
    """Display the analysis result in a formatted way"""
    if not result["success"]:
        print(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
        return
    
    analysis = result["analysis"]
    
    print("\n" + "=" * 60)
    print("📊 ANALYSIS RESULTS")
    print("=" * 60)
    
    # Basic info
    print(f"🏢 Company: {analysis['company_name']}")
    print(f"📈 Stock Code: {analysis['stock_code']}")
    print(f"📊 Sentiment: {analysis['sentiment']}")
    print(f"🎯 Confidence Score: {analysis['confidence_score']:.2f}")
    print(f"⏱️  Processing Time: {result['processing_time']:.2f}s")
    print(f"📰 News Articles Analyzed: {result['news_articles_count']}")
    
    # Market implications
    print(f"\n📈 MARKET IMPLICATIONS:")
    print(f"{analysis['market_implications']}")
    
    # Entities
    if analysis['people_names']:
        print(f"\n👥 PEOPLE MENTIONED:")
        for person in analysis['people_names']:
            print(f"   • {person}")
    
    if analysis['other_companies_referred']:
        print(f"\n🏢 OTHER COMPANIES:")
        for company in analysis['other_companies_referred']:
            print(f"   • {company}")
    
    if analysis['places_names']:
        print(f"\n🌍 PLACES MENTIONED:")
        for place in analysis['places_names']:
            print(f"   • {place}")
    
    if analysis['related_industries']:
        print(f"\n🏭 RELATED INDUSTRIES:")
        for industry in analysis['related_industries']:
            print(f"   • {industry}")
    
    # News summary
    print(f"\n📰 NEWS SUMMARY:")
    print(f"{analysis['newsdesc']}")

def save_result(result: Dict[str, Any], company_name: str):
    """Save the analysis result to a JSON file"""
    try:
        output_file = f"analysis_{company_name.lower().replace(' ', '_').replace('.', '')}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n💾 Detailed results saved to: {output_file}")
        return output_file
    except Exception as e:
        print(f"⚠️  Could not save results to file: {str(e)}")
        return None

def get_company_input():
    """Get company name from user input"""
    print("\n" + "=" * 60)
    print("📊 MARKET SENTIMENT ANALYZER")
    print("=" * 60)
    print("Analyze market sentiment for any company using AI-powered news analysis")
    print("\nExample companies: Microsoft, Apple Inc, Tesla, NVIDIA, Google, Amazon")
    
    while True:
        company_name = input("\n🏢 Enter company name (or 'quit' to exit): ").strip()
        
        if company_name.lower() in ['quit', 'exit', 'q']:
            return None
        
        if company_name:
            return company_name
        else:
            print("❌ Please enter a valid company name")

def show_analysis_history(chain: MarketSentimentChain):
    """Show recent analysis history"""
    try:
        history = chain.get_analysis_history(5)
        if history:
            print("\n" + "=" * 60)
            print("📅 RECENT ANALYSIS HISTORY")
            print("=" * 60)
            for run in history:
                print(f"📅 {run['start_time']} | {run['company_name']} ({run['stock_code']}) | {run['sentiment']} | Confidence: {run['confidence_score']:.2f}")
        else:
            print("\n📅 No analysis history available")
    except Exception as e:
        print(f"⚠️  Could not retrieve history: {str(e)}")

def main():
    """Main function to run the sentiment analyzer"""
    
    # Validate environment
    if not validate_environment():
        return
    
    # Initialize the chain
    try:
        print("🔄 Initializing Market Sentiment Chain...")
        chain = MarketSentimentChain()
        print("✅ Market Sentiment Chain initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize chain: {str(e)}")
        return
    
    # Main loop
    while True:
        try:
            # Get company input
            company_name = get_company_input()
            if company_name is None:
                break
            
            print(f"\n🔄 Analyzing: {company_name}")
            print("-" * 40)
            
            # Validate company first
            print("🔍 Validating company...")
            validation = chain.validate_company(company_name)
            if not validation["valid"]:
                print(f"❌ Cannot analyze {company_name}: {validation.get('message', 'Unknown error')}")
                print("💡 Try a different company name or check the spelling")
                continue
            
            print(f"✅ Found stock code: {validation['stock_code']}")
            
            # Run analysis
            print("🔄 Fetching news and analyzing sentiment...")
            result = chain.analyze_company(company_name)
            
            # Display results
            display_analysis_result(result)
            
            # Save results
            if result["success"]:
                save_result(result, company_name)
            
            # Ask if user wants to analyze another company
            while True:
                continue_choice = input("\n🔄 Analyze another company? (y/n): ").strip().lower()
                if continue_choice in ['y', 'yes']:
                    break
                elif continue_choice in ['n', 'no']:
                    show_analysis_history(chain)
                    print("\n👋 Thank you for using Market Sentiment Analyzer!")
                    return
                else:
                    print("Please enter 'y' for yes or 'n' for no")
                    
        except KeyboardInterrupt:
            print("\n\n👋 Analysis interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {str(e)}")
            print("Please try again or contact support if the issue persists")

if __name__ == "__main__":
    main()
