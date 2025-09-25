"""
Streamlit UI for the Market Sentiment Analyzer
"""
import streamlit as st
import json
import time
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Any, List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from market_sentiment_chain import MarketSentimentChain

# Page configuration
st.set_page_config(
    page_title="Market Sentiment Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_chain():
    """Initialize the market sentiment chain (cached)"""
    try:
        return MarketSentimentChain()
    except Exception as e:
        st.error(f"Failed to initialize the sentiment analyzer: {str(e)}")
        return None

def get_sentiment_color(sentiment: str) -> str:
    """Get color class for sentiment"""
    if sentiment.lower() == "positive":
        return "sentiment-positive"
    elif sentiment.lower() == "negative":
        return "sentiment-negative"
    else:
        return "sentiment-neutral"

def display_analysis_result(result: Dict[str, Any]):
    """Display analysis result in a formatted way"""
    if not result["success"]:
        st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
        return
    
    analysis = result["analysis"]
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Sentiment", analysis["sentiment"])
    
    with col2:
        st.metric("Confidence Score", f"{analysis['confidence_score']:.2f}")
    
    with col3:
        st.metric("News Articles", result["news_articles_count"])
    
    with col4:
        st.metric("Processing Time", f"{result['processing_time']:.2f}s")
    
    # Sentiment visualization
    st.subheader("📊 Sentiment Analysis")
    
    sentiment_score = 1.0 if analysis["sentiment"] == "Positive" else -1.0 if analysis["sentiment"] == "Negative" else 0.0
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = sentiment_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Sentiment Score"},
        delta = {'reference': 0},
        gauge = {
            'axis': {'range': [-1, 1]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [-1, -0.3], 'color': "lightgray"},
                {'range': [-0.3, 0.3], 'color': "gray"},
                {'range': [0.3, 1], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0
            }
        }
    ))
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed information
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏢 Company Information")
        st.write(f"**Company:** {analysis['company_name']}")
        st.write(f"**Stock Code:** {analysis['stock_code']}")
        st.write(f"**Sentiment:** <span class='{get_sentiment_color(analysis['sentiment'])}'>{analysis['sentiment']}</span>", unsafe_allow_html=True)
        st.write(f"**Confidence:** {analysis['confidence_score']:.2f}")
        
        st.subheader("📈 Market Implications")
        st.write(analysis['market_implications'])
    
    with col2:
        st.subheader("👥 People Mentioned")
        if analysis['people_names']:
            for person in analysis['people_names']:
                st.write(f"• {person}")
        else:
            st.write("No people mentioned")
        
        st.subheader("🏢 Other Companies")
        if analysis['other_companies_referred']:
            for company in analysis['other_companies_referred']:
                st.write(f"• {company}")
        else:
            st.write("No other companies mentioned")
        
        st.subheader("🌍 Places Mentioned")
        if analysis['places_names']:
            for place in analysis['places_names']:
                st.write(f"• {place}")
        else:
            st.write("No places mentioned")
    
    # News summary
    st.subheader("📰 News Summary")
    st.write(analysis['newsdesc'])

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Market Sentiment Analyzer</h1>', unsafe_allow_html=True)
    st.markdown("Analyze market sentiment using AI-powered news analysis and LangChain")
    
    # Initialize chain
    chain = initialize_chain()
    if chain is None:
        st.stop()
    
    # Sidebar
    st.sidebar.header("🔧 Configuration")
    
    # Company input
    company_name = st.sidebar.text_input(
        "Company Name",
        value="Microsoft",
        help="Enter the name of the company to analyze"
    )
    
    # Analysis options
    st.sidebar.subheader("Analysis Options")
    show_detailed_output = st.sidebar.checkbox("Show Detailed JSON Output", value=False)
    validate_first = st.sidebar.checkbox("Validate Company First", value=True)
    
    # Quick analysis buttons
    st.sidebar.subheader("Quick Analysis")
    quick_companies = ["Apple Inc", "Tesla", "NVIDIA", "Google", "Amazon"]
    
    for company in quick_companies:
        if st.sidebar.button(f"Analyze {company}"):
            company_name = company
    
    # Main content
    if st.button("🚀 Analyze Market Sentiment", type="primary"):
        if not company_name:
            st.error("Please enter a company name")
            return
        
        # Validate company first if requested
        if validate_first:
            with st.spinner("Validating company..."):
                validation = chain.validate_company(company_name)
                if not validation["valid"]:
                    st.error(f"Cannot analyze {company_name}: {validation.get('message', 'Unknown error')}")
                    return
                else:
                    st.success(f"✅ Found stock code: {validation['stock_code']}")
        
        # Run analysis
        with st.spinner(f"Analyzing {company_name}..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Simulate progress updates
            progress_bar.progress(25)
            status_text.text("Extracting stock code...")
            time.sleep(0.5)
            
            progress_bar.progress(50)
            status_text.text("Fetching news articles...")
            time.sleep(0.5)
            
            progress_bar.progress(75)
            status_text.text("Analyzing sentiment...")
            time.sleep(0.5)
            
            # Run actual analysis
            result = chain.analyze_company(company_name)
            
            progress_bar.progress(100)
            status_text.text("Analysis complete!")
            time.sleep(0.5)
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
        
        # Display results
        if result["success"]:
            st.success("✅ Analysis completed successfully!")
            display_analysis_result(result)
            
            # Show detailed JSON if requested
            if show_detailed_output:
                st.subheader("📋 Detailed JSON Output")
                st.json(result)
        else:
            st.error(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
    
    # Analysis history
    st.sidebar.subheader("📊 Analysis History")
    try:
        history = chain.get_analysis_history(10)
        if history:
            for run in history:
                st.sidebar.write(f"**{run['company_name']}** ({run['stock_code']})")
                st.sidebar.write(f"Sentiment: {run['sentiment']} | Confidence: {run['confidence_score']:.2f}")
                st.sidebar.write("---")
        else:
            st.sidebar.write("No analysis history available")
    except Exception as e:
        st.sidebar.error(f"Could not load history: {str(e)}")
    
    # Batch analysis section
    st.subheader("📈 Batch Analysis")
    
    batch_companies = st.text_area(
        "Enter company names (one per line)",
        value="Microsoft\nApple Inc\nTesla\nNVIDIA",
        height=100
    )
    
    if st.button("🔄 Run Batch Analysis"):
        companies = [name.strip() for name in batch_companies.split('\n') if name.strip()]
        
        if not companies:
            st.error("Please enter at least one company name")
            return
        
        with st.spinner(f"Analyzing {len(companies)} companies..."):
            batch_result = chain.batch_analyze(companies)
        
        # Display batch results
        st.subheader("📊 Batch Analysis Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Companies", batch_result["total_companies"])
        with col2:
            st.metric("Successful", batch_result["successful_analyses"])
        with col3:
            st.metric("Success Rate", f"{batch_result['success_rate']:.1%}")
        
        # Results table
        results_data = []
        for result in batch_result["batch_results"]:
            if result["success"]:
                analysis = result["analysis"]
                results_data.append({
                    "Company": result["company_name"],
                    "Stock Code": result["stock_code"],
                    "Sentiment": analysis["sentiment"],
                    "Confidence": f"{analysis['confidence_score']:.2f}",
                    "News Articles": result["news_articles_count"],
                    "Processing Time": f"{result['processing_time']:.2f}s"
                })
            else:
                results_data.append({
                    "Company": result["company_name"],
                    "Stock Code": "N/A",
                    "Sentiment": "Failed",
                    "Confidence": "N/A",
                    "News Articles": "N/A",
                    "Processing Time": "N/A"
                })
        
        if results_data:
            df = pd.DataFrame(results_data)
            st.dataframe(df, use_container_width=True)
            
            # Sentiment distribution chart
            successful_results = [r for r in batch_result["batch_results"] if r["success"]]
            if successful_results:
                sentiment_counts = {}
                for result in successful_results:
                    sentiment = result["analysis"]["sentiment"]
                    sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
                
                fig = px.pie(
                    values=list(sentiment_counts.values()),
                    names=list(sentiment_counts.keys()),
                    title="Sentiment Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
