# Market Sentiment Analyzer Using LangChain

A comprehensive AI-powered pipeline that analyzes market sentiment for companies using LangChain, Azure OpenAI GPT-4o, and MLflow for monitoring and tracing.

## Features

- **Stock Code Extraction**: Automatically finds stock tickers using multiple methods (Yahoo Finance, static lookup)
- **News Aggregation**: Fetches recent news from multiple sources (Yahoo Finance, Brave Search, Exa Search)
- **AI Sentiment Analysis**: Uses Azure OpenAI GPT-4o for intelligent sentiment classification
- **Structured Output**: Returns standardized JSON with sentiment, entities, and market implications
- **MLflow Integration**: Complete tracing, prompt debugging, and performance monitoring
- **Streamlit UI**: Beautiful web interface for interactive analysis
- **Batch Processing**: Analyze multiple companies simultaneously

## Requirements

- Python 3.10+
- Azure OpenAI API access
- MLflow (optional, for tracking)
- Internet connection for news fetching

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd market-sentiment-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Create a `.env` file in the project root:
   ```env
   # Azure OpenAI Configuration (Required)
   AZURE_OPENAI_API_KEY=your_azure_openai_api_key_here
   AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
   AZURE_OPENAI_API_VERSION=2024-02-15-preview
   AZURE_OPENAI_DEPLOYMENT_NAME=your-deployment-name

   # MLflow Configuration (Optional)
   MLFLOW_TRACKING_URI=http://localhost:5000
   MLFLOW_EXPERIMENT_NAME=market-sentiment-analyzer

   # Search API Keys (Optional - for enhanced news search)
   BRAVE_SEARCH_API_KEY=your_brave_search_api_key_here
   EXA_API_KEY=your_exa_api_key_here
   ```

## Azure OpenAI Setup

1. **Create Azure OpenAI Resource**
   - Go to [Azure Portal](https://portal.azure.com)
   - Create a new "Azure OpenAI" resource
   - Note your endpoint URL and API key

2. **Deploy GPT-4o Model**
   - In your Azure OpenAI resource, go to "Model deployments"
   - Deploy either `gpt-4o` or `gpt-4o-mini`
   - Note the deployment name

3. **Configure Environment**
   - Update your `.env` file with the correct values
   - Ensure your deployment name matches the one in Azure

## Usage

### Command Line Interface

```bash
python main.py
```

This will analyze several example companies and save results to JSON files.

### Streamlit Web Interface

```bash
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501` for the interactive interface.

### Programmatic Usage

```python
from market_sentiment_chain import MarketSentimentChain

# Initialize the chain
chain = MarketSentimentChain()

# Analyze a single company
result = chain.analyze_company("Microsoft")

# Analyze multiple companies
companies = ["Apple Inc", "Tesla", "NVIDIA"]
batch_result = chain.batch_analyze(companies)

# Get analysis history
history = chain.get_analysis_history(10)
```

## 📊 Output Format

The analyzer returns structured JSON with the following format:

```json
{
  "success": true,
  "company_name": "Microsoft",
  "stock_code": "MSFT",
  "analysis": {
    "company_name": "Microsoft",
    "stock_code": "MSFT",
    "newsdesc": "Summary of recent news articles...",
    "sentiment": "Positive",
    "people_names": ["Satya Nadella", "Bill Gates"],
    "places_names": ["Redmond", "Seattle"],
    "other_companies_referred": ["OpenAI", "Google"],
    "related_industries": ["Cloud Computing", "AI"],
    "market_implications": "Positive outlook due to strong cloud growth...",
    "confidence_score": 0.85
  },
  "news_articles_count": 8,
  "processing_time": 12.34,
  "timestamp": "2024-01-15T10:30:00",
  "mlflow_run_id": "abc123..."
}
```

## 🔍 MLflow Monitoring

### Starting MLflow Server

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

### Viewing Results

1. Open MLflow UI: `http://localhost:5000`
2. Navigate to the "market-sentiment-analyzer" experiment
3. View runs, metrics, and artifacts

### Key Metrics Tracked

- **Sentiment Score**: -1 (Negative) to +1 (Positive)
- **Confidence Score**: 0.0 to 1.0
- **Processing Time**: For each step and overall
- **Token Usage**: Prompt and completion tokens
- **Success Rates**: For each component

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Company Name  │───▶│  Stock Extractor │───▶│   Stock Code    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐             ▼
│  News Articles  │◀───│   News Fetcher   │◀───┌─────────────────┐
└─────────────────┘    └──────────────────┘    │  Multiple APIs  │
         │                                       │ (Yahoo, Brave,  │
         ▼                                       │     Exa)        │
┌─────────────────┐    ┌──────────────────┐    └─────────────────┘
│ Sentiment JSON  │◀───│ Sentiment Analyzer│◀───┌─────────────────┐
└─────────────────┘    └──────────────────┘    │   GPT-4o LLM    │
         │                                       └─────────────────┘
         ▼
┌─────────────────┐
│  MLflow Tracking│
└─────────────────┘
```

## 📁 Project Structure

```
market-sentiment-analyzer/
├── config.py                 # Configuration settings
├── models.py                 # Pydantic data models
├── stock_extractor.py        # Stock code extraction logic
├── news_fetcher.py          # News aggregation from multiple sources
├── sentiment_analyzer.py    # GPT-4o sentiment analysis
├── mlflow_tracker.py        # MLflow integration
├── market_sentiment_chain.py # Main LangChain pipeline
├── main.py                  # Command-line interface
├── streamlit_app.py         # Web UI
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🧪 Testing

### Sample Companies

The system includes a comprehensive lookup table for major companies:

- **Tech Giants**: Apple, Microsoft, Google, Amazon, Meta, Tesla, NVIDIA
- **Financial**: JPMorgan, Bank of America, Goldman Sachs, Visa, Mastercard
- **Retail**: Walmart, Target, Home Depot, Costco
- **Healthcare**: Johnson & Johnson, Pfizer, Moderna
- **And many more...**

### Validation

Before analysis, the system validates:
- Stock code existence
- Ticker tradeability
- News availability

## 🔧 Configuration Options

### Model Settings

```python
# In config.py
DEFAULT_MODEL = "gpt-4o-mini"  # or "gpt-4o"
MAX_TOKENS = 2000
TEMPERATURE = 0.1
```

### News Settings

```python
MAX_NEWS_ARTICLES = 10
NEWS_LOOKBACK_DAYS = 7
```

## 🚨 Troubleshooting

### Common Issues

1. **Azure OpenAI API Errors**
   - Verify API key and endpoint
   - Check deployment name
   - Ensure model is deployed

2. **No News Found**
   - Check internet connection
   - Verify company name spelling
   - Try different company names

3. **MLflow Connection Issues**
   - Ensure MLflow server is running
   - Check tracking URI configuration
   - Verify network connectivity

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📈 Performance

### Typical Processing Times

- **Stock Extraction**: 1-2 seconds
- **News Fetching**: 3-5 seconds
- **Sentiment Analysis**: 5-10 seconds
- **Total**: 10-20 seconds per company

### Optimization Tips

- Use `gpt-4o-mini` for faster, cheaper analysis
- Limit `MAX_NEWS_ARTICLES` for faster processing
- Cache results for repeated analyses

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **LangChain** for the powerful chain framework
- **Azure OpenAI** for the GPT-4o model
- **MLflow** for experiment tracking
- **Streamlit** for the web interface
- **Yahoo Finance** for financial data

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs for error details
3. Open an issue on GitHub
4. Contact the development team

---

**Happy Analyzing! 📊🚀**
