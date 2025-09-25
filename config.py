"""
Configuration settings for the Market Sentiment Analyzer
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

# MLflow Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "market-sentiment-analyzer")

# Search API Keys (Optional)
BRAVE_SEARCH_API_KEY = os.getenv("BRAVE_SEARCH_API_KEY")
EXA_API_KEY = os.getenv("EXA_API_KEY")

# Model Configuration
DEFAULT_MODEL = "gpt-4o-mini"  # Use gpt-4o for better results, gpt-4o-mini for cost efficiency
MAX_TOKENS = 2000
TEMPERATURE = 0.1

# News Configuration
MAX_NEWS_ARTICLES = 10
NEWS_LOOKBACK_DAYS = 7
