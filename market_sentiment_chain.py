"""
Main LangChain pipeline for Market Sentiment Analysis
"""
from langchain.chains import LLMChain
from langchain.schema import BaseOutputParser
from langchain.prompts import PromptTemplate
from typing import Dict, Any, Optional
import logging
import time
import json
from datetime import datetime

from stock_extractor import StockCodeExtractor
from news_fetcher import NewsFetcher
from sentiment_analyzer import SentimentAnalyzer
from mlflow_tracker import MLflowTracker
from models import MarketSentimentAnalysis

logger = logging.getLogger(__name__)

class MarketSentimentChain:
    """Main LangChain pipeline for market sentiment analysis"""
    
    def __init__(self):
        self.stock_extractor = StockCodeExtractor()
        self.news_fetcher = NewsFetcher()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.mlflow_tracker = MLflowTracker()
        
        logger.info("Initialized Market Sentiment Chain")
    
    def analyze_company(self, company_name: str) -> Dict[str, Any]:
        """
        Main method to analyze market sentiment for a company
        """
        start_time = time.time()
        run_id = None
        
        try:
            # Start MLflow tracking
            run_id = self.mlflow_tracker.start_run(company_name, "TBD")
            
            # Step 1: Extract stock code
            logger.info(f"Step 1: Extracting stock code for {company_name}")
            step_start = time.time()
            
            stock_code = self.stock_extractor.extract_stock_code(company_name)
            if not stock_code:
                raise ValueError(f"Could not find stock code for {company_name}")
            
            step_duration = time.time() - step_start
            self.mlflow_tracker.log_stock_extraction(company_name, stock_code, "multi_method", True)
            self.mlflow_tracker.log_performance_metrics("stock_extraction", step_duration, True)
            
            logger.info(f"Found stock code: {stock_code}")
            
            # Step 2: Fetch news articles
            logger.info(f"Step 2: Fetching news for {company_name} ({stock_code})")
            step_start = time.time()
            
            news_articles = self.news_fetcher.fetch_company_news(company_name, stock_code)
            if not news_articles:
                logger.warning(f"No news articles found for {company_name}")
                news_content = f"No recent news articles found for {company_name} ({stock_code})"
            else:
                news_content = self.news_fetcher.format_news_for_analysis(news_articles)
            
            step_duration = time.time() - step_start
            sources = list(set([article.source for article in news_articles]))
            self.mlflow_tracker.log_news_fetching(len(news_articles), sources, len(news_articles) > 0)
            self.mlflow_tracker.log_performance_metrics("news_fetching", step_duration, len(news_articles) > 0)
            
            logger.info(f"Fetched {len(news_articles)} news articles")
            
            # Step 3: Analyze sentiment
            logger.info(f"Step 3: Analyzing sentiment for {company_name}")
            step_start = time.time()
            
            sentiment_analysis = self.sentiment_analyzer.analyze_sentiment(
                company_name, stock_code, news_content
            )
            
            step_duration = time.time() - step_start
            self.mlflow_tracker.log_sentiment_analysis(sentiment_analysis)
            self.mlflow_tracker.log_performance_metrics("sentiment_analysis", step_duration, True)
            
            logger.info(f"Completed sentiment analysis for {company_name}")
            
            # Prepare result
            result = {
                "success": True,
                "company_name": company_name,
                "stock_code": stock_code,
                "analysis": sentiment_analysis.dict(),
                "news_articles_count": len(news_articles),
                "processing_time": time.time() - start_time,
                "timestamp": datetime.now().isoformat(),
                "mlflow_run_id": run_id
            }
            
            # End MLflow run successfully
            self.mlflow_tracker.end_run(success=True)
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing {company_name}: {str(e)}")
            
            # Log error in MLflow
            self.mlflow_tracker.log_error(
                error_type=type(e).__name__,
                error_message=str(e),
                step="main_analysis"
            )
            self.mlflow_tracker.log_performance_metrics("overall", time.time() - start_time, False)
            self.mlflow_tracker.end_run(success=False)
            
            # Return error result
            return {
                "success": False,
                "company_name": company_name,
                "error": str(e),
                "error_type": type(e).__name__,
                "processing_time": time.time() - start_time,
                "timestamp": datetime.now().isoformat(),
                "mlflow_run_id": run_id
            }
    
    def batch_analyze(self, company_names: list) -> Dict[str, Any]:
        """
        Analyze multiple companies in batch
        """
        logger.info(f"Starting batch analysis for {len(company_names)} companies")
        
        results = []
        successful_analyses = 0
        failed_analyses = 0
        
        for company_name in company_names:
            try:
                result = self.analyze_company(company_name)
                results.append(result)
                
                if result["success"]:
                    successful_analyses += 1
                else:
                    failed_analyses += 1
                    
            except Exception as e:
                logger.error(f"Error in batch analysis for {company_name}: {str(e)}")
                results.append({
                    "success": False,
                    "company_name": company_name,
                    "error": str(e),
                    "error_type": type(e).__name__
                })
                failed_analyses += 1
        
        return {
            "batch_results": results,
            "total_companies": len(company_names),
            "successful_analyses": successful_analyses,
            "failed_analyses": failed_analyses,
            "success_rate": successful_analyses / len(company_names) if company_names else 0
        }
    
    def get_analysis_history(self, limit: int = 10) -> list:
        """Get recent analysis history from MLflow"""
        return self.mlflow_tracker.get_run_history(limit)
    
    def validate_company(self, company_name: str) -> Dict[str, Any]:
        """
        Validate if a company can be analyzed (check stock code availability)
        """
        try:
            stock_code = self.stock_extractor.extract_stock_code(company_name)
            
            if stock_code:
                # Validate the ticker
                is_valid = self.stock_extractor.validate_ticker(stock_code)
                return {
                    "valid": is_valid,
                    "company_name": company_name,
                    "stock_code": stock_code,
                    "message": "Company can be analyzed" if is_valid else "Stock code found but not tradeable"
                }
            else:
                return {
                    "valid": False,
                    "company_name": company_name,
                    "stock_code": None,
                    "message": "No stock code found for this company"
                }
                
        except Exception as e:
            return {
                "valid": False,
                "company_name": company_name,
                "stock_code": None,
                "error": str(e)
            }
