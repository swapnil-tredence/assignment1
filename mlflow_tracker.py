"""
MLflow integration for tracing, prompt debugging, and monitoring
"""
import mlflow
import mlflow.langchain
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional, List
import json
import logging
from datetime import datetime
from config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
from models import MarketSentimentAnalysis

logger = logging.getLogger(__name__)

class MLflowTracker:
    """MLflow integration for tracking and monitoring"""
    
    def __init__(self):
        self.client = None
        self.experiment_id = None
        self.run_id = None
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            # Set tracking URI
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            
            # Create or get experiment
            try:
                experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
                if experiment is None:
                    self.experiment_id = mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)
                    logger.info(f"Created new MLflow experiment: {MLFLOW_EXPERIMENT_NAME}")
                else:
                    self.experiment_id = experiment.experiment_id
                    logger.info(f"Using existing MLflow experiment: {MLFLOW_EXPERIMENT_NAME}")
            except Exception as e:
                logger.warning(f"Could not setup MLflow experiment: {str(e)}")
                self.experiment_id = None
            
            # Initialize client
            self.client = MlflowClient()
            
        except Exception as e:
            logger.error(f"Failed to setup MLflow: {str(e)}")
            self.client = None
            self.experiment_id = None
    
    def start_run(self, company_name: str, stock_code: str) -> str:
        """Start a new MLflow run"""
        if not self.experiment_id:
            logger.warning("MLflow not properly configured, skipping run tracking")
            return None
        
        try:
            with mlflow.start_run(experiment_id=self.experiment_id) as run:
                self.run_id = run.info.run_id
                
                # Log run parameters
                mlflow.log_param("company_name", company_name)
                mlflow.log_param("stock_code", stock_code)
                mlflow.log_param("timestamp", datetime.now().isoformat())
                mlflow.log_param("model", "gpt-4o-mini")
                
                logger.info(f"Started MLflow run: {self.run_id}")
                return self.run_id
                
        except Exception as e:
            logger.error(f"Failed to start MLflow run: {str(e)}")
            return None
    
    def log_stock_extraction(self, company_name: str, stock_code: str, method: str, success: bool):
        """Log stock code extraction step"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_metric("stock_extraction_success", 1 if success else 0)
            mlflow.log_param("extraction_method", method)
            mlflow.log_param("extracted_stock_code", stock_code)
            
            logger.debug(f"Logged stock extraction: {company_name} -> {stock_code}")
            
        except Exception as e:
            logger.error(f"Failed to log stock extraction: {str(e)}")
    
    def log_news_fetching(self, news_count: int, sources: List[str], success: bool):
        """Log news fetching step"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_metric("news_articles_fetched", news_count)
            mlflow.log_metric("news_fetching_success", 1 if success else 0)
            mlflow.log_param("news_sources", json.dumps(sources))
            
            logger.debug(f"Logged news fetching: {news_count} articles from {sources}")
            
        except Exception as e:
            logger.error(f"Failed to log news fetching: {str(e)}")
    
    def log_sentiment_analysis(self, analysis: MarketSentimentAnalysis, prompt_tokens: int = None, 
                              completion_tokens: int = None, total_tokens: int = None):
        """Log sentiment analysis results"""
        if not self.run_id:
            return
        
        try:
            # Log sentiment metrics
            sentiment_score = 1.0 if analysis.sentiment.value == "Positive" else -1.0 if analysis.sentiment.value == "Negative" else 0.0
            mlflow.log_metric("sentiment_score", sentiment_score)
            mlflow.log_metric("confidence_score", analysis.confidence_score)
            mlflow.log_metric("entities_count", len(analysis.people_names) + len(analysis.places_names) + len(analysis.other_companies_referred))
            
            # Log parameters
            mlflow.log_param("sentiment", analysis.sentiment.value)
            mlflow.log_param("people_mentioned", json.dumps(analysis.people_names))
            mlflow.log_param("places_mentioned", json.dumps(analysis.places_names))
            mlflow.log_param("companies_mentioned", json.dumps(analysis.other_companies_referred))
            mlflow.log_param("industries", json.dumps(analysis.related_industries))
            
            # Log token usage if available
            if prompt_tokens:
                mlflow.log_metric("prompt_tokens", prompt_tokens)
            if completion_tokens:
                mlflow.log_metric("completion_tokens", completion_tokens)
            if total_tokens:
                mlflow.log_metric("total_tokens", total_tokens)
            
            # Log the full analysis as JSON
            analysis_dict = analysis.dict()
            mlflow.log_text(json.dumps(analysis_dict, indent=2), "sentiment_analysis.json")
            
            logger.debug(f"Logged sentiment analysis for {analysis.company_name}")
            
        except Exception as e:
            logger.error(f"Failed to log sentiment analysis: {str(e)}")
    
    def log_prompt_debugging(self, prompt: str, response: str, model: str):
        """Log prompt and response for debugging"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_text(prompt, "prompt.txt")
            mlflow.log_text(response, "response.txt")
            mlflow.log_param("debug_model", model)
            
            logger.debug("Logged prompt debugging information")
            
        except Exception as e:
            logger.error(f"Failed to log prompt debugging: {str(e)}")
    
    def log_error(self, error_type: str, error_message: str, step: str):
        """Log errors that occur during processing"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_metric("error_occurred", 1)
            mlflow.log_param("error_type", error_type)
            mlflow.log_param("error_step", step)
            mlflow.log_text(error_message, "error_log.txt")
            
            logger.debug(f"Logged error: {error_type} in {step}")
            
        except Exception as e:
            logger.error(f"Failed to log error: {str(e)}")
    
    def log_performance_metrics(self, step: str, duration: float, success: bool):
        """Log performance metrics for each step"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_metric(f"{step}_duration_seconds", duration)
            mlflow.log_metric(f"{step}_success", 1 if success else 0)
            
            logger.debug(f"Logged performance metrics for {step}: {duration}s")
            
        except Exception as e:
            logger.error(f"Failed to log performance metrics: {str(e)}")
    
    def end_run(self, success: bool = True):
        """End the current MLflow run"""
        if not self.run_id:
            return
        
        try:
            mlflow.log_metric("overall_success", 1 if success else 0)
            mlflow.log_param("run_end_time", datetime.now().isoformat())
            
            logger.info(f"Ended MLflow run: {self.run_id}")
            self.run_id = None
            
        except Exception as e:
            logger.error(f"Failed to end MLflow run: {str(e)}")
    
    def get_run_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent run history"""
        if not self.experiment_id:
            return []
        
        try:
            runs = self.client.search_runs(
                experiment_ids=[self.experiment_id],
                max_results=limit,
                order_by=["start_time DESC"]
            )
            
            run_history = []
            for run in runs:
                run_info = {
                    "run_id": run.info.run_id,
                    "start_time": run.info.start_time,
                    "status": run.info.status,
                    "company_name": run.data.params.get("company_name", "Unknown"),
                    "stock_code": run.data.params.get("stock_code", "Unknown"),
                    "sentiment": run.data.params.get("sentiment", "Unknown"),
                    "confidence_score": run.data.metrics.get("confidence_score", 0.0)
                }
                run_history.append(run_info)
            
            return run_history
            
        except Exception as e:
            logger.error(f"Failed to get run history: {str(e)}")
            return []
