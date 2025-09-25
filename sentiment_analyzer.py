"""
Sentiment analysis using Azure OpenAI GPT-4o with structured output
"""
from langchain_openai import AzureChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.schema import HumanMessage
from typing import List, Dict, Any
import logging
from models import MarketSentimentAnalysis, SentimentType
from config import (
    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, 
    AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT_NAME,
    DEFAULT_MODEL, MAX_TOKENS, TEMPERATURE
)

logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Analyze market sentiment using GPT-4o with structured output"""
    
    def __init__(self):
        self.llm = self._initialize_llm()
        self.output_parser = PydanticOutputParser(pydantic_object=MarketSentimentAnalysis)
        self.prompt_template = self._create_prompt_template()
    
    def _initialize_llm(self) -> AzureChatOpenAI:
        """Initialize Azure OpenAI LLM"""
        try:
            llm = AzureChatOpenAI(
                azure_deployment=AZURE_OPENAI_DEPLOYMENT_NAME,
                api_version=AZURE_OPENAI_API_VERSION,
                azure_endpoint=AZURE_OPENAI_ENDPOINT,
                api_key=AZURE_OPENAI_API_KEY,
                model_name=DEFAULT_MODEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS
            )
            logger.info(f"Initialized Azure OpenAI LLM with model {DEFAULT_MODEL}")
            return llm
        except Exception as e:
            logger.error(f"Failed to initialize Azure OpenAI LLM: {str(e)}")
            raise
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create the prompt template for sentiment analysis"""
        
        system_prompt = """You are a financial analyst expert specializing in market sentiment analysis. 
        Your task is to analyze news articles about a company and provide a comprehensive sentiment analysis.

        Instructions:
        1. Analyze the provided news articles for the given company
        2. Classify the overall sentiment as Positive, Negative, or Neutral
        3. Extract all relevant entities (people, places, companies, industries)
        4. Provide market implications based on the news
        5. Assign a confidence score (0.0 to 1.0) based on the clarity and consistency of sentiment signals
        6. Be objective and analytical in your assessment

        Guidelines for sentiment classification:
        - Positive: News indicates growth, positive earnings, partnerships, innovations, market gains
        - Negative: News indicates losses, scandals, regulatory issues, market declines, competition threats
        - Neutral: News is factual without clear positive or negative implications, or mixed signals

        Guidelines for entity extraction:
        - People: CEOs, executives, analysts, government officials mentioned
        - Places: Cities, countries, regions where the company operates or news originates
        - Companies: Competitors, partners, suppliers, customers mentioned
        - Industries: Related sectors, markets, or business areas

        Market implications should be concise but insightful, focusing on potential stock price impact."""

        human_prompt = """Company: {company_name}
Stock Code: {stock_code}

News Articles:
{news_content}

Please analyze the sentiment and provide a structured response following the specified format.

{format_instructions}"""

        return ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", human_prompt)
        ])
    
    def analyze_sentiment(self, company_name: str, stock_code: str, news_content: str) -> MarketSentimentAnalysis:
        """
        Analyze sentiment from news content
        """
        try:
            # Format the prompt
            prompt = self.prompt_template.format_messages(
                company_name=company_name,
                stock_code=stock_code,
                news_content=news_content,
                format_instructions=self.output_parser.get_format_instructions()
            )
            
            # Get response from LLM
            response = self.llm.invoke(prompt)
            
            # Parse the structured output
            parsed_result = self.output_parser.parse(response.content)
            
            logger.info(f"Successfully analyzed sentiment for {company_name}")
            return parsed_result
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment for {company_name}: {str(e)}")
            # Return a default analysis in case of error
            return self._create_default_analysis(company_name, stock_code, news_content)
    
    def _create_default_analysis(self, company_name: str, stock_code: str, news_content: str) -> MarketSentimentAnalysis:
        """Create a default analysis when parsing fails"""
        return MarketSentimentAnalysis(
            company_name=company_name,
            stock_code=stock_code,
            newsdesc="Analysis failed - using default values",
            sentiment=SentimentType.NEUTRAL,
            people_names=[],
            places_names=[],
            other_companies_referred=[],
            related_industries=[],
            market_implications="Unable to analyze due to technical issues",
            confidence_score=0.0
        )
    
    def batch_analyze(self, analyses: List[Dict[str, Any]]) -> List[MarketSentimentAnalysis]:
        """
        Analyze sentiment for multiple companies
        """
        results = []
        
        for analysis in analyses:
            try:
                result = self.analyze_sentiment(
                    analysis['company_name'],
                    analysis['stock_code'],
                    analysis['news_content']
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Error in batch analysis: {str(e)}")
                # Add default analysis for failed cases
                results.append(self._create_default_analysis(
                    analysis['company_name'],
                    analysis['stock_code'],
                    analysis['news_content']
                ))
        
        return results
