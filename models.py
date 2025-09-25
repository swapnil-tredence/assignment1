"""
Pydantic models for structured output from the sentiment analysis
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class SentimentType(str, Enum):
    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    NEUTRAL = "Neutral"

class MarketSentimentAnalysis(BaseModel):
    """Structured output model for market sentiment analysis"""
    company_name: str = Field(description="The name of the company being analyzed")
    stock_code: str = Field(description="The stock ticker symbol")
    newsdesc: str = Field(description="Summary of the news articles analyzed")
    sentiment: SentimentType = Field(description="Overall sentiment classification")
    people_names: List[str] = Field(description="Names of people mentioned in the news")
    places_names: List[str] = Field(description="Names of places mentioned in the news")
    other_companies_referred: List[str] = Field(description="Other companies mentioned in the news")
    related_industries: List[str] = Field(description="Industries related to the news")
    market_implications: str = Field(description="Analysis of potential market implications")
    confidence_score: float = Field(description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0)

class NewsArticle(BaseModel):
    """Model for individual news articles"""
    title: str
    summary: str
    url: str
    published_date: str
    source: str
