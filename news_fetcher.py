"""
News fetching utilities using various search tools
"""
import requests
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import logging
from models import NewsArticle
from config import BRAVE_SEARCH_API_KEY, EXA_API_KEY, MAX_NEWS_ARTICLES, NEWS_LOOKBACK_DAYS

logger = logging.getLogger(__name__)

class NewsFetcher:
    """Fetch news articles using multiple sources"""
    
    def __init__(self):
        self.brave_api_key = BRAVE_SEARCH_API_KEY
        self.exa_api_key = EXA_API_KEY
    
    def fetch_company_news(self, company_name: str, stock_code: str) -> List[NewsArticle]:
        """
        Fetch news articles for a company using multiple sources
        """
        all_news = []
        
        try:
            # Method 1: Yahoo Finance news
            yahoo_news = self._fetch_yahoo_news(stock_code)
            all_news.extend(yahoo_news)
            
            # Method 2: Brave Search (if API key available)
            if self.brave_api_key:
                brave_news = self._fetch_brave_news(company_name, stock_code)
                all_news.extend(brave_news)
            
            # Method 3: Exa Search (if API key available)
            if self.exa_api_key:
                exa_news = self._fetch_exa_news(company_name, stock_code)
                all_news.extend(exa_news)
            
            # Remove duplicates and limit results
            unique_news = self._deduplicate_news(all_news)
            return unique_news[:MAX_NEWS_ARTICLES]
            
        except Exception as e:
            logger.error(f"Error fetching news for {company_name}: {str(e)}")
            return []
    
    def _fetch_yahoo_news(self, stock_code: str) -> List[NewsArticle]:
        """Fetch news from Yahoo Finance"""
        try:
            import yfinance as yf
            
            stock = yf.Ticker(stock_code)
            news = stock.news
            
            articles = []
            for article in news[:5]:  # Limit to 5 articles
                try:
                    news_article = NewsArticle(
                        title=article.get('title', ''),
                        summary=article.get('summary', ''),
                        url=article.get('link', ''),
                        published_date=datetime.fromtimestamp(article.get('providerPublishTime', 0)).isoformat(),
                        source=article.get('publisher', 'Yahoo Finance')
                    )
                    articles.append(news_article)
                except Exception as e:
                    logger.debug(f"Error processing Yahoo news article: {str(e)}")
                    continue
            
            logger.info(f"Fetched {len(articles)} articles from Yahoo Finance")
            return articles
            
        except Exception as e:
            logger.error(f"Error fetching Yahoo Finance news: {str(e)}")
            return []
    
    def _fetch_brave_news(self, company_name: str, stock_code: str) -> List[NewsArticle]:
        """Fetch news using Brave Search API"""
        if not self.brave_api_key:
            return []
        
        try:
            # Search query combining company name and stock code
            query = f"{company_name} {stock_code} stock news financial"
            
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": self.brave_api_key
            }
            
            params = {
                "q": query,
                "count": 5,
                "freshness": "pw",  # Past week
                "textDecorations": False,
                "textFormat": "Raw"
            }
            
            response = requests.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers=headers,
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                articles = []
                
                for result in data.get('web', {}).get('results', [])[:5]:
                    try:
                        news_article = NewsArticle(
                            title=result.get('title', ''),
                            summary=result.get('description', ''),
                            url=result.get('url', ''),
                            published_date=result.get('age', ''),
                            source=result.get('extra_snippets', [{}])[0].get('url', 'Unknown')
                        )
                        articles.append(news_article)
                    except Exception as e:
                        logger.debug(f"Error processing Brave news article: {str(e)}")
                        continue
                
                logger.info(f"Fetched {len(articles)} articles from Brave Search")
                return articles
            else:
                logger.warning(f"Brave Search API returned status {response.status_code}")
                return []
                
        except Exception as e:
            logger.error(f"Error fetching Brave Search news: {str(e)}")
            return []
    
    def _fetch_exa_news(self, company_name: str, stock_code: str) -> List[NewsArticle]:
        """Fetch news using Exa Search API"""
        if not self.exa_api_key:
            return []
        
        try:
            # Search query for financial news
            query = f"{company_name} {stock_code} financial news earnings"
            
            headers = {
                "x-api-key": self.exa_api_key,
                "Content-Type": "application/json"
            }
            
            data = {
                "query": query,
                "numResults": 5,
                "type": "neural",
                "useAutoprompt": True,
                "text": True,
                "highlights": True
            }
            
            response = requests.post(
                "https://api.exa.ai/search",
                headers=headers,
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                articles = []
                
                for result in data.get('results', [])[:5]:
                    try:
                        news_article = NewsArticle(
                            title=result.get('title', ''),
                            summary=result.get('text', '')[:500],  # Limit summary length
                            url=result.get('url', ''),
                            published_date=result.get('publishedDate', ''),
                            source=result.get('url', '').split('/')[2] if result.get('url') else 'Unknown'
                        )
                        articles.append(news_article)
                    except Exception as e:
                        logger.debug(f"Error processing Exa news article: {str(e)}")
                        continue
                
                logger.info(f"Fetched {len(articles)} articles from Exa Search")
                return articles
            else:
                logger.warning(f"Exa Search API returned status {response.status_code}")
                return []
                
        except Exception as e:
            logger.error(f"Error fetching Exa Search news: {str(e)}")
            return []
    
    def _deduplicate_news(self, news_list: List[NewsArticle]) -> List[NewsArticle]:
        """Remove duplicate news articles based on URL"""
        seen_urls = set()
        unique_news = []
        
        for article in news_list:
            if article.url and article.url not in seen_urls:
                seen_urls.add(article.url)
                unique_news.append(article)
        
        return unique_news
    
    def format_news_for_analysis(self, news_articles: List[NewsArticle]) -> str:
        """Format news articles for LLM analysis"""
        if not news_articles:
            return "No recent news articles found."
        
        formatted_news = "Recent News Articles:\n\n"
        
        for i, article in enumerate(news_articles, 1):
            formatted_news += f"{i}. {article.title}\n"
            formatted_news += f"   Source: {article.source}\n"
            formatted_news += f"   Date: {article.published_date}\n"
            formatted_news += f"   Summary: {article.summary}\n\n"
        
        return formatted_news
