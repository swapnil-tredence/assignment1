"""
Stock code extraction utilities using Yahoo Finance and GOAT
"""
import yfinance as yf
import requests
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)

class StockCodeExtractor:
    """Extract stock codes using multiple methods"""
    
    def __init__(self):
        self.company_to_ticker = {
            # Major companies lookup table
            "apple": "AAPL", "apple inc": "AAPL", "apple computer": "AAPL",
            "microsoft": "MSFT", "microsoft corporation": "MSFT",
            "google": "GOOGL", "alphabet": "GOOGL", "alphabet inc": "GOOGL",
            "amazon": "AMZN", "amazon.com": "AMZN",
            "tesla": "TSLA", "tesla inc": "TSLA",
            "meta": "META", "facebook": "META", "meta platforms": "META",
            "nvidia": "NVDA", "nvidia corporation": "NVDA",
            "netflix": "NFLX", "netflix inc": "NFLX",
            "uber": "UBER", "uber technologies": "UBER",
            "airbnb": "ABNB", "airbnb inc": "ABNB",
            "spotify": "SPOT", "spotify technology": "SPOT",
            "zoom": "ZM", "zoom video communications": "ZM",
            "salesforce": "CRM", "salesforce.com": "CRM",
            "oracle": "ORCL", "oracle corporation": "ORCL",
            "ibm": "IBM", "international business machines": "IBM",
            "intel": "INTC", "intel corporation": "INTC",
            "cisco": "CSCO", "cisco systems": "CSCO",
            "adobe": "ADBE", "adobe systems": "ADBE",
            "paypal": "PYPL", "paypal holdings": "PYPL",
            "visa": "V", "visa inc": "V",
            "mastercard": "MA", "mastercard inc": "MA",
            "jpmorgan": "JPM", "jp morgan": "JPM", "jpmorgan chase": "JPM",
            "bank of america": "BAC", "bofa": "BAC",
            "wells fargo": "WFC", "wells fargo & company": "WFC",
            "goldman sachs": "GS", "goldman sachs group": "GS",
            "morgan stanley": "MS", "morgan stanley & co": "MS",
            "berkshire hathaway": "BRK-B", "berkshire": "BRK-B",
            "walmart": "WMT", "walmart inc": "WMT",
            "target": "TGT", "target corporation": "TGT",
            "home depot": "HD", "home depot inc": "HD",
            "costco": "COST", "costco wholesale": "COST",
            "mcdonalds": "MCD", "mcdonald's": "MCD", "mcdonald's corporation": "MCD",
            "starbucks": "SBUX", "starbucks corporation": "SBUX",
            "coca cola": "KO", "coca-cola": "KO", "coca-cola company": "KO",
            "pepsi": "PEP", "pepsico": "PEP", "pepsico inc": "PEP",
            "procter & gamble": "PG", "p&g": "PG", "procter and gamble": "PG",
            "johnson & johnson": "JNJ", "j&j": "JNJ", "johnson and johnson": "JNJ",
            "pfizer": "PFE", "pfizer inc": "PFE",
            "moderna": "MRNA", "moderna inc": "MRNA",
            "disney": "DIS", "walt disney": "DIS", "walt disney company": "DIS",
            "comcast": "CMCSA", "comcast corporation": "CMCSA",
            "verizon": "VZ", "verizon communications": "VZ",
            "at&t": "T", "att": "T", "at and t": "T",
            "t-mobile": "TMUS", "tmobile": "TMUS", "t mobile": "TMUS",
            "sprint": "S", "sprint corporation": "S"
        }
    
    def extract_stock_code(self, company_name: str) -> Optional[str]:
        """
        Extract stock code using multiple methods
        """
        try:
            # Method 1: Static lookup table
            ticker = self._lookup_static(company_name)
            if ticker:
                logger.info(f"Found ticker {ticker} for {company_name} using static lookup")
                return ticker
            
            # Method 2: Yahoo Finance search
            ticker = self._search_yahoo_finance(company_name)
            if ticker:
                logger.info(f"Found ticker {ticker} for {company_name} using Yahoo Finance")
                return ticker
            
            # Method 3: GOAT Symbol Suggest (if available)
            ticker = self._search_goat(company_name)
            if ticker:
                logger.info(f"Found ticker {ticker} for {company_name} using GOAT")
                return ticker
            
            logger.warning(f"Could not find stock code for {company_name}")
            return None
            
        except Exception as e:
            logger.error(f"Error extracting stock code for {company_name}: {str(e)}")
            return None
    
    def _lookup_static(self, company_name: str) -> Optional[str]:
        """Look up ticker in static dictionary"""
        normalized_name = company_name.lower().strip()
        return self.company_to_ticker.get(normalized_name)
    
    def _search_yahoo_finance(self, company_name: str) -> Optional[str]:
        """Search for ticker using Yahoo Finance"""
        try:
            # Use yfinance to search for the company
            search_results = yf.Ticker(company_name)
            info = search_results.info
            
            # Check if we got valid info
            if info and 'symbol' in info:
                return info['symbol']
            
            return None
            
        except Exception as e:
            logger.debug(f"Yahoo Finance search failed for {company_name}: {str(e)}")
            return None
    
    def _search_goat(self, company_name: str) -> Optional[str]:
        """Search for ticker using GOAT Symbol Suggest (placeholder)"""
        # This would require GOAT API integration
        # For now, return None as it's not implemented
        return None
    
    def validate_ticker(self, ticker: str) -> bool:
        """Validate if a ticker exists and is tradeable"""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Check if we have basic info
            if info and 'symbol' in info and 'regularMarketPrice' in info:
                return True
            
            return False
            
        except Exception as e:
            logger.debug(f"Ticker validation failed for {ticker}: {str(e)}")
            return False
