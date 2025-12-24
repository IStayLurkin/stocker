"""
Yahoo Finance API client.
Uses yfinance library for free stock data access.
"""

from datetime import datetime, timedelta
from typing import Any, Optional
import pandas as pd
from loguru import logger

try:
    import yfinance as yf
except ImportError:
    yf = None
    logger.warning("yfinance not installed. Yahoo Finance client will not work.")

from .base import BaseAPIClient, APIResponse
from ..utils.sanitizer import CacheManager, DataSanitizer


class YahooFinanceClient(BaseAPIClient):
    """
    Yahoo Finance API client using yfinance library.
    
    This is a free data source with no API key required.
    Rate limited to be respectful of the service.
    """
    
    def __init__(
        self,
        cache_manager: Optional[CacheManager] = None,
        requests_per_minute: int = 100,
    ):
        """
        Initialize Yahoo Finance client.
        
        Args:
            cache_manager: Optional cache manager
            requests_per_minute: Rate limit
        """
        # No API key required for yfinance
        super().__init__(
            api_key="",
            base_url="https://query1.finance.yahoo.com",
            requests_per_minute=requests_per_minute,
            cache_manager=cache_manager,
        )
        self.sanitizer = DataSanitizer()
        
        if yf is None:
            raise ImportError("yfinance is required. Install with: pip install yfinance")
    
    @property
    def name(self) -> str:
        return "YahooFinance"
    
    async def get_quote(self, symbol: str) -> APIResponse[dict]:
        """
        Get current quote for a symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            APIResponse with quote data
        """
        return self.get_quote_sync(symbol)
    
    def get_quote_sync(self, symbol: str) -> APIResponse[dict]:
        """Synchronous quote fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            if not info or 'regularMarketPrice' not in info:
                return APIResponse.error(f"No quote data for {symbol}")
            
            quote = {
                'symbol': symbol.upper(),
                'price': info.get('regularMarketPrice') or info.get('currentPrice'),
                'open': info.get('regularMarketOpen') or info.get('open'),
                'high': info.get('regularMarketDayHigh') or info.get('dayHigh'),
                'low': info.get('regularMarketDayLow') or info.get('dayLow'),
                'close': info.get('previousClose'),
                'volume': info.get('regularMarketVolume') or info.get('volume'),
                'avg_volume': info.get('averageVolume') or info.get('averageDailyVolume10Day'),
                'market_cap': info.get('marketCap'),
                'float_shares': info.get('floatShares'),
                'shares_outstanding': info.get('sharesOutstanding'),
                'change': info.get('regularMarketChange'),
                'change_percent': info.get('regularMarketChangePercent'),
                'pre_market_price': info.get('preMarketPrice'),
                'pre_market_change_percent': info.get('preMarketChangePercent'),
                'post_market_price': info.get('postMarketPrice'),
                'post_market_change_percent': info.get('postMarketChangePercent'),
                'bid': info.get('bid'),
                'ask': info.get('ask'),
                'bid_size': info.get('bidSize'),
                'ask_size': info.get('askSize'),
                '52_week_high': info.get('fiftyTwoWeekHigh'),
                '52_week_low': info.get('fiftyTwoWeekLow'),
                'sector': info.get('sector'),
                'industry': info.get('industry'),
                'company_name': info.get('longName') or info.get('shortName'),
            }
            
            # Sanitize the quote
            quote = self.sanitizer.sanitize_quote(quote)
            
            return APIResponse.ok(quote)
            
        except Exception as e:
            logger.error(f"Error fetching quote for {symbol}: {e}")
            return APIResponse.error(str(e))
    
    async def get_historical(
        self,
        symbol: str,
        interval: str = '1d',
        period: str = '1mo',
    ) -> APIResponse[dict]:
        """
        Get historical OHLCV data.
        
        Args:
            symbol: Stock symbol
            interval: Data interval ('1m', '5m', '15m', '1h', '1d', '1wk', '1mo')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', 'max')
            
        Returns:
            APIResponse with historical data
        """
        return self.get_historical_sync(symbol, interval, period)
    
    def get_historical_sync(
        self,
        symbol: str,
        interval: str = '1d',
        period: str = '1mo',
    ) -> APIResponse[dict]:
        """Synchronous historical data fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                return APIResponse.error(f"No historical data for {symbol}")
            
            # Sanitize the data
            result = self.sanitizer.sanitize_ohlcv(df)
            df = result.data
            
            if result.warnings:
                for warning in result.warnings:
                    logger.warning(f"[{symbol}] {warning}")
            
            # Convert to dict format
            data = {
                'symbol': symbol.upper(),
                'interval': interval,
                'period': period,
                'data': df.reset_index().to_dict('records'),
                'metadata': {
                    'records': len(df),
                    'start_date': str(df.index.min()) if len(df) > 0 else None,
                    'end_date': str(df.index.max()) if len(df) > 0 else None,
                }
            }
            
            return APIResponse.ok(data)
            
        except Exception as e:
            logger.error(f"Error fetching historical for {symbol}: {e}")
            return APIResponse.error(str(e))
    
    async def get_premarket_quote(self, symbol: str) -> APIResponse[dict]:
        """
        Get pre-market quote data.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with pre-market data
        """
        return self.get_premarket_quote_sync(symbol)
    
    def get_premarket_quote_sync(self, symbol: str) -> APIResponse[dict]:
        """Synchronous pre-market quote fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            pre_market_price = info.get('preMarketPrice')
            previous_close = info.get('previousClose') or info.get('regularMarketPreviousClose')
            
            if pre_market_price is None or previous_close is None:
                return APIResponse.error(f"No pre-market data for {symbol}")
            
            gap_percent = ((pre_market_price - previous_close) / previous_close) * 100
            
            data = {
                'symbol': symbol.upper(),
                'pre_market_price': pre_market_price,
                'previous_close': previous_close,
                'gap_amount': pre_market_price - previous_close,
                'gap_percent': gap_percent,
                'pre_market_volume': info.get('preMarketVolume'),
                'pre_market_change': info.get('preMarketChange'),
                'pre_market_change_percent': info.get('preMarketChangePercent'),
                'avg_volume': info.get('averageVolume'),
                'float_shares': info.get('floatShares'),
                'market_cap': info.get('marketCap'),
                'company_name': info.get('longName') or info.get('shortName'),
            }
            
            return APIResponse.ok(data)
            
        except Exception as e:
            logger.error(f"Error fetching pre-market for {symbol}: {e}")
            return APIResponse.error(str(e))
    
    async def get_multiple_quotes(self, symbols: list[str]) -> APIResponse[dict]:
        """
        Get quotes for multiple symbols efficiently.
        
        Args:
            symbols: List of stock symbols
            
        Returns:
            APIResponse with quotes for all symbols
        """
        return self.get_multiple_quotes_sync(symbols)
    
    def get_multiple_quotes_sync(self, symbols: list[str]) -> APIResponse[dict]:
        """Synchronous multiple quotes fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            # Join symbols for batch request
            tickers = yf.Tickers(' '.join(symbols))
            
            quotes = {}
            for symbol in symbols:
                try:
                    ticker = tickers.tickers.get(symbol.upper())
                    if ticker:
                        info = ticker.info
                        quotes[symbol.upper()] = {
                            'price': info.get('regularMarketPrice'),
                            'change_percent': info.get('regularMarketChangePercent'),
                            'volume': info.get('regularMarketVolume'),
                            'pre_market_price': info.get('preMarketPrice'),
                            'pre_market_change_percent': info.get('preMarketChangePercent'),
                        }
                except Exception as e:
                    logger.warning(f"Failed to get quote for {symbol}: {e}")
            
            return APIResponse.ok(quotes)
            
        except Exception as e:
            logger.error(f"Error fetching multiple quotes: {e}")
            return APIResponse.error(str(e))
    
    async def get_news(self, symbol: str, count: int = 10) -> APIResponse[list]:
        """
        Get recent news for a symbol.
        
        Args:
            symbol: Stock symbol
            count: Number of news items to fetch
            
        Returns:
            APIResponse with news articles
        """
        return self.get_news_sync(symbol, count)
    
    def get_news_sync(self, symbol: str, count: int = 10) -> APIResponse[list]:
        """Synchronous news fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            ticker = yf.Ticker(symbol)
            news = ticker.news
            
            if not news:
                return APIResponse.ok([])
            
            # Limit and format news
            articles = []
            for item in news[:count]:
                article = {
                    'title': item.get('title', ''),
                    'description': item.get('summary', ''),
                    'url': item.get('link', ''),
                    'source': item.get('publisher', 'Unknown'),
                    'published_at': datetime.fromtimestamp(item.get('providerPublishTime', 0)),
                    'symbols': [symbol.upper()],
                }
                articles.append(article)
            
            # Sanitize news
            articles = self.sanitizer.sanitize_news(articles)
            
            return APIResponse.ok(articles)
            
        except Exception as e:
            logger.error(f"Error fetching news for {symbol}: {e}")
            return APIResponse.error(str(e))
    
    async def get_earnings_calendar(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> APIResponse[list]:
        """
        Get upcoming earnings calendar.
        
        Args:
            start_date: Start date for calendar
            end_date: End date for calendar
            
        Returns:
            APIResponse with earnings calendar
        """
        return self.get_earnings_calendar_sync(start_date, end_date)
    
    def get_earnings_calendar_sync(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> APIResponse[list]:
        """Synchronous earnings calendar fetch."""
        try:
            self.rate_limiter.acquire_sync()
            
            if start_date is None:
                start_date = datetime.now()
            if end_date is None:
                end_date = start_date + timedelta(days=7)
            
            # Get earnings calendar
            earnings = yf.download(
                tickers=[],  # Empty for calendar
                start=start_date,
                end=end_date,
            )
            
            # Note: yfinance doesn't have a direct earnings calendar
            # This is a placeholder - in production, use a dedicated API
            return APIResponse.ok([])
            
        except Exception as e:
            logger.error(f"Error fetching earnings calendar: {e}")
            return APIResponse.error(str(e))
    
    def get_screener_results(
        self,
        min_price: float = 1.0,
        max_price: float = 100.0,
        min_volume: int = 500000,
    ) -> APIResponse[list]:
        """
        Screen for stocks matching criteria.
        
        Note: yfinance doesn't have a native screener.
        This method provides a basic implementation.
        
        Args:
            min_price: Minimum price filter
            max_price: Maximum price filter
            min_volume: Minimum average volume
            
        Returns:
            APIResponse with matching stocks
        """
        # In production, use a proper screener API
        # This is a basic implementation using common momentum stocks
        common_momentum = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA',
            'AMD', 'INTC', 'NFLX', 'PYPL', 'SQ', 'SHOP', 'ROKU',
        ]
        
        results = []
        for symbol in common_momentum:
            try:
                response = self.get_quote_sync(symbol)
                if response.success and response.data:
                    quote = response.data
                    price = quote.get('price', 0)
                    volume = quote.get('avg_volume', 0)
                    
                    if min_price <= price <= max_price and volume >= min_volume:
                        results.append(quote)
            except Exception as e:
                logger.warning(f"Failed to screen {symbol}: {e}")
        
        return APIResponse.ok(results)
