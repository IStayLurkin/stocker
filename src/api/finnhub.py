"""
Finnhub API client for real-time data, news, and sentiment.
Finnhub offers excellent free tier with 60 requests/minute.
"""

from datetime import datetime, timedelta
from typing import Any, Optional
import asyncio
from loguru import logger

from .base import BaseAPIClient, APIResponse
from ..utils.sanitizer import CacheManager, DataSanitizer


class FinnhubClient(BaseAPIClient):
    """
    Finnhub API client for stock data, news, and sentiment.
    
    Free tier: 60 API calls/minute
    Provides: Real-time quotes, company news, market news, sentiment
    """
    
    def __init__(
        self,
        api_key: str,
        cache_manager: Optional[CacheManager] = None,
    ):
        """
        Initialize Finnhub client.
        
        Args:
            api_key: Finnhub API key
            cache_manager: Optional cache manager
        """
        super().__init__(
            api_key=api_key,
            base_url="https://finnhub.io/api/v1",
            requests_per_minute=60,
            cache_manager=cache_manager,
        )
        self.sanitizer = DataSanitizer()
    
    @property
    def name(self) -> str:
        return "Finnhub"
    
    def _add_api_key(self, params: dict) -> dict:
        """Add API key to parameters."""
        params = params or {}
        params['token'] = self.api_key
        return params
    
    async def get_quote(self, symbol: str) -> APIResponse[dict]:
        """
        Get current quote for a symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            APIResponse with quote data
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('quote', params=params, cache_ttl=30)
        
        if not response.success:
            return response
        
        data = response.data
        
        # Finnhub returns: c (current), d (change), dp (percent change),
        # h (high), l (low), o (open), pc (previous close), t (timestamp)
        quote = {
            'symbol': symbol.upper(),
            'price': data.get('c'),
            'change': data.get('d'),
            'change_percent': data.get('dp'),
            'high': data.get('h'),
            'low': data.get('l'),
            'open': data.get('o'),
            'previous_close': data.get('pc'),
            'timestamp': datetime.fromtimestamp(data.get('t', 0)),
        }
        
        quote = self.sanitizer.sanitize_quote(quote)
        return APIResponse.ok(quote, cached=response.cached)
    
    async def get_historical(
        self,
        symbol: str,
        interval: str = 'D',
        period: str = '1mo',
    ) -> APIResponse[dict]:
        """
        Get historical candle data.
        
        Args:
            symbol: Stock symbol
            interval: Resolution ('1', '5', '15', '30', '60', 'D', 'W', 'M')
            period: Not used, we calculate from/to dates
            
        Returns:
            APIResponse with historical data
        """
        # Calculate date range
        end_date = datetime.now()
        period_map = {
            '1d': 1, '5d': 5, '1mo': 30, '3mo': 90,
            '6mo': 180, '1y': 365, '2y': 730, '5y': 1825,
        }
        days = period_map.get(period, 30)
        start_date = end_date - timedelta(days=days)
        
        params = self._add_api_key({
            'symbol': symbol.upper(),
            'resolution': interval,
            'from': int(start_date.timestamp()),
            'to': int(end_date.timestamp()),
        })
        
        response = await self.get('stock/candle', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        data = response.data
        
        if data.get('s') == 'no_data':
            return APIResponse.error(f"No historical data for {symbol}")
        
        # Convert to list of records
        records = []
        timestamps = data.get('t', [])
        opens = data.get('o', [])
        highs = data.get('h', [])
        lows = data.get('l', [])
        closes = data.get('c', [])
        volumes = data.get('v', [])
        
        for i in range(len(timestamps)):
            records.append({
                'timestamp': datetime.fromtimestamp(timestamps[i]),
                'open': opens[i] if i < len(opens) else None,
                'high': highs[i] if i < len(highs) else None,
                'low': lows[i] if i < len(lows) else None,
                'close': closes[i] if i < len(closes) else None,
                'volume': volumes[i] if i < len(volumes) else None,
            })
        
        result = {
            'symbol': symbol.upper(),
            'interval': interval,
            'data': records,
            'metadata': {
                'records': len(records),
                'start_date': str(start_date),
                'end_date': str(end_date),
            }
        }
        
        return APIResponse.ok(result, cached=response.cached)
    
    async def get_company_news(
        self,
        symbol: str,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
    ) -> APIResponse[list]:
        """
        Get company-specific news.
        
        Args:
            symbol: Stock symbol
            from_date: Start date for news
            to_date: End date for news
            
        Returns:
            APIResponse with news articles
        """
        if to_date is None:
            to_date = datetime.now()
        if from_date is None:
            from_date = to_date - timedelta(days=7)
        
        params = self._add_api_key({
            'symbol': symbol.upper(),
            'from': from_date.strftime('%Y-%m-%d'),
            'to': to_date.strftime('%Y-%m-%d'),
        })
        
        response = await self.get('company-news', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        articles = []
        for item in response.data:
            article = {
                'title': item.get('headline', ''),
                'description': item.get('summary', ''),
                'content': item.get('summary', ''),  # Finnhub doesn't provide full content
                'url': item.get('url', ''),
                'source': item.get('source', 'Unknown'),
                'published_at': datetime.fromtimestamp(item.get('datetime', 0)),
                'symbols': [symbol.upper()],
                'category': item.get('category', ''),
                'image': item.get('image', ''),
            }
            articles.append(article)
        
        articles = self.sanitizer.sanitize_news(articles)
        return APIResponse.ok(articles, cached=response.cached)
    
    async def get_market_news(self, category: str = 'general') -> APIResponse[list]:
        """
        Get general market news.
        
        Args:
            category: News category ('general', 'forex', 'crypto', 'merger')
            
        Returns:
            APIResponse with news articles
        """
        params = self._add_api_key({'category': category})
        
        response = await self.get('news', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        articles = []
        for item in response.data:
            article = {
                'title': item.get('headline', ''),
                'description': item.get('summary', ''),
                'url': item.get('url', ''),
                'source': item.get('source', 'Unknown'),
                'published_at': datetime.fromtimestamp(item.get('datetime', 0)),
                'category': item.get('category', category),
                'image': item.get('image', ''),
                'symbols': [],
            }
            articles.append(article)
        
        articles = self.sanitizer.sanitize_news(articles)
        return APIResponse.ok(articles, cached=response.cached)
    
    async def get_news_sentiment(self, symbol: str) -> APIResponse[dict]:
        """
        Get news sentiment for a symbol.
        
        Finnhub provides aggregated sentiment scores.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with sentiment data
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('news-sentiment', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        data = response.data
        
        sentiment = {
            'symbol': symbol.upper(),
            'buzz': {
                'articles_in_week': data.get('buzz', {}).get('articlesInLastWeek', 0),
                'buzz_score': data.get('buzz', {}).get('buzz', 0),
                'weekly_average': data.get('buzz', {}).get('weeklyAverage', 0),
            },
            'sentiment': {
                'bearish_percent': data.get('sentiment', {}).get('bearishPercent', 0),
                'bullish_percent': data.get('sentiment', {}).get('bullishPercent', 0),
            },
            'company_news_score': data.get('companyNewsScore', 0),
            'sector_average_bullish': data.get('sectorAverageBullishPercent', 0),
            'sector_average_score': data.get('sectorAverageNewsScore', 0),
        }
        
        return APIResponse.ok(sentiment, cached=response.cached)
    
    async def get_social_sentiment(self, symbol: str) -> APIResponse[dict]:
        """
        Get social media sentiment (Reddit, Twitter).
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with social sentiment
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('stock/social-sentiment', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        data = response.data
        
        # Aggregate Reddit and Twitter data
        reddit = data.get('reddit', [])
        twitter = data.get('twitter', [])
        
        sentiment = {
            'symbol': symbol.upper(),
            'reddit': {
                'mentions': sum(r.get('mention', 0) for r in reddit),
                'positive_mentions': sum(r.get('positiveMention', 0) for r in reddit),
                'negative_mentions': sum(r.get('negativeMention', 0) for r in reddit),
                'score': sum(r.get('score', 0) for r in reddit) / len(reddit) if reddit else 0,
            },
            'twitter': {
                'mentions': sum(t.get('mention', 0) for t in twitter),
                'positive_mentions': sum(t.get('positiveMention', 0) for t in twitter),
                'negative_mentions': sum(t.get('negativeMention', 0) for t in twitter),
                'score': sum(t.get('score', 0) for t in twitter) / len(twitter) if twitter else 0,
            },
        }
        
        return APIResponse.ok(sentiment, cached=response.cached)
    
    async def get_company_profile(self, symbol: str) -> APIResponse[dict]:
        """
        Get company profile information.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with company profile
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('stock/profile2', params=params, cache_ttl=3600)
        
        if not response.success:
            return response
        
        data = response.data
        
        profile = {
            'symbol': symbol.upper(),
            'name': data.get('name', ''),
            'country': data.get('country', ''),
            'currency': data.get('currency', ''),
            'exchange': data.get('exchange', ''),
            'ipo_date': data.get('ipo', ''),
            'market_cap': data.get('marketCapitalization', 0) * 1_000_000,  # Finnhub returns in millions
            'shares_outstanding': data.get('shareOutstanding', 0) * 1_000_000,
            'industry': data.get('finnhubIndustry', ''),
            'logo': data.get('logo', ''),
            'phone': data.get('phone', ''),
            'website': data.get('weburl', ''),
        }
        
        return APIResponse.ok(profile, cached=response.cached)
    
    async def get_peers(self, symbol: str) -> APIResponse[list]:
        """
        Get company peers (similar companies).
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with list of peer symbols
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('stock/peers', params=params, cache_ttl=3600)
        
        if not response.success:
            return response
        
        return APIResponse.ok(response.data, cached=response.cached)
    
    async def get_earnings_calendar(
        self,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        symbol: Optional[str] = None,
    ) -> APIResponse[list]:
        """
        Get earnings calendar.
        
        Args:
            from_date: Start date
            to_date: End date
            symbol: Optional specific symbol
            
        Returns:
            APIResponse with earnings calendar
        """
        if to_date is None:
            to_date = datetime.now() + timedelta(days=7)
        if from_date is None:
            from_date = datetime.now() - timedelta(days=1)
        
        params = self._add_api_key({
            'from': from_date.strftime('%Y-%m-%d'),
            'to': to_date.strftime('%Y-%m-%d'),
        })
        
        if symbol:
            params['symbol'] = symbol.upper()
        
        response = await self.get('calendar/earnings', params=params, cache_ttl=300)
        
        if not response.success:
            return response
        
        earnings = response.data.get('earningsCalendar', [])
        
        results = []
        for item in earnings:
            results.append({
                'symbol': item.get('symbol', ''),
                'date': item.get('date', ''),
                'hour': item.get('hour', ''),  # 'bmo' (before market open) or 'amc' (after market close)
                'eps_estimate': item.get('epsEstimate'),
                'eps_actual': item.get('epsActual'),
                'revenue_estimate': item.get('revenueEstimate'),
                'revenue_actual': item.get('revenueActual'),
                'quarter': item.get('quarter'),
                'year': item.get('year'),
            })
        
        return APIResponse.ok(results, cached=response.cached)
    
    async def get_insider_transactions(self, symbol: str) -> APIResponse[list]:
        """
        Get insider transactions.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            APIResponse with insider transactions
        """
        params = self._add_api_key({'symbol': symbol.upper()})
        
        response = await self.get('stock/insider-transactions', params=params, cache_ttl=3600)
        
        if not response.success:
            return response
        
        transactions = response.data.get('data', [])
        
        results = []
        for item in transactions:
            results.append({
                'name': item.get('name', ''),
                'share': item.get('share', 0),
                'change': item.get('change', 0),
                'filing_date': item.get('filingDate', ''),
                'transaction_date': item.get('transactionDate', ''),
                'transaction_code': item.get('transactionCode', ''),
                'transaction_price': item.get('transactionPrice'),
            })
        
        return APIResponse.ok(results, cached=response.cached)
    
    async def get_symbols(self, exchange: str = 'US') -> APIResponse[list]:
        """
        Get list of supported symbols for an exchange.
        
        Args:
            exchange: Exchange code (e.g., 'US', 'NYSE', 'NASDAQ')
            
        Returns:
            APIResponse with list of symbols
        """
        params = self._add_api_key({'exchange': exchange})
        
        response = await self.get('stock/symbol', params=params, cache_ttl=86400)  # Cache for 24 hours
        
        if not response.success:
            return response
        
        symbols = []
        for item in response.data:
            symbols.append({
                'symbol': item.get('symbol', ''),
                'description': item.get('description', ''),
                'type': item.get('type', ''),
                'currency': item.get('currency', ''),
            })
        
        return APIResponse.ok(symbols, cached=response.cached)
