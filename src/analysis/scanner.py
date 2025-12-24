"""
Pre-Market Scanner - Identifies stocks gapping up/down with momentum potential.

This module scans for stocks exhibiting significant pre-market price gaps
and analyzes their potential for momentum trades.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional, Union
from enum import Enum
import asyncio
from loguru import logger

from ..api.base import APIResponse
from ..api.yahoo import YahooFinanceClient
from ..api.finnhub import FinnhubClient
from .sentiment import SentimentEngine, AggregatedSentiment, SentimentLabel
from ..utils.sanitizer import CacheManager


class GapDirection(Enum):
    """Direction of the price gap."""
    UP = "up"
    DOWN = "down"
    NONE = "none"


@dataclass
class GapperStock:
    """Stock with pre-market gap information."""
    symbol: str
    company_name: str
    
    # Price data
    previous_close: float
    pre_market_price: float
    gap_amount: float
    gap_percent: float
    direction: GapDirection
    
    # Volume data
    pre_market_volume: Optional[int] = None
    avg_volume: Optional[int] = None
    volume_ratio: float = 1.0
    
    # Float/shares data
    float_shares: Optional[int] = None
    shares_outstanding: Optional[int] = None
    market_cap: Optional[float] = None
    
    # Sentiment data
    sentiment_score: float = 0.0
    sentiment_label: SentimentLabel = SentimentLabel.NEUTRAL
    news_count: int = 0
    
    # Technical data
    high_of_day: Optional[float] = None
    low_of_day: Optional[float] = None
    
    # Scoring
    total_score: float = 0.0
    rank: int = 0
    
    # Catalyst
    catalyst: str = ""
    news_headlines: list[str] = field(default_factory=list)
    
    # Metadata
    scan_time: datetime = field(default_factory=datetime.now)
    
    @property
    def is_low_float(self) -> bool:
        """Check if stock has low float (< 20M shares)."""
        return self.float_shares is not None and self.float_shares < 20_000_000
    
    @property
    def has_high_volume(self) -> bool:
        """Check if pre-market volume is above average."""
        return self.volume_ratio > 2.0
    
    @property
    def has_strong_catalyst(self) -> bool:
        """Check if stock has news catalyst."""
        return self.news_count >= 3 and abs(self.sentiment_score) > 0.3


@dataclass
class ScanResult:
    """Result of a pre-market scan."""
    gappers: list[GapperStock]
    scan_time: datetime
    total_scanned: int
    passed_filters: int
    errors: list[str] = field(default_factory=list)
    
    @property
    def gap_ups(self) -> list[GapperStock]:
        return [g for g in self.gappers if g.direction == GapDirection.UP]
    
    @property
    def gap_downs(self) -> list[GapperStock]:
        return [g for g in self.gappers if g.direction == GapDirection.DOWN]
    
    @property
    def top_gainers(self) -> list[GapperStock]:
        return sorted(self.gap_ups, key=lambda g: g.gap_percent, reverse=True)[:10]
    
    @property
    def top_losers(self) -> list[GapperStock]:
        return sorted(self.gap_downs, key=lambda g: g.gap_percent)[:10]
    
    @property
    def top_by_score(self) -> list[GapperStock]:
        return sorted(self.gappers, key=lambda g: g.total_score, reverse=True)[:20]


class PremarketScanner:
    """
    Pre-market scanner for identifying momentum gap opportunities.
    
    Scans for stocks with significant pre-market price gaps and evaluates
    them based on volume, sentiment, float, and technical factors.
    """
    
    def __init__(
        self,
        yahoo_client: Optional[YahooFinanceClient] = None,
        finnhub_client: Optional[FinnhubClient] = None,
        sentiment_engine: Optional[SentimentEngine] = None,
        cache_manager: Optional[CacheManager] = None,
        min_gap_percent: float = 4.0,
        max_gap_percent: float = 50.0,
        min_price: float = 1.0,
        max_price: float = 100.0,
        min_volume: int = 50000,
        min_avg_volume: int = 500000,
        max_float: Optional[int] = None,
    ):
        """
        Initialize the pre-market scanner.
        
        Args:
            yahoo_client: Yahoo Finance API client
            finnhub_client: Finnhub API client
            sentiment_engine: Sentiment analysis engine
            cache_manager: Cache manager
            min_gap_percent: Minimum gap percentage to include
            max_gap_percent: Maximum gap percentage to include
            min_price: Minimum stock price
            max_price: Maximum stock price
            min_volume: Minimum pre-market volume
            min_avg_volume: Minimum average daily volume
            max_float: Maximum float shares (None for no limit)
        """
        self.yahoo = yahoo_client or YahooFinanceClient(cache_manager=cache_manager)
        self.finnhub = finnhub_client
        self.sentiment = sentiment_engine or SentimentEngine()
        self.cache = cache_manager
        
        # Filters
        self.min_gap_percent = min_gap_percent
        self.max_gap_percent = max_gap_percent
        self.min_price = min_price
        self.max_price = max_price
        self.min_volume = min_volume
        self.min_avg_volume = min_avg_volume
        self.max_float = max_float
        
        # Stock universe to scan
        self._stock_universe: list[str] = []
    
    async def load_stock_universe(self) -> list[str]:
        """
        Load the universe of stocks to scan.
        
        Returns:
            List of stock symbols
        """
        if self._stock_universe:
            return self._stock_universe
        
        # Use Finnhub for comprehensive symbol list if available
        if self.finnhub:
            try:
                response = await self.finnhub.get_symbols('US')
                if response.success:
                    symbols = [
                        s['symbol'] for s in response.data
                        if s.get('type') == 'Common Stock'
                    ]
                    self._stock_universe = symbols[:5000]  # Limit to avoid rate limits
                    logger.info(f"Loaded {len(self._stock_universe)} symbols from Finnhub")
                    return self._stock_universe
            except Exception as e:
                logger.warning(f"Failed to load symbols from Finnhub: {e}")
        
        # Fallback to common stocks
        self._stock_universe = self._get_common_stocks()
        logger.info(f"Using default universe of {len(self._stock_universe)} stocks")
        return self._stock_universe
    
    def _get_common_stocks(self) -> list[str]:
        """Get a list of commonly traded stocks."""
        return [
            # Large caps
            'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA',
            'BRK.B', 'UNH', 'XOM', 'JNJ', 'JPM', 'V', 'PG', 'MA', 'HD', 'CVX',
            'MRK', 'ABBV', 'LLY', 'PEP', 'KO', 'AVGO', 'COST', 'MCD', 'WMT',
            'CSCO', 'TMO', 'ACN', 'ABT', 'ADBE', 'CRM', 'DHR', 'NFLX', 'CMCSA',
            
            # Tech
            'AMD', 'INTC', 'QCOM', 'TXN', 'IBM', 'ORCL', 'AMAT', 'LRCX', 'MU',
            'NOW', 'SNOW', 'PANW', 'CRWD', 'ZS', 'DDOG', 'NET', 'PLTR', 'PATH',
            
            # Growth
            'SQ', 'PYPL', 'SHOP', 'MELI', 'SE', 'PINS', 'SNAP', 'RBLX', 'COIN',
            'HOOD', 'SOFI', 'AFRM', 'UPST', 'ROKU', 'ZM', 'DOCU', 'OKTA',
            
            # Biotech
            'MRNA', 'BNTX', 'REGN', 'VRTX', 'GILD', 'BIIB', 'ILMN', 'DXCM',
            
            # Energy
            'OXY', 'COP', 'SLB', 'EOG', 'MPC', 'VLO', 'PSX',
            
            # EV/Clean Energy
            'RIVN', 'LCID', 'NIO', 'XPEV', 'LI', 'FSR', 'PLUG', 'FCEL', 'BE',
            
            # Retail
            'TGT', 'LOW', 'SBUX', 'NKE', 'LULU', 'GPS', 'ANF', 'AEO',
            
            # Financial
            'BAC', 'WFC', 'C', 'GS', 'MS', 'SCHW', 'BLK',
            
            # Popular momentum stocks
            'GME', 'AMC', 'BBBY', 'BB', 'NOK', 'SPCE', 'WISH', 'CLOV',
        ]
    
    async def scan(
        self,
        symbols: Optional[list[str]] = None,
        include_sentiment: bool = True,
        parallel_limit: int = 10,
    ) -> ScanResult:
        """
        Scan for pre-market gappers.
        
        Args:
            symbols: Specific symbols to scan (None for full universe)
            include_sentiment: Include sentiment analysis
            parallel_limit: Max parallel API calls
            
        Returns:
            ScanResult with gapper stocks
        """
        scan_time = datetime.now()
        
        if symbols is None:
            symbols = await self.load_stock_universe()
        
        logger.info(f"Scanning {len(symbols)} symbols for pre-market gaps...")
        
        gappers = []
        errors = []
        total_scanned = 0
        
        # Process in batches to avoid overwhelming APIs
        semaphore = asyncio.Semaphore(parallel_limit)
        
        async def scan_symbol(symbol: str) -> Optional[GapperStock]:
            nonlocal total_scanned
            async with semaphore:
                try:
                    total_scanned += 1
                    return await self._analyze_symbol(symbol, include_sentiment)
                except Exception as e:
                    logger.debug(f"Error scanning {symbol}: {e}")
                    return None
        
        # Run scans in parallel
        tasks = [scan_symbol(symbol) for symbol in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, GapperStock):
                gappers.append(result)
            elif isinstance(result, Exception):
                errors.append(str(result))
        
        # Sort by score
        gappers = sorted(gappers, key=lambda g: g.total_score, reverse=True)
        
        # Assign ranks
        for i, gapper in enumerate(gappers):
            gapper.rank = i + 1
        
        logger.info(f"Scan complete: {len(gappers)} gappers found out of {total_scanned} scanned")
        
        return ScanResult(
            gappers=gappers,
            scan_time=scan_time,
            total_scanned=total_scanned,
            passed_filters=len(gappers),
            errors=errors[:10],  # Limit errors
        )
    
    async def _analyze_symbol(
        self,
        symbol: str,
        include_sentiment: bool = True,
    ) -> Optional[GapperStock]:
        """
        Analyze a single symbol for gap potential.
        
        Args:
            symbol: Stock symbol
            include_sentiment: Include sentiment analysis
            
        Returns:
            GapperStock if passes filters, None otherwise
        """
        # Get pre-market quote
        response = self.yahoo.get_premarket_quote_sync(symbol)
        
        if not response.success or not response.data:
            return None
        
        data = response.data
        
        pre_market_price = data.get('pre_market_price')
        previous_close = data.get('previous_close')
        
        if pre_market_price is None or previous_close is None:
            return None
        
        if previous_close == 0:
            return None
        
        # Calculate gap
        gap_amount = pre_market_price - previous_close
        gap_percent = (gap_amount / previous_close) * 100
        
        # Determine direction
        if gap_percent > 0.5:
            direction = GapDirection.UP
        elif gap_percent < -0.5:
            direction = GapDirection.DOWN
        else:
            direction = GapDirection.NONE
        
        # Apply filters
        if abs(gap_percent) < self.min_gap_percent:
            return None
        
        if abs(gap_percent) > self.max_gap_percent:
            return None
        
        if pre_market_price < self.min_price or pre_market_price > self.max_price:
            return None
        
        avg_volume = data.get('avg_volume', 0)
        if avg_volume and avg_volume < self.min_avg_volume:
            return None
        
        float_shares = data.get('float_shares')
        if self.max_float and float_shares and float_shares > self.max_float:
            return None
        
        # Calculate volume ratio
        pre_market_volume = data.get('pre_market_volume', 0)
        volume_ratio = 1.0
        if avg_volume and pre_market_volume:
            # Estimate what full day volume would be at this pace
            volume_ratio = (pre_market_volume * 6.5) / avg_volume  # 6.5 trading hours
        
        # Get sentiment if requested
        sentiment_score = 0.0
        sentiment_label = SentimentLabel.NEUTRAL
        news_count = 0
        news_headlines = []
        catalyst = ""
        
        if include_sentiment:
            try:
                news_response = self.yahoo.get_news_sync(symbol, count=10)
                if news_response.success and news_response.data:
                    articles = news_response.data
                    news_count = len(articles)
                    
                    # Get headlines
                    news_headlines = [a.get('title', '') for a in articles[:5]]
                    
                    # Analyze sentiment
                    results, aggregated = self.sentiment.analyze_articles(articles)
                    sentiment_score = aggregated.average_score
                    sentiment_label = aggregated.label
                    
                    # Find potential catalyst
                    if news_headlines:
                        catalyst = news_headlines[0]
            except Exception as e:
                logger.debug(f"Sentiment analysis failed for {symbol}: {e}")
        
        # Calculate total score
        total_score = self._calculate_score(
            gap_percent=gap_percent,
            volume_ratio=volume_ratio,
            sentiment_score=sentiment_score,
            float_shares=float_shares,
            news_count=news_count,
        )
        
        return GapperStock(
            symbol=symbol.upper(),
            company_name=data.get('company_name', symbol),
            previous_close=previous_close,
            pre_market_price=pre_market_price,
            gap_amount=gap_amount,
            gap_percent=gap_percent,
            direction=direction,
            pre_market_volume=pre_market_volume,
            avg_volume=avg_volume,
            volume_ratio=volume_ratio,
            float_shares=float_shares,
            shares_outstanding=data.get('shares_outstanding'),
            market_cap=data.get('market_cap'),
            sentiment_score=sentiment_score,
            sentiment_label=sentiment_label,
            news_count=news_count,
            total_score=total_score,
            catalyst=catalyst,
            news_headlines=news_headlines,
        )
    
    def _calculate_score(
        self,
        gap_percent: float,
        volume_ratio: float,
        sentiment_score: float,
        float_shares: Optional[int],
        news_count: int,
    ) -> float:
        """
        Calculate a composite score for ranking stocks.
        
        Higher score = better potential opportunity.
        
        Args:
            gap_percent: Pre-market gap percentage
            volume_ratio: Pre-market volume vs average
            sentiment_score: News sentiment (-1 to 1)
            float_shares: Number of floating shares
            news_count: Number of recent news articles
            
        Returns:
            Score from 0-100
        """
        score = 0.0
        
        # Gap size component (0-25 points)
        # Sweet spot is 5-15% gaps
        abs_gap = abs(gap_percent)
        if 5 <= abs_gap <= 15:
            gap_score = 25
        elif abs_gap < 5:
            gap_score = abs_gap * 5  # 0-25
        else:
            gap_score = max(0, 25 - (abs_gap - 15))  # Decreasing above 15%
        score += gap_score
        
        # Volume component (0-25 points)
        # Higher volume ratio = stronger move
        if volume_ratio >= 5:
            volume_score = 25
        elif volume_ratio >= 2:
            volume_score = 15 + (volume_ratio - 2) * 3.33
        elif volume_ratio >= 1:
            volume_score = (volume_ratio - 1) * 15
        else:
            volume_score = 0
        score += volume_score
        
        # Sentiment component (0-25 points)
        # Aligned sentiment with gap direction is better
        sentiment_aligned = (sentiment_score > 0 and gap_percent > 0) or \
                           (sentiment_score < 0 and gap_percent < 0)
        if sentiment_aligned:
            sentiment_score_component = abs(sentiment_score) * 25
        else:
            sentiment_score_component = max(0, 12.5 - abs(sentiment_score) * 12.5)
        score += sentiment_score_component
        
        # Catalyst/news component (0-15 points)
        if news_count >= 5:
            news_score = 15
        elif news_count >= 3:
            news_score = 10
        elif news_count >= 1:
            news_score = 5
        else:
            news_score = 0
        score += news_score
        
        # Float component (0-10 points)
        # Low float stocks can have bigger moves
        if float_shares:
            if float_shares < 10_000_000:
                float_score = 10
            elif float_shares < 20_000_000:
                float_score = 7
            elif float_shares < 50_000_000:
                float_score = 4
            else:
                float_score = 0
        else:
            float_score = 5  # Unknown float, neutral
        score += float_score
        
        return round(min(100, max(0, score)), 2)
    
    def scan_sync(
        self,
        symbols: Optional[list[str]] = None,
        include_sentiment: bool = True,
    ) -> ScanResult:
        """Synchronous wrapper for scan()."""
        return asyncio.run(self.scan(symbols, include_sentiment))
    
    async def get_gapper_details(self, symbol: str) -> Optional[GapperStock]:
        """
        Get detailed analysis for a specific symbol.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            GapperStock with full analysis
        """
        return await self._analyze_symbol(symbol, include_sentiment=True)
    
    async def refresh_gapper(self, gapper: GapperStock) -> GapperStock:
        """
        Refresh data for an existing gapper.
        
        Args:
            gapper: Existing GapperStock to refresh
            
        Returns:
            Updated GapperStock
        """
        updated = await self._analyze_symbol(gapper.symbol, include_sentiment=True)
        if updated:
            updated.rank = gapper.rank  # Preserve rank
            return updated
        return gapper
