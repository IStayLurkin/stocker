"""
Data Sanitizer - Self-cleaning data pipeline for stock data.
Handles outlier detection, missing data, validation, and normalization.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional, Union
import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class SanitizationResult:
    """Result of data sanitization."""
    data: pd.DataFrame
    records_removed: int
    records_modified: int
    outliers_detected: int
    missing_filled: int
    warnings: list[str]
    
    @property
    def is_clean(self) -> bool:
        return len(self.warnings) == 0


class DataSanitizer:
    """
    Self-sanitizing data pipeline for stock market data.
    
    Features:
    - Outlier detection and removal
    - Missing data handling
    - Price validation (negative prices, extreme moves)
    - Volume anomaly detection
    - Timestamp validation
    - Data type normalization
    """
    
    def __init__(
        self,
        outlier_std: float = 3.0,
        missing_data_method: str = "ffill",
        validate_prices: bool = True,
        max_price_change_pct: float = 100.0,
        min_volume: int = 0,
    ):
        """
        Initialize the data sanitizer.
        
        Args:
            outlier_std: Standard deviations for outlier detection
            missing_data_method: Method to fill missing data ('ffill', 'interpolate', 'drop')
            validate_prices: Whether to validate price sanity
            max_price_change_pct: Maximum allowed single-period price change percentage
            min_volume: Minimum valid volume
        """
        self.outlier_std = outlier_std
        self.missing_data_method = missing_data_method
        self.validate_prices = validate_prices
        self.max_price_change_pct = max_price_change_pct
        self.min_volume = min_volume
    
    def sanitize_ohlcv(self, df: pd.DataFrame) -> SanitizationResult:
        """
        Sanitize OHLCV (Open, High, Low, Close, Volume) data.
        
        Args:
            df: DataFrame with OHLCV columns
            
        Returns:
            SanitizationResult with cleaned data and statistics
        """
        if df.empty:
            return SanitizationResult(
                data=df,
                records_removed=0,
                records_modified=0,
                outliers_detected=0,
                missing_filled=0,
                warnings=["Empty DataFrame provided"]
            )
        
        original_len = len(df)
        warnings = []
        records_modified = 0
        outliers_detected = 0
        missing_filled = 0
        
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Normalize column names
        df = self._normalize_columns(df)
        
        # Validate required columns exist
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            warnings.append(f"Missing required columns: {missing_cols}")
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        if missing_before > 0:
            df, filled = self._handle_missing_data(df)
            missing_filled = filled
            if filled > 0:
                records_modified += filled
                logger.debug(f"Filled {filled} missing values")
        
        # Validate and fix OHLC relationships
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            df, fixes = self._fix_ohlc_relationships(df)
            if fixes > 0:
                records_modified += fixes
                warnings.append(f"Fixed {fixes} OHLC relationship violations")
        
        # Remove negative prices
        if self.validate_prices:
            price_cols = [col for col in ['open', 'high', 'low', 'close'] if col in df.columns]
            for col in price_cols:
                negatives = (df[col] < 0).sum()
                if negatives > 0:
                    df.loc[df[col] < 0, col] = np.nan
                    warnings.append(f"Found {negatives} negative values in {col}")
                    outliers_detected += negatives
        
        # Detect and handle outliers
        if 'close' in df.columns:
            df, outliers = self._detect_outliers(df, 'close')
            outliers_detected += outliers
        
        # Detect extreme price changes
        if self.validate_prices and 'close' in df.columns:
            df, extremes = self._detect_extreme_moves(df)
            if extremes > 0:
                warnings.append(f"Detected {extremes} extreme price movements (>{self.max_price_change_pct}%)")
                outliers_detected += extremes
        
        # Validate volume
        if 'volume' in df.columns:
            invalid_vol = (df['volume'] < self.min_volume).sum()
            if invalid_vol > 0:
                df.loc[df['volume'] < self.min_volume, 'volume'] = np.nan
                warnings.append(f"Found {invalid_vol} invalid volume entries")
        
        # Final cleanup - drop any remaining NaN rows
        final_missing = df.isnull().any(axis=1).sum()
        if final_missing > 0 and self.missing_data_method == 'drop':
            df = df.dropna()
        
        records_removed = original_len - len(df)
        
        return SanitizationResult(
            data=df,
            records_removed=records_removed,
            records_modified=records_modified,
            outliers_detected=outliers_detected,
            missing_filled=missing_filled,
            warnings=warnings
        )
    
    def sanitize_quote(self, quote: dict[str, Any]) -> dict[str, Any]:
        """
        Sanitize a single quote dictionary.
        
        Args:
            quote: Dictionary with quote data
            
        Returns:
            Sanitized quote dictionary
        """
        sanitized = {}
        
        # Normalize keys to lowercase
        for key, value in quote.items():
            norm_key = key.lower().replace(' ', '_')
            
            # Handle numeric fields
            if norm_key in ['price', 'open', 'high', 'low', 'close', 'change', 'change_percent']:
                try:
                    sanitized[norm_key] = float(value) if value is not None else None
                except (ValueError, TypeError):
                    sanitized[norm_key] = None
            
            # Handle volume
            elif norm_key in ['volume', 'avg_volume', 'shares']:
                try:
                    sanitized[norm_key] = int(float(value)) if value is not None else None
                except (ValueError, TypeError):
                    sanitized[norm_key] = None
            
            # Handle timestamps
            elif norm_key in ['timestamp', 'date', 'datetime', 'time']:
                sanitized[norm_key] = self._parse_timestamp(value)
            
            # Pass through other fields
            else:
                sanitized[norm_key] = value
        
        # Validate price sanity
        if self.validate_prices:
            for field in ['price', 'open', 'high', 'low', 'close']:
                if field in sanitized and sanitized[field] is not None:
                    if sanitized[field] < 0:
                        logger.warning(f"Negative price detected in {field}: {sanitized[field]}")
                        sanitized[field] = None
        
        return sanitized
    
    def sanitize_news(self, articles: list[dict]) -> list[dict]:
        """
        Sanitize news articles data.
        
        Args:
            articles: List of article dictionaries
            
        Returns:
            List of sanitized articles
        """
        sanitized = []
        
        for article in articles:
            clean_article = {}
            
            # Required fields
            title = article.get('title', article.get('headline', ''))
            if not title or len(title.strip()) < 5:
                continue  # Skip articles without meaningful titles
            
            clean_article['title'] = self._clean_text(title)
            
            # Optional fields
            description = article.get('description', article.get('summary', ''))
            clean_article['description'] = self._clean_text(description) if description else ''
            
            content = article.get('content', article.get('body', ''))
            clean_article['content'] = self._clean_text(content) if content else ''
            
            # Source
            source = article.get('source', {})
            if isinstance(source, dict):
                clean_article['source'] = source.get('name', 'Unknown')
            else:
                clean_article['source'] = str(source) if source else 'Unknown'
            
            # URL
            clean_article['url'] = article.get('url', article.get('link', ''))
            
            # Timestamp
            published = article.get('publishedAt', article.get('published', article.get('datetime')))
            clean_article['published_at'] = self._parse_timestamp(published)
            
            # Symbols/Tickers
            symbols = article.get('symbols', article.get('tickers', []))
            if isinstance(symbols, str):
                symbols = [s.strip() for s in symbols.split(',')]
            clean_article['symbols'] = [s.upper() for s in symbols if s]
            
            sanitized.append(clean_article)
        
        return sanitized
    
    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to lowercase with underscores."""
        df.columns = [col.lower().replace(' ', '_') for col in df.columns]
        
        # Common column name mappings
        column_map = {
            '1._open': 'open',
            '2._high': 'high',
            '3._low': 'low',
            '4._close': 'close',
            '5._volume': 'volume',
            'adj_close': 'adjusted_close',
            'adj._close': 'adjusted_close',
        }
        
        df = df.rename(columns=column_map)
        return df
    
    def _handle_missing_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Handle missing data according to configured method."""
        filled = 0
        
        if self.missing_data_method == 'ffill':
            # Forward fill then backward fill for leading NaNs
            missing_before = df.isnull().sum().sum()
            df = df.ffill().bfill()
            filled = missing_before - df.isnull().sum().sum()
            
        elif self.missing_data_method == 'interpolate':
            missing_before = df.isnull().sum().sum()
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
            df = df.ffill().bfill()  # Handle edges
            filled = missing_before - df.isnull().sum().sum()
            
        elif self.missing_data_method == 'drop':
            missing_rows = df.isnull().any(axis=1).sum()
            df = df.dropna()
            filled = 0  # We're dropping, not filling
            
        return df, filled
    
    def _fix_ohlc_relationships(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Fix OHLC relationship violations (e.g., high < low)."""
        fixes = 0
        
        # High must be >= Open, Close, Low
        mask = df['high'] < df[['open', 'close', 'low']].max(axis=1)
        if mask.any():
            df.loc[mask, 'high'] = df.loc[mask, ['open', 'close', 'low']].max(axis=1)
            fixes += mask.sum()
        
        # Low must be <= Open, Close, High
        mask = df['low'] > df[['open', 'close', 'high']].min(axis=1)
        if mask.any():
            df.loc[mask, 'low'] = df.loc[mask, ['open', 'close', 'high']].min(axis=1)
            fixes += mask.sum()
        
        return df, fixes
    
    def _detect_outliers(self, df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, int]:
        """Detect and handle outliers using Z-score method."""
        if column not in df.columns:
            return df, 0
        
        values = df[column].dropna()
        if len(values) < 10:  # Need enough data points
            return df, 0
        
        mean = values.mean()
        std = values.std()
        
        if std == 0:
            return df, 0
        
        z_scores = np.abs((df[column] - mean) / std)
        outliers = z_scores > self.outlier_std
        outlier_count = outliers.sum()
        
        if outlier_count > 0:
            logger.debug(f"Detected {outlier_count} outliers in {column}")
            # Replace outliers with NaN for later handling
            df.loc[outliers, column] = np.nan
        
        return df, outlier_count
    
    def _detect_extreme_moves(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Detect extreme single-period price moves."""
        if 'close' not in df.columns or len(df) < 2:
            return df, 0
        
        pct_change = df['close'].pct_change().abs() * 100
        extreme = pct_change > self.max_price_change_pct
        extreme_count = extreme.sum()
        
        if extreme_count > 0:
            # Flag these but don't necessarily remove - could be legit (splits, etc.)
            logger.warning(f"Detected {extreme_count} extreme price moves (>{self.max_price_change_pct}%)")
        
        return df, extreme_count
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not text:
            return ""
        
        # Remove HTML tags
        import re
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        return text.strip()
    
    def _parse_timestamp(self, value: Any) -> Optional[datetime]:
        """Parse various timestamp formats."""
        if value is None:
            return None
        
        if isinstance(value, datetime):
            return value
        
        if isinstance(value, (int, float)):
            # Unix timestamp
            try:
                if value > 1e12:  # Milliseconds
                    value = value / 1000
                return datetime.fromtimestamp(value)
            except (ValueError, OSError):
                return None
        
        if isinstance(value, str):
            formats = [
                '%Y-%m-%dT%H:%M:%SZ',
                '%Y-%m-%dT%H:%M:%S.%fZ',
                '%Y-%m-%dT%H:%M:%S',
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d',
                '%Y/%m/%d',
                '%m/%d/%Y',
            ]
            
            for fmt in formats:
                try:
                    return datetime.strptime(value, fmt)
                except ValueError:
                    continue
        
        return None


class CacheManager:
    """
    Cache manager with automatic expiration and cleanup.
    """
    
    def __init__(self, cache_dir: str, default_ttl: int = 300):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Directory to store cache files
            default_ttl: Default time-to-live in seconds
        """
        from pathlib import Path
        import diskcache
        
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache = diskcache.Cache(str(self.cache_dir))
        self.default_ttl = default_ttl
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        return self.cache.get(key)
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set value in cache with TTL."""
        expire = ttl if ttl is not None else self.default_ttl
        self.cache.set(key, value, expire=expire)
    
    def delete(self, key: str) -> None:
        """Delete value from cache."""
        self.cache.delete(key)
    
    def clear(self) -> None:
        """Clear all cached values."""
        self.cache.clear()
    
    def cleanup(self) -> int:
        """Remove expired entries."""
        return self.cache.expire()
    
    def stats(self) -> dict:
        """Get cache statistics."""
        return {
            'size': len(self.cache),
            'volume': self.cache.volume(),
            'directory': str(self.cache_dir),
        }
