"""
Analysis engines for stock screening and sentiment.

Includes:
- Pre-market gap scanner
- VADER sentiment analysis
- FinBERT sentiment analysis (GPU-accelerated)
"""

from .sentiment import (
    SentimentEngine,
    SentimentResult,
    AggregatedSentiment,
    SentimentLabel,
    VADERAnalyzer,
    FinBERTAnalyzer,
)
from .scanner import (
    PremarketScanner,
    GapperStock,
    ScanResult,
    GapDirection,
)

__all__ = [
    'SentimentEngine',
    'SentimentResult',
    'AggregatedSentiment',
    'SentimentLabel',
    'VADERAnalyzer',
    'FinBERTAnalyzer',
    'PremarketScanner',
    'GapperStock',
    'ScanResult',
    'GapDirection',
]
