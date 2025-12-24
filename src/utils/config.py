"""
Configuration management for Stocker.
Loads settings from YAML config file with validation and defaults.
"""

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings
from loguru import logger


class APIKeysConfig(BaseModel):
    """API key configuration."""
    alpha_vantage: str = ""
    finnhub: str = ""
    newsapi: str = ""
    
    def validate_keys(self) -> dict[str, bool]:
        """Check which API keys are configured."""
        return {
            "alpha_vantage": bool(self.alpha_vantage and self.alpha_vantage != "YOUR_ALPHA_VANTAGE_KEY"),
            "finnhub": bool(self.finnhub and self.finnhub != "YOUR_FINNHUB_KEY"),
            "newsapi": bool(self.newsapi and self.newsapi != "YOUR_NEWSAPI_KEY"),
        }


class PremarketConfig(BaseModel):
    """Pre-market scanner configuration."""
    enabled: bool = True
    min_gap_percent: float = 4.0
    max_gap_percent: float = 50.0
    min_volume: int = 50000
    min_avg_volume: int = 500000
    min_price: float = 1.0
    max_price: float = 100.0
    max_float: int = 50_000_000


class ScheduleConfig(BaseModel):
    """Scan scheduling configuration."""
    start_time: str = "04:00"
    end_time: str = "09:30"
    interval: int = 60


class ScannerConfig(BaseModel):
    """Scanner configuration."""
    premarket: PremarketConfig = Field(default_factory=PremarketConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    watchlist: list[str] = Field(default_factory=list)


class SentimentThresholds(BaseModel):
    """Sentiment thresholds."""
    bullish: float = 0.3
    bearish: float = -0.3
    strong_bullish: float = 0.6
    strong_bearish: float = -0.6


class FinBERTConfig(BaseModel):
    """FinBERT model configuration."""
    model: str = "ProsusAI/finbert"
    use_gpu: bool = True
    batch_size: int = 16
    quantize_8bit: bool = False


class SentimentConfig(BaseModel):
    """Sentiment analysis configuration."""
    enabled: bool = True
    engine: str = "vader"  # "vader" or "finbert"
    min_articles: int = 3
    news_lookback_hours: int = 24
    thresholds: SentimentThresholds = Field(default_factory=SentimentThresholds)
    finbert: FinBERTConfig = Field(default_factory=FinBERTConfig)


class RSIConfig(BaseModel):
    """RSI indicator configuration."""
    enabled: bool = True
    period: int = 14
    overbought: int = 70
    oversold: int = 30


class MACDConfig(BaseModel):
    """MACD indicator configuration."""
    enabled: bool = True
    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9


class VolumeSMAConfig(BaseModel):
    """Volume SMA configuration."""
    enabled: bool = True
    period: int = 20


class ATRConfig(BaseModel):
    """ATR configuration."""
    enabled: bool = True
    period: int = 14


class IndicatorsConfig(BaseModel):
    """Technical indicators configuration."""
    rsi: RSIConfig = Field(default_factory=RSIConfig)
    macd: MACDConfig = Field(default_factory=MACDConfig)
    volume_sma: VolumeSMAConfig = Field(default_factory=VolumeSMAConfig)
    atr: ATRConfig = Field(default_factory=ATRConfig)


class SupportResistanceConfig(BaseModel):
    """Support/Resistance configuration."""
    enabled: bool = True
    lookback_days: int = 20


class TechnicalConfig(BaseModel):
    """Technical analysis configuration."""
    indicators: IndicatorsConfig = Field(default_factory=IndicatorsConfig)
    support_resistance: SupportResistanceConfig = Field(default_factory=SupportResistanceConfig)


class ScoringWeights(BaseModel):
    """Scoring weight distribution."""
    gap_size: float = 0.20
    volume_ratio: float = 0.20
    sentiment: float = 0.25
    technical: float = 0.20
    catalyst_strength: float = 0.15
    
    @field_validator('*')
    @classmethod
    def validate_weight(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Weight must be between 0 and 1")
        return v


class ScoringAdjustments(BaseModel):
    """Score adjustments."""
    low_float_bonus: int = 5
    fresh_catalyst_bonus: int = 10
    extended_penalty: int = -15


class ScoringConfig(BaseModel):
    """Scoring system configuration."""
    weights: ScoringWeights = Field(default_factory=ScoringWeights)
    min_score: int = 50
    adjustments: ScoringAdjustments = Field(default_factory=ScoringAdjustments)


class CacheConfig(BaseModel):
    """Cache configuration."""
    enabled: bool = True
    directory: str = "~/.cache/stocker"
    quote_ttl: int = 30
    news_ttl: int = 300
    historical_ttl: int = 3600


class SanitizeConfig(BaseModel):
    """Data sanitization configuration."""
    enabled: bool = True
    outlier_std: float = 3.0
    missing_data: str = "ffill"
    validate_prices: bool = True


class RateLimitConfig(BaseModel):
    """Rate limiting configuration."""
    alpha_vantage: int = 5
    finnhub: int = 60
    newsapi: int = 10
    yahoo: int = 100


class DataConfig(BaseModel):
    """Data management configuration."""
    cache: CacheConfig = Field(default_factory=CacheConfig)
    sanitize: SanitizeConfig = Field(default_factory=SanitizeConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)


class WindowConfig(BaseModel):
    """Window configuration."""
    width: int = 1920
    height: int = 1080


class CandlestickColors(BaseModel):
    """Candlestick chart colors."""
    up: str = "#26a69a"
    down: str = "#ef5350"


class VolumeColors(BaseModel):
    """Volume chart colors."""
    up: str = "#26a69a80"
    down: str = "#ef535080"


class ChartsConfig(BaseModel):
    """Chart configuration."""
    candlestick_colors: CandlestickColors = Field(default_factory=CandlestickColors)
    volume_colors: VolumeColors = Field(default_factory=VolumeColors)


class NotificationsConfig(BaseModel):
    """Notification configuration."""
    enabled: bool = True
    sound_alerts: bool = True
    alert_threshold: int = 80


class SystemTrayConfig(BaseModel):
    """System tray configuration."""
    enabled: bool = True
    minimize_to_tray: bool = True


class UIConfig(BaseModel):
    """User interface configuration."""
    theme: str = "dark"
    refresh_rate: int = 1000
    window: WindowConfig = Field(default_factory=WindowConfig)
    charts: ChartsConfig = Field(default_factory=ChartsConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    system_tray: SystemTrayConfig = Field(default_factory=SystemTrayConfig)


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    file: str = "~/.local/share/stocker/logs/stocker.log"
    rotation: str = "10 MB"
    retention: str = "7 days"
    log_api_calls: bool = False


class GPUConfig(BaseModel):
    """GPU configuration."""
    enabled: bool = True
    device_id: int = -1
    memory_fraction: float = 0.8


class MemoryConfig(BaseModel):
    """Memory management configuration."""
    max_cache_size: int = 4096
    batch_size: int = 100


class PerformanceConfig(BaseModel):
    """Performance configuration."""
    workers: int = 0
    gpu: GPUConfig = Field(default_factory=GPUConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)


class StockerConfig(BaseModel):
    """Main Stocker configuration."""
    api_keys: APIKeysConfig = Field(default_factory=APIKeysConfig)
    scanner: ScannerConfig = Field(default_factory=ScannerConfig)
    sentiment: SentimentConfig = Field(default_factory=SentimentConfig)
    technical: TechnicalConfig = Field(default_factory=TechnicalConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)


def get_config_path() -> Path:
    """Get the configuration file path."""
    # Check for config in order of priority
    paths = [
        Path("config/config.yaml"),
        Path("config.yaml"),
        Path.home() / ".config" / "stocker" / "config.yaml",
        Path("/etc/stocker/config.yaml"),
    ]
    
    for path in paths:
        if path.exists():
            return path
    
    # Return default path (will use defaults)
    return paths[0]


def load_config(config_path: Optional[Path] = None) -> StockerConfig:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = get_config_path()
    
    config_data = {}
    
    if config_path.exists():
        logger.info(f"Loading configuration from {config_path}")
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f) or {}
    else:
        logger.warning(f"Configuration file not found at {config_path}, using defaults")
    
    # Expand user paths
    if 'data' in config_data and 'cache' in config_data['data']:
        config_data['data']['cache']['directory'] = str(
            Path(config_data['data']['cache'].get('directory', '~/.cache/stocker')).expanduser()
        )
    
    if 'logging' in config_data:
        config_data['logging']['file'] = str(
            Path(config_data['logging'].get('file', '~/.local/share/stocker/logs/stocker.log')).expanduser()
        )
    
    return StockerConfig(**config_data)


# Global config instance
_config: Optional[StockerConfig] = None


def get_config() -> StockerConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config(config_path: Optional[Path] = None) -> StockerConfig:
    """Reload configuration from file."""
    global _config
    _config = load_config(config_path)
    return _config
