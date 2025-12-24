# 🚀 Stocker - AI-Powered Stock Picker for Linux

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Linux](https://img.shields.io/badge/platform-Linux-green.svg)](https://www.linux.org/)

**Stocker** is an open-source, AI-powered stock screening and analysis tool designed for Linux. It identifies potential momentum stocks that may surge after market open using a combination of pre-market data analysis, news sentiment analysis, and technical indicators.

![Stocker Screenshot](docs/screenshot.png)

## ✨ Features

### 📊 Multi-Source Data Integration
- **Alpha Vantage** - Real-time & historical quotes, news sentiment
- **Finnhub** - Pre-market data, company news, social sentiment
- **Yahoo Finance** - Free EOD data, fundamentals, volume analysis
- **NewsAPI** - Broad news coverage for sentiment analysis

### 🧠 AI-Powered Analysis
- **News Sentiment Analysis** - VADER + optional FinBERT transformer models
- **GPU Acceleration** - Leverage NVIDIA GPUs (RTX 3090 Ti optimized) for ML inference
- **Pattern Recognition** - Identify gap-and-go setups, momentum patterns
- **Multi-factor Scoring** - Combined technical + sentiment + volume signals

### 🔍 Pre-Market Screening
- **Gap Detection** - Identify stocks gapping up/down in pre-market
- **Volume Analysis** - Unusual volume detection relative to averages
- **Catalyst Identification** - Link price moves to news catalysts
- **Float Analysis** - Low float momentum plays

### 🛡️ Self-Sanitizing Data Pipeline
- Automatic data validation and cleaning
- Outlier detection and handling
- API rate limiting and caching
- Stale data expiration
- Error recovery and logging

### 🖥️ Native Linux Desktop App
- Modern PyQt6 interface
- Real-time updates via WebSocket
- Customizable watchlists
- Export to CSV/JSON
- System tray integration

## 🔧 Requirements

### Hardware (Optimized For)
- **CPU**: Intel i9-14900K (or equivalent)
- **GPU**: NVIDIA RTX 3090 Ti (for accelerated ML inference)
- **RAM**: 64GB DDR5 (for large dataset processing)
- **Storage**: SSD recommended for cache

### Software
- **OS**: Linux (tested on Arch, Ubuntu 24.04+, Fedora 40+)
- **Python**: 3.11+
- **CUDA**: 12.0+ (optional, for GPU acceleration)

## 📦 Installation

### Quick Install
```bash
# Clone the repository
git clone https://github.com/IStayLurkin/stocker.git
cd stocker

# Run the install script
./scripts/install.sh
```

### Manual Install
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# For GPU support (optional)
pip install -r requirements-gpu.txt

# Copy and configure settings
cp config/config.example.yaml config/config.yaml
# Edit config/config.yaml with your API keys
```

## 🔑 API Keys Setup

Stocker uses multiple free APIs. Get your keys here:

| API | Free Tier | Get Key |
|-----|-----------|---------|
| Alpha Vantage | 25 req/day | [alphavantage.co](https://www.alphavantage.co/support/#api-key) |
| Finnhub | 60 req/min | [finnhub.io](https://finnhub.io/register) |
| NewsAPI | 100 req/day | [newsapi.org](https://newsapi.org/register) |

Add keys to `config/config.yaml`:
```yaml
api_keys:
  alpha_vantage: "YOUR_KEY"
  finnhub: "YOUR_KEY"
  newsapi: "YOUR_KEY"
```

## 🚀 Usage

### Launch GUI
```bash
./scripts/run.sh
# or
python -m stocker.main
```

### CLI Mode
```bash
# Scan for pre-market gappers
stocker scan --premarket --min-gap 4.0

# Analyze specific ticker
stocker analyze AAPL --sentiment --technical

# Export watchlist
stocker export --format csv --output watchlist.csv
```

### Python API
```python
from stocker import StockAnalyzer, PremarketScanner

# Initialize scanner
scanner = PremarketScanner()

# Get today's gappers with sentiment
gappers = scanner.scan(
    min_gap_percent=4.0,
    min_volume=100000,
    include_sentiment=True
)

for stock in gappers:
    print(f"{stock.symbol}: {stock.gap_percent:.1f}% gap, "
          f"Sentiment: {stock.sentiment_score:.2f}")
```

## 📈 Trading Strategy

Stocker is designed around the **Gap and Go** momentum strategy:

1. **Pre-Market Scan** (4:00 AM - 9:30 AM ET)
   - Identify stocks gapping 4%+ on above-average volume
   - Confirm catalyst via news sentiment analysis
   - Check float size (low float = higher volatility)

2. **Entry Signals**
   - Break above pre-market high
   - Strong positive sentiment (>0.6 score)
   - Volume confirmation (2x+ average)

3. **Risk Management**
   - Stop loss below pre-market low
   - Take profits on spike (10-20%+ moves)
   - Exit by 10:30 AM if no momentum

⚠️ **DISCLAIMER**: This tool is for educational purposes. Trading stocks involves significant risk. Past performance does not guarantee future results. Always do your own research.

## 🏗️ Architecture

```
stocker/
├── src/
│   ├── api/              # Data source integrations
│   │   ├── alpha_vantage.py
│   │   ├── finnhub.py
│   │   ├── yahoo.py
│   │   └── newsapi.py
│   ├── analysis/         # Analysis engines
│   │   ├── sentiment.py  # NLP sentiment analysis
│   │   ├── technical.py  # Technical indicators
│   │   ├── scanner.py    # Pre-market scanner
│   │   └── scorer.py     # Multi-factor scoring
│   ├── models/           # ML models
│   │   └── finbert.py    # FinBERT sentiment model
│   ├── ui/               # PyQt6 GUI
│   │   ├── main_window.py
│   │   ├── scanner_widget.py
│   │   └── chart_widget.py
│   └── utils/            # Utilities
│       ├── cache.py      # Data caching
│       ├── sanitizer.py  # Data cleaning
│       └── config.py     # Configuration
├── config/               # Configuration files
├── tests/                # Unit tests
├── scripts/              # Helper scripts
└── docs/                 # Documentation
```

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

```bash
# Run tests
pytest tests/

# Run linting
ruff check src/

# Format code
black src/
```

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Alpha Vantage](https://www.alphavantage.co/) for market data APIs
- [Finnhub](https://finnhub.io/) for real-time data and sentiment
- [NLTK](https://www.nltk.org/) for VADER sentiment analysis
- [Hugging Face](https://huggingface.co/) for FinBERT models
- [PyQt](https://www.riverbankcomputing.com/software/pyqt/) for the GUI framework

---

**Built with ❤️ for the open-source trading community**
