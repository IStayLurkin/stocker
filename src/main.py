#!/usr/bin/env python3
"""
Stocker - AI-Powered Stock Picker for Linux

Main entry point for the application.
"""

import sys
import asyncio
from pathlib import Path
from typing import Optional

import click
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config, load_config, StockerConfig
from src.utils.sanitizer import CacheManager
from src.api.yahoo import YahooFinanceClient
from src.api.finnhub import FinnhubClient
from src.analysis.sentiment import SentimentEngine
from src.analysis.scanner import PremarketScanner, GapDirection


console = Console()


def setup_logging(config: StockerConfig) -> None:
    """Configure logging based on config."""
    log_file = Path(config.logging.file).expanduser()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger.remove()  # Remove default handler
    
    # Console logging
    logger.add(
        sys.stderr,
        level=config.logging.level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    )
    
    # File logging
    logger.add(
        str(log_file),
        level=config.logging.level,
        rotation=config.logging.rotation,
        retention=config.logging.retention,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )


def create_scanner(config: StockerConfig) -> PremarketScanner:
    """Create and configure the pre-market scanner."""
    # Initialize cache
    cache = None
    if config.data.cache.enabled:
        cache_dir = Path(config.data.cache.directory).expanduser()
        cache = CacheManager(str(cache_dir), default_ttl=config.data.cache.quote_ttl)
    
    # Initialize Yahoo client
    yahoo = YahooFinanceClient(cache_manager=cache)
    
    # Initialize Finnhub client if API key is set
    finnhub = None
    api_keys = config.api_keys.validate_keys()
    if api_keys.get('finnhub'):
        finnhub = FinnhubClient(config.api_keys.finnhub, cache_manager=cache)
    
    # Initialize sentiment engine
    sentiment = SentimentEngine(
        engine=config.sentiment.engine,
        finbert_model=config.sentiment.finbert.model,
        use_gpu=config.sentiment.finbert.use_gpu,
        batch_size=config.sentiment.finbert.batch_size,
        quantize_8bit=config.sentiment.finbert.quantize_8bit,
    )
    
    # Create scanner
    scanner = PremarketScanner(
        yahoo_client=yahoo,
        finnhub_client=finnhub,
        sentiment_engine=sentiment,
        cache_manager=cache,
        min_gap_percent=config.scanner.premarket.min_gap_percent,
        max_gap_percent=config.scanner.premarket.max_gap_percent,
        min_price=config.scanner.premarket.min_price,
        max_price=config.scanner.premarket.max_price,
        min_volume=config.scanner.premarket.min_volume,
        min_avg_volume=config.scanner.premarket.min_avg_volume,
        max_float=config.scanner.premarket.max_float,
    )
    
    return scanner


def display_scan_results(result, show_all: bool = False, limit: int = 20):
    """Display scan results in a formatted table."""
    console.print()
    console.print(Panel.fit(
        f"[bold green]Pre-Market Scan Results[/bold green]\n"
        f"Scanned: {result.total_scanned} | Found: {len(result.gappers)} | "
        f"Time: {result.scan_time.strftime('%H:%M:%S')}",
        border_style="green"
    ))
    
    gappers = result.gappers if show_all else result.gappers[:limit]
    
    if not gappers:
        console.print("[yellow]No stocks matched the criteria.[/yellow]")
        return
    
    # Create table
    table = Table(title="Top Gappers", show_header=True, header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Symbol", style="cyan", width=8)
    table.add_column("Gap %", justify="right", width=8)
    table.add_column("Price", justify="right", width=10)
    table.add_column("Vol Ratio", justify="right", width=10)
    table.add_column("Sentiment", justify="center", width=12)
    table.add_column("Score", justify="right", width=8)
    table.add_column("Catalyst", width=40)
    
    for gapper in gappers:
        # Format gap
        if gapper.direction == GapDirection.UP:
            gap_str = f"[green]+{gapper.gap_percent:.1f}%[/green]"
        else:
            gap_str = f"[red]{gapper.gap_percent:.1f}%[/red]"
        
        # Format sentiment
        if gapper.sentiment_score > 0.3:
            sent_str = f"[green]Bullish ({gapper.sentiment_score:.2f})[/green]"
        elif gapper.sentiment_score < -0.3:
            sent_str = f"[red]Bearish ({gapper.sentiment_score:.2f})[/red]"
        else:
            sent_str = f"[yellow]Neutral ({gapper.sentiment_score:.2f})[/yellow]"
        
        # Format score
        if gapper.total_score >= 70:
            score_str = f"[bold green]{gapper.total_score:.0f}[/bold green]"
        elif gapper.total_score >= 50:
            score_str = f"[yellow]{gapper.total_score:.0f}[/yellow]"
        else:
            score_str = f"{gapper.total_score:.0f}"
        
        table.add_row(
            str(gapper.rank),
            gapper.symbol,
            gap_str,
            f"${gapper.pre_market_price:.2f}",
            f"{gapper.volume_ratio:.1f}x" if gapper.volume_ratio else "N/A",
            sent_str,
            score_str,
            (gapper.catalyst[:37] + "...") if len(gapper.catalyst) > 40 else gapper.catalyst,
        )
    
    console.print(table)
    
    if result.errors:
        console.print(f"\n[dim]({len(result.errors)} errors encountered)[/dim]")


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='Path to config file')
@click.pass_context
def cli(ctx, config):
    """Stocker - AI-Powered Stock Picker for Linux"""
    ctx.ensure_object(dict)
    
    if config:
        ctx.obj['config'] = load_config(Path(config))
    else:
        ctx.obj['config'] = get_config()
    
    setup_logging(ctx.obj['config'])


@cli.command()
@click.option('--min-gap', '-g', type=float, default=None, help='Minimum gap percentage')
@click.option('--max-gap', type=float, default=None, help='Maximum gap percentage')
@click.option('--min-price', type=float, default=None, help='Minimum stock price')
@click.option('--max-price', type=float, default=None, help='Maximum stock price')
@click.option('--no-sentiment', is_flag=True, help='Skip sentiment analysis')
@click.option('--limit', '-l', type=int, default=20, help='Number of results to show')
@click.option('--all', '-a', 'show_all', is_flag=True, help='Show all results')
@click.option('--symbols', '-s', type=str, help='Comma-separated list of symbols to scan')
@click.pass_context
def scan(ctx, min_gap, max_gap, min_price, max_price, no_sentiment, limit, show_all, symbols):
    """Scan for pre-market gappers."""
    config = ctx.obj['config']
    
    # Override config with CLI options
    if min_gap is not None:
        config.scanner.premarket.min_gap_percent = min_gap
    if max_gap is not None:
        config.scanner.premarket.max_gap_percent = max_gap
    if min_price is not None:
        config.scanner.premarket.min_price = min_price
    if max_price is not None:
        config.scanner.premarket.max_price = max_price
    
    scanner = create_scanner(config)
    
    # Parse symbols if provided
    symbol_list = None
    if symbols:
        symbol_list = [s.strip().upper() for s in symbols.split(',')]
    
    console.print("[bold]Starting pre-market scan...[/bold]")
    
    with console.status("[bold green]Scanning...[/bold green]"):
        result = scanner.scan_sync(
            symbols=symbol_list,
            include_sentiment=not no_sentiment,
        )
    
    display_scan_results(result, show_all=show_all, limit=limit)


@cli.command()
@click.argument('symbol')
@click.option('--news', '-n', is_flag=True, help='Show recent news')
@click.option('--sentiment', '-s', is_flag=True, help='Include sentiment analysis')
@click.pass_context
def analyze(ctx, symbol, news, sentiment):
    """Analyze a specific stock."""
    config = ctx.obj['config']
    scanner = create_scanner(config)
    
    symbol = symbol.upper()
    console.print(f"[bold]Analyzing {symbol}...[/bold]")
    
    with console.status("[bold green]Fetching data...[/bold green]"):
        result = asyncio.run(scanner.get_gapper_details(symbol))
    
    if result is None:
        console.print(f"[red]Could not fetch data for {symbol}[/red]")
        return
    
    # Display analysis
    console.print()
    console.print(Panel.fit(
        f"[bold cyan]{result.symbol}[/bold cyan] - {result.company_name}",
        border_style="cyan"
    ))
    
    # Price info
    table = Table(show_header=False, box=None)
    table.add_column("Label", style="dim")
    table.add_column("Value")
    
    gap_color = "green" if result.gap_percent > 0 else "red"
    
    table.add_row("Previous Close", f"${result.previous_close:.2f}")
    table.add_row("Pre-Market Price", f"${result.pre_market_price:.2f}")
    table.add_row("Gap", f"[{gap_color}]{result.gap_percent:+.2f}% (${result.gap_amount:+.2f})[/{gap_color}]")
    table.add_row("Volume Ratio", f"{result.volume_ratio:.2f}x")
    table.add_row("Float", f"{result.float_shares:,.0f}" if result.float_shares else "N/A")
    table.add_row("Market Cap", f"${result.market_cap/1e9:.2f}B" if result.market_cap else "N/A")
    
    if sentiment:
        sent_color = "green" if result.sentiment_score > 0 else "red" if result.sentiment_score < 0 else "yellow"
        table.add_row("Sentiment", f"[{sent_color}]{result.sentiment_label.value} ({result.sentiment_score:.2f})[/{sent_color}]")
    
    table.add_row("Score", f"[bold]{result.total_score:.0f}/100[/bold]")
    
    console.print(table)
    
    if news and result.news_headlines:
        console.print("\n[bold]Recent News:[/bold]")
        for i, headline in enumerate(result.news_headlines, 1):
            console.print(f"  {i}. {headline}")


@cli.command()
@click.option('--format', '-f', type=click.Choice(['csv', 'json']), default='csv', help='Output format')
@click.option('--output', '-o', type=click.Path(), default='watchlist', help='Output file name')
@click.pass_context
def export(ctx, format, output):
    """Export scan results to file."""
    config = ctx.obj['config']
    scanner = create_scanner(config)
    
    console.print("[bold]Running scan for export...[/bold]")
    
    with console.status("[bold green]Scanning...[/bold green]"):
        result = scanner.scan_sync(include_sentiment=True)
    
    if not result.gappers:
        console.print("[yellow]No results to export.[/yellow]")
        return
    
    if format == 'csv':
        import csv
        
        output_file = f"{output}.csv" if not output.endswith('.csv') else output
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Rank', 'Symbol', 'Company', 'Gap%', 'Price', 
                'Volume Ratio', 'Sentiment', 'Score', 'Catalyst'
            ])
            
            for g in result.gappers:
                writer.writerow([
                    g.rank, g.symbol, g.company_name, f"{g.gap_percent:.2f}",
                    f"{g.pre_market_price:.2f}", f"{g.volume_ratio:.2f}",
                    f"{g.sentiment_score:.2f}", f"{g.total_score:.0f}", g.catalyst
                ])
        
        console.print(f"[green]Exported {len(result.gappers)} stocks to {output_file}[/green]")
    
    else:  # JSON
        import json
        
        output_file = f"{output}.json" if not output.endswith('.json') else output
        
        data = {
            'scan_time': result.scan_time.isoformat(),
            'total_scanned': result.total_scanned,
            'gappers': [
                {
                    'rank': g.rank,
                    'symbol': g.symbol,
                    'company_name': g.company_name,
                    'gap_percent': g.gap_percent,
                    'pre_market_price': g.pre_market_price,
                    'previous_close': g.previous_close,
                    'volume_ratio': g.volume_ratio,
                    'sentiment_score': g.sentiment_score,
                    'total_score': g.total_score,
                    'catalyst': g.catalyst,
                    'news_headlines': g.news_headlines,
                }
                for g in result.gappers
            ]
        }
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        console.print(f"[green]Exported {len(result.gappers)} stocks to {output_file}[/green]")


@cli.command()
@click.pass_context
def gui(ctx):
    """Launch the graphical user interface."""
    console.print("[bold]Launching Stocker GUI...[/bold]")
    
    try:
        from src.ui.main_window import run_app
        run_app(ctx.obj['config'])
    except ImportError as e:
        console.print(f"[red]Failed to import GUI modules: {e}[/red]")
        console.print("[yellow]Install PyQt6 with: pip install PyQt6[/yellow]")
        sys.exit(1)


@cli.command()
@click.pass_context
def config_check(ctx):
    """Check configuration and API key status."""
    config = ctx.obj['config']
    
    console.print(Panel.fit("[bold]Configuration Status[/bold]", border_style="blue"))
    
    # API Keys
    api_status = config.api_keys.validate_keys()
    
    console.print("\n[bold]API Keys:[/bold]")
    for api, configured in api_status.items():
        status = "[green]✓ Configured[/green]" if configured else "[red]✗ Not set[/red]"
        console.print(f"  {api}: {status}")
    
    # Scanner settings
    console.print("\n[bold]Scanner Settings:[/bold]")
    console.print(f"  Min Gap: {config.scanner.premarket.min_gap_percent}%")
    console.print(f"  Max Gap: {config.scanner.premarket.max_gap_percent}%")
    console.print(f"  Price Range: ${config.scanner.premarket.min_price} - ${config.scanner.premarket.max_price}")
    
    # Sentiment settings
    console.print("\n[bold]Sentiment Analysis:[/bold]")
    console.print(f"  Engine: {config.sentiment.engine}")
    console.print(f"  Enabled: {'Yes' if config.sentiment.enabled else 'No'}")
    
    # GPU status
    console.print("\n[bold]GPU Status:[/bold]")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            console.print(f"  [green]✓ GPU Available: {gpu_name} ({gpu_mem:.1f} GB)[/green]")
        else:
            console.print("  [yellow]No CUDA GPU available[/yellow]")
    except ImportError:
        console.print("  [yellow]PyTorch not installed[/yellow]")


def main():
    """Main entry point."""
    cli(obj={})


if __name__ == '__main__':
    main()
