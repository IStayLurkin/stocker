"""
Main Window for Stocker GUI.

PyQt6-based graphical interface for stock screening and analysis.
"""

import sys
import asyncio
from datetime import datetime
from typing import Optional, List
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QSpinBox,
    QDoubleSpinBox, QComboBox, QCheckBox, QGroupBox, QSplitter,
    QTextEdit, QStatusBar, QToolBar, QMessageBox, QHeaderView,
    QProgressBar, QTabWidget, QLineEdit, QFrame, QGridLayout,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QAction, QIcon, QFont, QColor

from loguru import logger

# Try to import qdarkstyle for dark theme
try:
    import qdarkstyle
    DARK_STYLE_AVAILABLE = True
except ImportError:
    DARK_STYLE_AVAILABLE = False

from ..utils.config import StockerConfig, get_config
from ..utils.sanitizer import CacheManager
from ..api.yahoo import YahooFinanceClient
from ..api.finnhub import FinnhubClient
from ..analysis.sentiment import SentimentEngine
from ..analysis.scanner import PremarketScanner, GapperStock, ScanResult, GapDirection


class ScanWorker(QThread):
    """Background worker thread for running scans."""
    
    finished = pyqtSignal(object)  # ScanResult
    progress = pyqtSignal(str)
    error = pyqtSignal(str)
    
    def __init__(self, scanner: PremarketScanner, symbols: Optional[List[str]] = None,
                 include_sentiment: bool = True):
        super().__init__()
        self.scanner = scanner
        self.symbols = symbols
        self.include_sentiment = include_sentiment
    
    def run(self):
        """Execute the scan in background thread."""
        try:
            self.progress.emit("Starting scan...")
            
            # Run async scan in new event loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                result = loop.run_until_complete(
                    self.scanner.scan(
                        symbols=self.symbols,
                        include_sentiment=self.include_sentiment,
                    )
                )
                self.finished.emit(result)
            finally:
                loop.close()
                
        except Exception as e:
            logger.error(f"Scan error: {e}")
            self.error.emit(str(e))


class StockDetailPanel(QWidget):
    """Panel showing detailed stock information."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
    
    def setup_ui(self):
        """Set up the detail panel UI."""
        layout = QVBoxLayout(self)
        
        # Header
        self.symbol_label = QLabel("Select a stock")
        self.symbol_label.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        layout.addWidget(self.symbol_label)
        
        # Price info
        price_group = QGroupBox("Price Information")
        price_layout = QGridLayout()
        
        self.prev_close_label = QLabel("--")
        self.premarket_label = QLabel("--")
        self.gap_label = QLabel("--")
        self.volume_label = QLabel("--")
        
        price_layout.addWidget(QLabel("Previous Close:"), 0, 0)
        price_layout.addWidget(self.prev_close_label, 0, 1)
        price_layout.addWidget(QLabel("Pre-Market:"), 1, 0)
        price_layout.addWidget(self.premarket_label, 1, 1)
        price_layout.addWidget(QLabel("Gap:"), 2, 0)
        price_layout.addWidget(self.gap_label, 2, 1)
        price_layout.addWidget(QLabel("Volume Ratio:"), 3, 0)
        price_layout.addWidget(self.volume_label, 3, 1)
        
        price_group.setLayout(price_layout)
        layout.addWidget(price_group)
        
        # Sentiment info
        sentiment_group = QGroupBox("Sentiment Analysis")
        sentiment_layout = QGridLayout()
        
        self.sentiment_score_label = QLabel("--")
        self.sentiment_label = QLabel("--")
        self.news_count_label = QLabel("--")
        
        sentiment_layout.addWidget(QLabel("Score:"), 0, 0)
        sentiment_layout.addWidget(self.sentiment_score_label, 0, 1)
        sentiment_layout.addWidget(QLabel("Label:"), 1, 0)
        sentiment_layout.addWidget(self.sentiment_label, 1, 1)
        sentiment_layout.addWidget(QLabel("News Count:"), 2, 0)
        sentiment_layout.addWidget(self.news_count_label, 2, 1)
        
        sentiment_group.setLayout(sentiment_layout)
        layout.addWidget(sentiment_group)
        
        # Score
        score_group = QGroupBox("Overall Score")
        score_layout = QVBoxLayout()
        
        self.score_label = QLabel("--")
        self.score_label.setFont(QFont("Arial", 24, QFont.Weight.Bold))
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(0)
        
        score_layout.addWidget(self.score_label)
        score_layout.addWidget(self.score_bar)
        
        score_group.setLayout(score_layout)
        layout.addWidget(score_group)
        
        # News headlines
        news_group = QGroupBox("Recent News")
        news_layout = QVBoxLayout()
        
        self.news_text = QTextEdit()
        self.news_text.setReadOnly(True)
        self.news_text.setMaximumHeight(150)
        
        news_layout.addWidget(self.news_text)
        news_group.setLayout(news_layout)
        layout.addWidget(news_group)
        
        layout.addStretch()
    
    def update_stock(self, gapper: GapperStock):
        """Update panel with stock data."""
        self.symbol_label.setText(f"{gapper.symbol} - {gapper.company_name}")
        
        # Price info
        self.prev_close_label.setText(f"${gapper.previous_close:.2f}")
        self.premarket_label.setText(f"${gapper.pre_market_price:.2f}")
        
        gap_text = f"{gapper.gap_percent:+.2f}% (${gapper.gap_amount:+.2f})"
        if gapper.gap_percent > 0:
            self.gap_label.setStyleSheet("color: #00ff00;")
        else:
            self.gap_label.setStyleSheet("color: #ff4444;")
        self.gap_label.setText(gap_text)
        
        self.volume_label.setText(f"{gapper.volume_ratio:.2f}x")
        
        # Sentiment
        self.sentiment_score_label.setText(f"{gapper.sentiment_score:.2f}")
        self.sentiment_label.setText(gapper.sentiment_label.value.replace("_", " ").title())
        self.news_count_label.setText(str(gapper.news_count))
        
        # Score
        score = int(gapper.total_score)
        self.score_label.setText(f"{score}/100")
        self.score_bar.setValue(score)
        
        if score >= 70:
            self.score_label.setStyleSheet("color: #00ff00;")
        elif score >= 50:
            self.score_label.setStyleSheet("color: #ffff00;")
        else:
            self.score_label.setStyleSheet("color: #ffffff;")
        
        # News
        news_html = ""
        for i, headline in enumerate(gapper.news_headlines[:5], 1):
            news_html += f"{i}. {headline}<br><br>"
        self.news_text.setHtml(news_html if news_html else "No recent news")
    
    def clear(self):
        """Clear the panel."""
        self.symbol_label.setText("Select a stock")
        self.prev_close_label.setText("--")
        self.premarket_label.setText("--")
        self.gap_label.setText("--")
        self.gap_label.setStyleSheet("")
        self.volume_label.setText("--")
        self.sentiment_score_label.setText("--")
        self.sentiment_label.setText("--")
        self.news_count_label.setText("--")
        self.score_label.setText("--")
        self.score_label.setStyleSheet("")
        self.score_bar.setValue(0)
        self.news_text.clear()


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self, config: StockerConfig):
        super().__init__()
        self.config = config
        self.scanner: Optional[PremarketScanner] = None
        self.current_result: Optional[ScanResult] = None
        self.scan_worker: Optional[ScanWorker] = None
        
        self.setup_ui()
        self.setup_scanner()
        self.setup_auto_refresh()
    
    def setup_ui(self):
        """Set up the main window UI."""
        self.setWindowTitle("Stocker - AI-Powered Stock Picker")
        self.setMinimumSize(1200, 800)
        
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        
        # Main layout
        main_layout = QHBoxLayout(central)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - Results table
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Controls
        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        
        # Scan button
        self.scan_btn = QPushButton("🔍 Scan")
        self.scan_btn.setMinimumWidth(100)
        self.scan_btn.clicked.connect(self.start_scan)
        controls_layout.addWidget(self.scan_btn)
        
        # Min gap
        controls_layout.addWidget(QLabel("Min Gap %:"))
        self.min_gap_spin = QDoubleSpinBox()
        self.min_gap_spin.setRange(0, 50)
        self.min_gap_spin.setValue(self.config.scanner.premarket.min_gap_percent)
        controls_layout.addWidget(self.min_gap_spin)
        
        # Max gap
        controls_layout.addWidget(QLabel("Max Gap %:"))
        self.max_gap_spin = QDoubleSpinBox()
        self.max_gap_spin.setRange(0, 100)
        self.max_gap_spin.setValue(self.config.scanner.premarket.max_gap_percent)
        controls_layout.addWidget(self.max_gap_spin)
        
        # Include sentiment
        self.sentiment_check = QCheckBox("Include Sentiment")
        self.sentiment_check.setChecked(True)
        controls_layout.addWidget(self.sentiment_check)
        
        # Auto-refresh
        self.auto_refresh_check = QCheckBox("Auto Refresh")
        self.auto_refresh_check.setChecked(False)
        self.auto_refresh_check.stateChanged.connect(self.toggle_auto_refresh)
        controls_layout.addWidget(self.auto_refresh_check)
        
        controls_layout.addStretch()
        left_layout.addWidget(controls)
        
        # Results table
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(8)
        self.results_table.setHorizontalHeaderLabels([
            "#", "Symbol", "Gap %", "Price", "Vol Ratio", 
            "Sentiment", "Score", "Catalyst"
        ])
        self.results_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.results_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )
        self.results_table.itemSelectionChanged.connect(self.on_selection_changed)
        
        # Set column widths
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.results_table.setColumnWidth(0, 40)
        self.results_table.setColumnWidth(1, 80)
        self.results_table.setColumnWidth(2, 80)
        self.results_table.setColumnWidth(3, 80)
        self.results_table.setColumnWidth(4, 80)
        self.results_table.setColumnWidth(5, 100)
        self.results_table.setColumnWidth(6, 60)
        
        left_layout.addWidget(self.results_table)
        
        # Right panel - Detail view
        self.detail_panel = StockDetailPanel()
        
        splitter.addWidget(left_panel)
        splitter.addWidget(self.detail_panel)
        splitter.setSizes([700, 400])
        
        main_layout.addWidget(splitter)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")
        
        # Progress bar in status bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)
        
        # Menu bar
        self.setup_menu()
    
    def setup_menu(self):
        """Set up the menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        export_action = QAction("Export Results...", self)
        export_action.triggered.connect(self.export_results)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        refresh_action = QAction("Refresh", self)
        refresh_action.setShortcut("F5")
        refresh_action.triggered.connect(self.start_scan)
        view_menu.addAction(refresh_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def setup_scanner(self):
        """Initialize the scanner with current config."""
        try:
            # Initialize cache
            cache = None
            if self.config.data.cache.enabled:
                cache_dir = Path(self.config.data.cache.directory).expanduser()
                cache = CacheManager(str(cache_dir), 
                                    default_ttl=self.config.data.cache.quote_ttl)
            
            # Initialize Yahoo client
            yahoo = YahooFinanceClient(cache_manager=cache)
            
            # Initialize Finnhub if configured
            finnhub = None
            api_keys = self.config.api_keys.validate_keys()
            if api_keys.get('finnhub'):
                finnhub = FinnhubClient(self.config.api_keys.finnhub, 
                                       cache_manager=cache)
            
            # Initialize sentiment engine
            sentiment = SentimentEngine(
                engine=self.config.sentiment.engine,
                finbert_model=self.config.sentiment.finbert.model,
                use_gpu=self.config.sentiment.finbert.use_gpu,
                batch_size=self.config.sentiment.finbert.batch_size,
                quantize_8bit=self.config.sentiment.finbert.quantize_8bit,
            )
            
            # Create scanner
            self.scanner = PremarketScanner(
                yahoo_client=yahoo,
                finnhub_client=finnhub,
                sentiment_engine=sentiment,
                cache_manager=cache,
                min_gap_percent=self.config.scanner.premarket.min_gap_percent,
                max_gap_percent=self.config.scanner.premarket.max_gap_percent,
                min_price=self.config.scanner.premarket.min_price,
                max_price=self.config.scanner.premarket.max_price,
                min_volume=self.config.scanner.premarket.min_volume,
                min_avg_volume=self.config.scanner.premarket.min_avg_volume,
                max_float=self.config.scanner.premarket.max_float,
            )
            
            self.status_bar.showMessage("Scanner initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize scanner: {e}")
            self.status_bar.showMessage(f"Error: {e}")
            QMessageBox.warning(self, "Error", f"Failed to initialize scanner: {e}")
    
    def setup_auto_refresh(self):
        """Set up auto-refresh timer."""
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self.start_scan)
    
    def toggle_auto_refresh(self, state):
        """Toggle auto-refresh on/off."""
        if state:
            interval_ms = self.config.ui.refresh_interval * 1000
            self.refresh_timer.start(interval_ms)
            self.status_bar.showMessage(
                f"Auto-refresh enabled ({self.config.ui.refresh_interval}s)"
            )
        else:
            self.refresh_timer.stop()
            self.status_bar.showMessage("Auto-refresh disabled")
    
    def start_scan(self):
        """Start a new scan."""
        if self.scan_worker and self.scan_worker.isRunning():
            self.status_bar.showMessage("Scan already in progress...")
            return
        
        if not self.scanner:
            self.status_bar.showMessage("Scanner not initialized")
            return
        
        # Update scanner settings from UI
        self.scanner.min_gap_percent = self.min_gap_spin.value()
        self.scanner.max_gap_percent = self.max_gap_spin.value()
        
        # Disable scan button
        self.scan_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.status_bar.showMessage("Scanning...")
        
        # Start worker thread
        self.scan_worker = ScanWorker(
            self.scanner,
            include_sentiment=self.sentiment_check.isChecked()
        )
        self.scan_worker.finished.connect(self.on_scan_finished)
        self.scan_worker.error.connect(self.on_scan_error)
        self.scan_worker.start()
    
    def on_scan_finished(self, result: ScanResult):
        """Handle scan completion."""
        self.current_result = result
        self.update_table(result)
        
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.status_bar.showMessage(
            f"Scan complete: {len(result.gappers)} stocks found "
            f"({result.total_scanned} scanned) at {result.scan_time.strftime('%H:%M:%S')}"
        )
    
    def on_scan_error(self, error: str):
        """Handle scan error."""
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage(f"Error: {error}")
        QMessageBox.warning(self, "Scan Error", error)
    
    def update_table(self, result: ScanResult):
        """Update the results table."""
        self.results_table.setRowCount(len(result.gappers))
        
        for row, gapper in enumerate(result.gappers):
            # Rank
            rank_item = QTableWidgetItem(str(gapper.rank))
            rank_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, 0, rank_item)
            
            # Symbol
            symbol_item = QTableWidgetItem(gapper.symbol)
            symbol_item.setFont(QFont("Courier", weight=QFont.Weight.Bold))
            self.results_table.setItem(row, 1, symbol_item)
            
            # Gap %
            gap_item = QTableWidgetItem(f"{gapper.gap_percent:+.1f}%")
            gap_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if gapper.gap_percent > 0:
                gap_item.setForeground(QColor("#00ff00"))
            else:
                gap_item.setForeground(QColor("#ff4444"))
            self.results_table.setItem(row, 2, gap_item)
            
            # Price
            price_item = QTableWidgetItem(f"${gapper.pre_market_price:.2f}")
            price_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.results_table.setItem(row, 3, price_item)
            
            # Volume ratio
            vol_item = QTableWidgetItem(f"{gapper.volume_ratio:.1f}x")
            vol_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.results_table.setItem(row, 4, vol_item)
            
            # Sentiment
            sent_text = f"{gapper.sentiment_score:+.2f}"
            sent_item = QTableWidgetItem(sent_text)
            sent_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if gapper.sentiment_score > 0.3:
                sent_item.setForeground(QColor("#00ff00"))
            elif gapper.sentiment_score < -0.3:
                sent_item.setForeground(QColor("#ff4444"))
            else:
                sent_item.setForeground(QColor("#ffff00"))
            self.results_table.setItem(row, 5, sent_item)
            
            # Score
            score_item = QTableWidgetItem(str(int(gapper.total_score)))
            score_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if gapper.total_score >= 70:
                score_item.setForeground(QColor("#00ff00"))
            elif gapper.total_score >= 50:
                score_item.setForeground(QColor("#ffff00"))
            self.results_table.setItem(row, 6, score_item)
            
            # Catalyst
            catalyst = gapper.catalyst[:50] + "..." if len(gapper.catalyst) > 50 else gapper.catalyst
            catalyst_item = QTableWidgetItem(catalyst)
            self.results_table.setItem(row, 7, catalyst_item)
            
            # Store gapper reference
            rank_item.setData(Qt.ItemDataRole.UserRole, gapper)
    
    def on_selection_changed(self):
        """Handle row selection change."""
        items = self.results_table.selectedItems()
        if not items:
            self.detail_panel.clear()
            return
        
        row = items[0].row()
        first_item = self.results_table.item(row, 0)
        gapper = first_item.data(Qt.ItemDataRole.UserRole)
        
        if gapper:
            self.detail_panel.update_stock(gapper)
    
    def export_results(self):
        """Export current results."""
        if not self.current_result or not self.current_result.gappers:
            QMessageBox.information(self, "Export", "No results to export.")
            return
        
        from PyQt6.QtWidgets import QFileDialog
        
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results",
            f"stocker_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV Files (*.csv);;JSON Files (*.json)"
        )
        
        if not filename:
            return
        
        try:
            if filename.endswith('.csv'):
                import csv
                with open(filename, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'Rank', 'Symbol', 'Company', 'Gap%', 'Price',
                        'Volume Ratio', 'Sentiment', 'Score', 'Catalyst'
                    ])
                    for g in self.current_result.gappers:
                        writer.writerow([
                            g.rank, g.symbol, g.company_name,
                            f"{g.gap_percent:.2f}", f"{g.pre_market_price:.2f}",
                            f"{g.volume_ratio:.2f}", f"{g.sentiment_score:.2f}",
                            f"{g.total_score:.0f}", g.catalyst
                        ])
            else:
                import json
                data = {
                    'scan_time': self.current_result.scan_time.isoformat(),
                    'gappers': [
                        {
                            'rank': g.rank,
                            'symbol': g.symbol,
                            'gap_percent': g.gap_percent,
                            'price': g.pre_market_price,
                            'score': g.total_score,
                        }
                        for g in self.current_result.gappers
                    ]
                }
                with open(filename, 'w') as f:
                    json.dump(data, f, indent=2)
            
            self.status_bar.showMessage(f"Exported to {filename}")
            
        except Exception as e:
            QMessageBox.warning(self, "Export Error", str(e))
    
    def show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Stocker",
            "<h2>Stocker</h2>"
            "<p>AI-Powered Stock Picker for Linux</p>"
            "<p>Version 0.1.0</p>"
            "<p>Identifies pre-market momentum opportunities using "
            "gap detection and AI-powered sentiment analysis.</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Multi-source data aggregation</li>"
            "<li>Pre-market gap scanning</li>"
            "<li>AI sentiment analysis (VADER/FinBERT)</li>"
            "<li>GPU acceleration support</li>"
            "</ul>"
            "<p>MIT License - Open Source</p>"
        )


def run_app(config: Optional[StockerConfig] = None):
    """Run the Stocker GUI application."""
    if config is None:
        config = get_config()
    
    app = QApplication(sys.argv)
    
    # Apply dark theme if available
    if DARK_STYLE_AVAILABLE and config.ui.theme == "dark":
        app.setStyleSheet(qdarkstyle.load_stylesheet())
    
    window = MainWindow(config)
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    run_app()
