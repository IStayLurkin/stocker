"""
Sentiment Analysis Engine for stock news and social media.

Supports:
- VADER (fast, CPU-based)
- FinBERT (accurate, GPU-accelerated)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Union
from enum import Enum
import re
from loguru import logger

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logger.warning("vaderSentiment not installed. VADER analyzer unavailable.")

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers/torch not installed. FinBERT analyzer unavailable.")


class SentimentLabel(Enum):
    """Sentiment classification labels."""
    STRONG_BEARISH = "strong_bearish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    BULLISH = "bullish"
    STRONG_BULLISH = "strong_bullish"


@dataclass
class SentimentResult:
    """Result of sentiment analysis."""
    text: str
    score: float  # -1.0 (bearish) to 1.0 (bullish)
    label: SentimentLabel
    confidence: float  # 0.0 to 1.0
    engine: str
    breakdown: dict = field(default_factory=dict)
    
    @property
    def is_bullish(self) -> bool:
        return self.score > 0.1
    
    @property
    def is_bearish(self) -> bool:
        return self.score < -0.1
    
    @property
    def is_neutral(self) -> bool:
        return -0.1 <= self.score <= 0.1


@dataclass
class AggregatedSentiment:
    """Aggregated sentiment from multiple texts."""
    texts_analyzed: int
    average_score: float
    median_score: float
    label: SentimentLabel
    bullish_count: int
    bearish_count: int
    neutral_count: int
    confidence: float
    scores: list[float] = field(default_factory=list)
    
    @property
    def bullish_ratio(self) -> float:
        if self.texts_analyzed == 0:
            return 0.0
        return self.bullish_count / self.texts_analyzed
    
    @property
    def bearish_ratio(self) -> float:
        if self.texts_analyzed == 0:
            return 0.0
        return self.bearish_count / self.texts_analyzed


class VADERAnalyzer:
    """
    VADER-based sentiment analyzer.
    
    Fast, rule-based sentiment analysis optimized for social media.
    Good for quick analysis without GPU requirements.
    """
    
    def __init__(self):
        if not VADER_AVAILABLE:
            raise ImportError("vaderSentiment is required. Install with: pip install vaderSentiment")
        
        self.analyzer = SentimentIntensityAnalyzer()
        
        # Add financial domain-specific lexicon
        self._add_financial_lexicon()
    
    def _add_financial_lexicon(self):
        """Add finance-specific words to VADER lexicon."""
        financial_words = {
            # Bullish words
            'bullish': 3.0,
            'moon': 2.5,
            'rocket': 2.5,
            'surge': 2.5,
            'rally': 2.5,
            'soar': 2.5,
            'breakout': 2.0,
            'upgrade': 2.0,
            'beat': 2.0,
            'outperform': 2.0,
            'buy': 1.5,
            'long': 1.0,
            'calls': 1.0,
            'green': 1.0,
            'gains': 1.5,
            'profit': 1.5,
            'growth': 1.5,
            
            # Bearish words
            'bearish': -3.0,
            'crash': -3.0,
            'tank': -2.5,
            'dump': -2.5,
            'plunge': -2.5,
            'collapse': -2.5,
            'downgrade': -2.0,
            'miss': -2.0,
            'underperform': -2.0,
            'sell': -1.5,
            'short': -1.5,
            'puts': -1.0,
            'red': -1.0,
            'loss': -1.5,
            'losses': -1.5,
            'decline': -1.5,
            
            # Neutral/context-dependent
            'hold': 0.0,
            'consolidating': 0.0,
            'sideways': 0.0,
        }
        
        self.analyzer.lexicon.update(financial_words)
    
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult with score and label
        """
        # Preprocess text
        text = self._preprocess(text)
        
        if not text:
            return SentimentResult(
                text=text,
                score=0.0,
                label=SentimentLabel.NEUTRAL,
                confidence=0.0,
                engine="vader",
            )
        
        # Get VADER scores
        scores = self.analyzer.polarity_scores(text)
        
        # VADER compound score is already -1 to 1
        compound = scores['compound']
        
        # Determine label and confidence
        label = self._score_to_label(compound)
        confidence = abs(compound)  # Higher absolute score = higher confidence
        
        return SentimentResult(
            text=text,
            score=compound,
            label=label,
            confidence=min(confidence, 1.0),
            engine="vader",
            breakdown={
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu'],
                'compound': scores['compound'],
            }
        )
    
    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        """Analyze multiple texts."""
        return [self.analyze(text) for text in texts]
    
    def aggregate(self, results: list[SentimentResult]) -> AggregatedSentiment:
        """Aggregate multiple sentiment results."""
        if not results:
            return AggregatedSentiment(
                texts_analyzed=0,
                average_score=0.0,
                median_score=0.0,
                label=SentimentLabel.NEUTRAL,
                bullish_count=0,
                bearish_count=0,
                neutral_count=0,
                confidence=0.0,
            )
        
        scores = [r.score for r in results]
        
        import statistics
        avg_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        
        bullish = sum(1 for r in results if r.is_bullish)
        bearish = sum(1 for r in results if r.is_bearish)
        neutral = sum(1 for r in results if r.is_neutral)
        
        # Calculate confidence based on agreement
        total = len(results)
        max_agreement = max(bullish, bearish, neutral) / total
        
        return AggregatedSentiment(
            texts_analyzed=total,
            average_score=avg_score,
            median_score=median_score,
            label=self._score_to_label(avg_score),
            bullish_count=bullish,
            bearish_count=bearish,
            neutral_count=neutral,
            confidence=max_agreement,
            scores=scores,
        )
    
    def _preprocess(self, text: str) -> str:
        """Preprocess text for analysis."""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def _score_to_label(self, score: float) -> SentimentLabel:
        """Convert numeric score to label."""
        if score >= 0.6:
            return SentimentLabel.STRONG_BULLISH
        elif score >= 0.2:
            return SentimentLabel.BULLISH
        elif score <= -0.6:
            return SentimentLabel.STRONG_BEARISH
        elif score <= -0.2:
            return SentimentLabel.BEARISH
        else:
            return SentimentLabel.NEUTRAL


class FinBERTAnalyzer:
    """
    FinBERT-based sentiment analyzer.
    
    Transformer model specifically trained on financial text.
    More accurate than VADER but requires GPU for performance.
    """
    
    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        use_gpu: bool = True,
        batch_size: int = 16,
        quantize_8bit: bool = False,
    ):
        """
        Initialize FinBERT analyzer.
        
        Args:
            model_name: Hugging Face model name
            use_gpu: Use GPU if available
            batch_size: Batch size for inference
            quantize_8bit: Use 8-bit quantization for lower VRAM
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers and torch are required. "
                "Install with: pip install transformers torch"
            )
        
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Determine device
        if use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU for inference")
        
        # Load model and tokenizer
        logger.info(f"Loading FinBERT model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if quantize_8bit and self.device.type == "cuda":
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                )
            except ImportError:
                logger.warning("bitsandbytes not available, loading full precision model")
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.model.to(self.device)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
        
        self.model.eval()
        
        # FinBERT label mapping
        self.label_map = {
            0: SentimentLabel.BULLISH,   # positive
            1: SentimentLabel.BEARISH,   # negative
            2: SentimentLabel.NEUTRAL,   # neutral
        }
    
    @torch.no_grad()
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult with score and label
        """
        results = self.analyze_batch([text])
        return results[0] if results else SentimentResult(
            text=text,
            score=0.0,
            label=SentimentLabel.NEUTRAL,
            confidence=0.0,
            engine="finbert",
        )
    
    @torch.no_grad()
    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        """
        Analyze multiple texts efficiently using batching.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of SentimentResult objects
        """
        if not texts:
            return []
        
        results = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Forward pass
            outputs = self.model(**inputs)
            
            # Get probabilities
            probs = torch.softmax(outputs.logits, dim=-1)
            
            # Process each result
            for j, (text, prob) in enumerate(zip(batch_texts, probs)):
                prob = prob.cpu().numpy()
                
                # FinBERT: [positive, negative, neutral]
                positive_prob = prob[0]
                negative_prob = prob[1]
                neutral_prob = prob[2]
                
                # Calculate score: positive - negative
                score = float(positive_prob - negative_prob)
                
                # Determine label
                predicted_class = int(prob.argmax())
                label = self.label_map[predicted_class]
                
                # Adjust label based on magnitude
                if label == SentimentLabel.BULLISH and score >= 0.6:
                    label = SentimentLabel.STRONG_BULLISH
                elif label == SentimentLabel.BEARISH and score <= -0.6:
                    label = SentimentLabel.STRONG_BEARISH
                
                # Confidence is the probability of the predicted class
                confidence = float(prob.max())
                
                results.append(SentimentResult(
                    text=text,
                    score=score,
                    label=label,
                    confidence=confidence,
                    engine="finbert",
                    breakdown={
                        'positive': float(positive_prob),
                        'negative': float(negative_prob),
                        'neutral': float(neutral_prob),
                    }
                ))
        
        return results
    
    def aggregate(self, results: list[SentimentResult]) -> AggregatedSentiment:
        """Aggregate multiple sentiment results."""
        if not results:
            return AggregatedSentiment(
                texts_analyzed=0,
                average_score=0.0,
                median_score=0.0,
                label=SentimentLabel.NEUTRAL,
                bullish_count=0,
                bearish_count=0,
                neutral_count=0,
                confidence=0.0,
            )
        
        import statistics
        
        scores = [r.score for r in results]
        avg_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        
        bullish = sum(1 for r in results if r.is_bullish)
        bearish = sum(1 for r in results if r.is_bearish)
        neutral = sum(1 for r in results if r.is_neutral)
        
        # Calculate confidence
        confidences = [r.confidence for r in results]
        avg_confidence = statistics.mean(confidences)
        
        # Determine overall label
        if avg_score >= 0.6:
            label = SentimentLabel.STRONG_BULLISH
        elif avg_score >= 0.2:
            label = SentimentLabel.BULLISH
        elif avg_score <= -0.6:
            label = SentimentLabel.STRONG_BEARISH
        elif avg_score <= -0.2:
            label = SentimentLabel.BEARISH
        else:
            label = SentimentLabel.NEUTRAL
        
        return AggregatedSentiment(
            texts_analyzed=len(results),
            average_score=avg_score,
            median_score=median_score,
            label=label,
            bullish_count=bullish,
            bearish_count=bearish,
            neutral_count=neutral,
            confidence=avg_confidence,
            scores=scores,
        )


class SentimentEngine:
    """
    Unified sentiment analysis engine.
    
    Automatically selects and manages VADER and FinBERT analyzers
    based on availability and configuration.
    """
    
    def __init__(
        self,
        engine: str = "vader",
        finbert_model: str = "ProsusAI/finbert",
        use_gpu: bool = True,
        batch_size: int = 16,
        quantize_8bit: bool = False,
    ):
        """
        Initialize the sentiment engine.
        
        Args:
            engine: Primary engine to use ('vader', 'finbert', 'hybrid')
            finbert_model: FinBERT model name
            use_gpu: Use GPU for FinBERT
            batch_size: Batch size for FinBERT
            quantize_8bit: Use 8-bit quantization
        """
        self.engine_type = engine.lower()
        self._vader: Optional[VADERAnalyzer] = None
        self._finbert: Optional[FinBERTAnalyzer] = None
        
        # Lazy initialization
        self._finbert_config = {
            'model_name': finbert_model,
            'use_gpu': use_gpu,
            'batch_size': batch_size,
            'quantize_8bit': quantize_8bit,
        }
    
    @property
    def vader(self) -> VADERAnalyzer:
        """Get VADER analyzer (lazy init)."""
        if self._vader is None:
            self._vader = VADERAnalyzer()
        return self._vader
    
    @property
    def finbert(self) -> FinBERTAnalyzer:
        """Get FinBERT analyzer (lazy init)."""
        if self._finbert is None:
            self._finbert = FinBERTAnalyzer(**self._finbert_config)
        return self._finbert
    
    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentResult
        """
        if self.engine_type == "finbert":
            return self.finbert.analyze(text)
        elif self.engine_type == "hybrid":
            # Use both and average
            vader_result = self.vader.analyze(text)
            try:
                finbert_result = self.finbert.analyze(text)
                avg_score = (vader_result.score + finbert_result.score) / 2
                avg_confidence = (vader_result.confidence + finbert_result.confidence) / 2
                
                # Determine label from average
                if avg_score >= 0.6:
                    label = SentimentLabel.STRONG_BULLISH
                elif avg_score >= 0.2:
                    label = SentimentLabel.BULLISH
                elif avg_score <= -0.6:
                    label = SentimentLabel.STRONG_BEARISH
                elif avg_score <= -0.2:
                    label = SentimentLabel.BEARISH
                else:
                    label = SentimentLabel.NEUTRAL
                
                return SentimentResult(
                    text=text,
                    score=avg_score,
                    label=label,
                    confidence=avg_confidence,
                    engine="hybrid",
                    breakdown={
                        'vader': vader_result.breakdown,
                        'finbert': finbert_result.breakdown,
                    }
                )
            except Exception as e:
                logger.warning(f"FinBERT failed, falling back to VADER: {e}")
                return vader_result
        else:
            return self.vader.analyze(text)
    
    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        """Analyze multiple texts."""
        if self.engine_type == "finbert":
            return self.finbert.analyze_batch(texts)
        elif self.engine_type == "hybrid":
            vader_results = self.vader.analyze_batch(texts)
            try:
                finbert_results = self.finbert.analyze_batch(texts)
                
                combined = []
                for v, f in zip(vader_results, finbert_results):
                    avg_score = (v.score + f.score) / 2
                    avg_confidence = (v.confidence + f.confidence) / 2
                    
                    if avg_score >= 0.6:
                        label = SentimentLabel.STRONG_BULLISH
                    elif avg_score >= 0.2:
                        label = SentimentLabel.BULLISH
                    elif avg_score <= -0.6:
                        label = SentimentLabel.STRONG_BEARISH
                    elif avg_score <= -0.2:
                        label = SentimentLabel.BEARISH
                    else:
                        label = SentimentLabel.NEUTRAL
                    
                    combined.append(SentimentResult(
                        text=v.text,
                        score=avg_score,
                        label=label,
                        confidence=avg_confidence,
                        engine="hybrid",
                    ))
                
                return combined
            except Exception as e:
                logger.warning(f"FinBERT failed, falling back to VADER: {e}")
                return vader_results
        else:
            return self.vader.analyze_batch(texts)
    
    def analyze_articles(
        self,
        articles: list[dict],
        use_title: bool = True,
        use_description: bool = True,
        use_content: bool = False,
    ) -> tuple[list[SentimentResult], AggregatedSentiment]:
        """
        Analyze sentiment of news articles.
        
        Args:
            articles: List of article dicts with 'title', 'description', 'content'
            use_title: Include title in analysis
            use_description: Include description in analysis
            use_content: Include content in analysis
            
        Returns:
            Tuple of (individual results, aggregated sentiment)
        """
        texts = []
        
        for article in articles:
            parts = []
            if use_title and article.get('title'):
                parts.append(article['title'])
            if use_description and article.get('description'):
                parts.append(article['description'])
            if use_content and article.get('content'):
                parts.append(article['content'])
            
            if parts:
                texts.append(' '.join(parts))
        
        if not texts:
            return [], AggregatedSentiment(
                texts_analyzed=0,
                average_score=0.0,
                median_score=0.0,
                label=SentimentLabel.NEUTRAL,
                bullish_count=0,
                bearish_count=0,
                neutral_count=0,
                confidence=0.0,
            )
        
        results = self.analyze_batch(texts)
        
        # Aggregate
        if self.engine_type == "finbert":
            aggregated = self.finbert.aggregate(results)
        else:
            aggregated = self.vader.aggregate(results)
        
        return results, aggregated
