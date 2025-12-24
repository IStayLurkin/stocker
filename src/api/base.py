"""
Base API client with rate limiting, caching, and error handling.
"""

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional, TypeVar, Generic
from collections import deque

import aiohttp
import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from ..utils.sanitizer import CacheManager


T = TypeVar('T')


@dataclass
class RateLimiter:
    """Token bucket rate limiter."""
    
    requests_per_minute: int
    _tokens: float = field(init=False)
    _last_update: float = field(init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    
    def __post_init__(self):
        self._tokens = float(self.requests_per_minute)
        self._last_update = time.monotonic()
    
    async def acquire(self) -> None:
        """Acquire a token, waiting if necessary."""
        async with self._lock:
            now = time.monotonic()
            time_passed = now - self._last_update
            self._tokens = min(
                float(self.requests_per_minute),
                self._tokens + time_passed * (self.requests_per_minute / 60.0)
            )
            self._last_update = now
            
            if self._tokens < 1:
                wait_time = (1 - self._tokens) / (self.requests_per_minute / 60.0)
                logger.debug(f"Rate limit hit, waiting {wait_time:.2f}s")
                await asyncio.sleep(wait_time)
                self._tokens = 1
            
            self._tokens -= 1
    
    def acquire_sync(self) -> None:
        """Synchronous version of acquire."""
        now = time.monotonic()
        time_passed = now - self._last_update
        self._tokens = min(
            float(self.requests_per_minute),
            self._tokens + time_passed * (self.requests_per_minute / 60.0)
        )
        self._last_update = now
        
        if self._tokens < 1:
            wait_time = (1 - self._tokens) / (self.requests_per_minute / 60.0)
            logger.debug(f"Rate limit hit, waiting {wait_time:.2f}s")
            time.sleep(wait_time)
            self._tokens = 1
        
        self._tokens -= 1


@dataclass
class APIResponse(Generic[T]):
    """Standardized API response wrapper."""
    
    success: bool
    data: Optional[T]
    error: Optional[str] = None
    cached: bool = False
    timestamp: datetime = field(default_factory=datetime.now)
    
    @classmethod
    def ok(cls, data: T, cached: bool = False) -> 'APIResponse[T]':
        return cls(success=True, data=data, cached=cached)
    
    @classmethod
    def error(cls, message: str) -> 'APIResponse[T]':
        return cls(success=False, data=None, error=message)


class BaseAPIClient(ABC):
    """
    Base class for all API clients with common functionality.
    
    Features:
    - Rate limiting
    - Caching
    - Retry logic
    - Error handling
    - Request logging
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        requests_per_minute: int = 60,
        cache_manager: Optional[CacheManager] = None,
        timeout: int = 30,
    ):
        """
        Initialize the base API client.
        
        Args:
            api_key: API key for authentication
            base_url: Base URL for the API
            requests_per_minute: Rate limit (requests per minute)
            cache_manager: Optional cache manager for response caching
            timeout: Request timeout in seconds
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.rate_limiter = RateLimiter(requests_per_minute)
        self.cache = cache_manager
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._sync_session: Optional[requests.Session] = None
    
    @property
    def name(self) -> str:
        """API name for logging."""
        return self.__class__.__name__
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create async HTTP session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            )
        return self._session
    
    def _get_sync_session(self) -> requests.Session:
        """Get or create sync HTTP session."""
        if self._sync_session is None:
            self._sync_session = requests.Session()
        return self._sync_session
    
    async def close(self) -> None:
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
        if self._sync_session:
            self._sync_session.close()
    
    def _build_url(self, endpoint: str) -> str:
        """Build full URL from endpoint."""
        endpoint = endpoint.lstrip('/')
        return f"{self.base_url}/{endpoint}"
    
    def _cache_key(self, endpoint: str, params: dict) -> str:
        """Generate cache key from endpoint and params."""
        import hashlib
        import json
        
        param_str = json.dumps(params, sort_keys=True)
        key_str = f"{self.name}:{endpoint}:{param_str}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError))
    )
    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict] = None,
        headers: Optional[dict] = None,
        json_data: Optional[dict] = None,
        cache_ttl: Optional[int] = None,
    ) -> APIResponse[dict]:
        """
        Make an async HTTP request with rate limiting and caching.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint
            params: Query parameters
            headers: Additional headers
            json_data: JSON body data
            cache_ttl: Cache TTL in seconds (None to disable caching)
            
        Returns:
            APIResponse with the result
        """
        params = params or {}
        headers = headers or {}
        
        # Check cache first
        if cache_ttl and method.upper() == 'GET' and self.cache:
            cache_key = self._cache_key(endpoint, params)
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug(f"[{self.name}] Cache hit for {endpoint}")
                return APIResponse.ok(cached, cached=True)
        
        # Apply rate limiting
        await self.rate_limiter.acquire()
        
        url = self._build_url(endpoint)
        logger.debug(f"[{self.name}] {method} {url} params={params}")
        
        try:
            session = await self._get_session()
            
            async with session.request(
                method,
                url,
                params=params,
                headers=headers,
                json=json_data,
            ) as response:
                if response.status == 429:
                    logger.warning(f"[{self.name}] Rate limited by server")
                    raise aiohttp.ClientError("Rate limited")
                
                response.raise_for_status()
                data = await response.json()
                
                # Cache successful responses
                if cache_ttl and self.cache:
                    cache_key = self._cache_key(endpoint, params)
                    self.cache.set(cache_key, data, ttl=cache_ttl)
                
                return APIResponse.ok(data)
                
        except aiohttp.ClientResponseError as e:
            logger.error(f"[{self.name}] HTTP error {e.status}: {e.message}")
            return APIResponse.error(f"HTTP {e.status}: {e.message}")
        except aiohttp.ClientError as e:
            logger.error(f"[{self.name}] Request error: {e}")
            raise  # Let retry handle it
        except asyncio.TimeoutError:
            logger.error(f"[{self.name}] Request timeout")
            raise
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {e}")
            return APIResponse.error(str(e))
    
    def _request_sync(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict] = None,
        headers: Optional[dict] = None,
        json_data: Optional[dict] = None,
        cache_ttl: Optional[int] = None,
    ) -> APIResponse[dict]:
        """Synchronous version of _request."""
        params = params or {}
        headers = headers or {}
        
        # Check cache first
        if cache_ttl and method.upper() == 'GET' and self.cache:
            cache_key = self._cache_key(endpoint, params)
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug(f"[{self.name}] Cache hit for {endpoint}")
                return APIResponse.ok(cached, cached=True)
        
        # Apply rate limiting
        self.rate_limiter.acquire_sync()
        
        url = self._build_url(endpoint)
        logger.debug(f"[{self.name}] {method} {url} params={params}")
        
        try:
            session = self._get_sync_session()
            
            response = session.request(
                method,
                url,
                params=params,
                headers=headers,
                json=json_data,
                timeout=self.timeout,
            )
            
            if response.status_code == 429:
                logger.warning(f"[{self.name}] Rate limited by server")
                time.sleep(60)  # Wait a minute
                return self._request_sync(method, endpoint, params, headers, json_data, cache_ttl)
            
            response.raise_for_status()
            data = response.json()
            
            # Cache successful responses
            if cache_ttl and self.cache:
                cache_key = self._cache_key(endpoint, params)
                self.cache.set(cache_key, data, ttl=cache_ttl)
            
            return APIResponse.ok(data)
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"[{self.name}] HTTP error: {e}")
            return APIResponse.error(str(e))
        except requests.exceptions.Timeout:
            logger.error(f"[{self.name}] Request timeout")
            return APIResponse.error("Request timeout")
        except Exception as e:
            logger.error(f"[{self.name}] Unexpected error: {e}")
            return APIResponse.error(str(e))
    
    async def get(
        self,
        endpoint: str,
        params: Optional[dict] = None,
        cache_ttl: Optional[int] = None,
    ) -> APIResponse[dict]:
        """Make a GET request."""
        return await self._request('GET', endpoint, params=params, cache_ttl=cache_ttl)
    
    def get_sync(
        self,
        endpoint: str,
        params: Optional[dict] = None,
        cache_ttl: Optional[int] = None,
    ) -> APIResponse[dict]:
        """Synchronous GET request."""
        return self._request_sync('GET', endpoint, params=params, cache_ttl=cache_ttl)
    
    @abstractmethod
    async def get_quote(self, symbol: str) -> APIResponse[dict]:
        """Get current quote for a symbol."""
        pass
    
    @abstractmethod
    async def get_historical(
        self,
        symbol: str,
        interval: str = '1d',
        period: str = '1mo',
    ) -> APIResponse[dict]:
        """Get historical data for a symbol."""
        pass


class APIAggregator:
    """
    Aggregates multiple API clients and provides fallback functionality.
    """
    
    def __init__(self, clients: list[BaseAPIClient]):
        """
        Initialize with a list of API clients.
        
        Args:
            clients: List of API clients in order of preference
        """
        self.clients = clients
    
    async def get_quote(self, symbol: str) -> APIResponse[dict]:
        """Get quote from first available source."""
        for client in self.clients:
            try:
                response = await client.get_quote(symbol)
                if response.success:
                    return response
            except Exception as e:
                logger.warning(f"[{client.name}] Failed to get quote for {symbol}: {e}")
                continue
        
        return APIResponse.error(f"All API sources failed for {symbol}")
    
    async def get_historical(
        self,
        symbol: str,
        interval: str = '1d',
        period: str = '1mo',
    ) -> APIResponse[dict]:
        """Get historical data from first available source."""
        for client in self.clients:
            try:
                response = await client.get_historical(symbol, interval, period)
                if response.success:
                    return response
            except Exception as e:
                logger.warning(f"[{client.name}] Failed to get historical for {symbol}: {e}")
                continue
        
        return APIResponse.error(f"All API sources failed for {symbol}")
    
    async def close(self) -> None:
        """Close all client sessions."""
        for client in self.clients:
            await client.close()
