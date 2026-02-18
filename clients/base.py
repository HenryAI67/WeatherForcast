"""Abstract base class for market clients (Polymarket, Kalshi)."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


def _utcnow() -> datetime:
    """Return timezone-aware UTC now."""
    return datetime.now(timezone.utc)


class Platform(str, Enum):
    POLYMARKET = "polymarket"
    KALSHI = "kalshi"


class Side(str, Enum):
    YES = "YES"
    NO = "NO"
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    GTC = "GTC"     # Good-Til-Cancelled
    FOK = "FOK"     # Fill-or-Kill
    GTD = "GTD"     # Good-Til-Date


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class OrderbookLevel:
    price: float
    size: float


@dataclass
class Orderbook:
    bids: list[OrderbookLevel] = field(default_factory=list)
    asks: list[OrderbookLevel] = field(default_factory=list)
    timestamp: Optional[datetime] = None

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 1.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid

    @property
    def midpoint(self) -> float:
        return (self.best_bid + self.best_ask) / 2

    def depth_at_price(self, side: str, max_price: float) -> float:
        """Total size (contracts) available up to max_price."""
        total = 0.0
        levels = self.asks if side == "BUY" else self.bids
        for lvl in levels:
            if side == "BUY" and lvl.price > max_price:
                break
            if side == "SELL" and lvl.price < max_price:
                break
            total += lvl.size
        return total

    def depth_usd_at_price(self, side: str, max_price: float) -> float:
        """Total USD liquidity available up to max_price."""
        total = 0.0
        levels = self.asks if side == "BUY" else self.bids
        for lvl in levels:
            if side == "BUY" and lvl.price > max_price:
                break
            if side == "SELL" and lvl.price < max_price:
                break
            total += lvl.size * lvl.price
        return total

    def walk_book(self, side: str, target_size_usd: float) -> float:
        """Walk the orderbook to find average fill price for target_size_usd."""
        levels = self.asks if side == "BUY" else self.bids
        remaining = target_size_usd
        total_cost = 0.0
        total_qty = 0.0

        for lvl in levels:
            fillable = min(remaining / lvl.price, lvl.size) if lvl.price > 0 else 0
            cost = fillable * lvl.price
            total_cost += cost
            total_qty += fillable
            remaining -= cost
            if remaining <= 0:
                break

        if total_qty == 0:
            return 1.0 if side == "BUY" else 0.0
        return total_cost / total_qty


@dataclass
class Outcome:
    token_id: str
    name: str
    yes_price: float = 0.0
    no_price: float = 0.0
    yes_ask: float = 0.0
    yes_bid: float = 0.0
    no_ask: float = 0.0
    no_bid: float = 0.0
    platform: Platform = Platform.POLYMARKET


@dataclass
class Market:
    market_id: str
    title: str
    platform: Platform
    outcomes: list[Outcome] = field(default_factory=list)
    resolution_date: Optional[datetime] = None
    tags: list[str] = field(default_factory=list)
    is_active: bool = True
    condition_id: str = ""
    slug: str = ""

    # Parsed weather data
    city: str = ""
    target_date: Optional[datetime] = None
    metric: str = ""              # temperature_high, temperature_low, precipitation
    unit: str = "fahrenheit"
    buckets: list[tuple[float, float]] = field(default_factory=list)

    @property
    def is_weather(self) -> bool:
        weather_keywords = ["temperature", "temp", "rain", "precipitation",
                            "highest", "lowest", "weather", "°f", "°c"]
        title_lower = self.title.lower()
        return any(kw in title_lower for kw in weather_keywords)

    @property
    def is_binary(self) -> bool:
        return len(self.outcomes) == 2

    @property
    def is_neg_risk(self) -> bool:
        return len(self.outcomes) > 2

    @property
    def hours_to_resolution(self) -> float:
        if not self.resolution_date:
            return float("inf")
        # Ensure both sides are timezone-aware
        now = _utcnow()
        res = self.resolution_date
        if res.tzinfo is None:
            res = res.replace(tzinfo=timezone.utc)
        delta = res - now
        return max(delta.total_seconds() / 3600, 0)


@dataclass
class Order:
    order_id: str
    market_id: str
    token_id: str
    side: str
    price: float
    size: float
    order_type: OrderType
    status: OrderStatus = OrderStatus.PENDING
    filled_size: float = 0.0
    filled_price: float = 0.0
    platform: Platform = Platform.POLYMARKET
    timestamp: Optional[datetime] = None


@dataclass
class Position:
    market_id: str
    token_id: str
    market_title: str
    side: str
    size: float
    entry_price: float
    current_price: float = 0.0
    platform: Platform = Platform.POLYMARKET
    strategy: str = ""
    model_prob: float = 0.0
    edge: float = 0.0
    opened_at: Optional[datetime] = None


class AbstractMarketClient(abc.ABC):
    """Interface for market platform clients."""

    platform: Platform

    @abc.abstractmethod
    async def connect(self) -> None:
        """Initialize connection and authenticate."""

    @abc.abstractmethod
    async def get_weather_markets(self) -> list[Market]:
        """Fetch all active weather markets."""

    @abc.abstractmethod
    async def get_all_markets(self) -> list[Market]:
        """Fetch all active markets (for arb scanning)."""

    @abc.abstractmethod
    async def get_orderbook(self, token_id: str) -> Orderbook:
        """Get current orderbook for a token."""

    @abc.abstractmethod
    async def place_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
        order_type: OrderType = OrderType.GTC,
    ) -> Order:
        """Place an order. Returns Order with status."""

    @abc.abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order. Returns True if successful."""

    @abc.abstractmethod
    async def get_positions(self) -> list[Position]:
        """Get all open positions."""

    @abc.abstractmethod
    async def get_balance(self) -> float:
        """Get available balance in USD."""

    @abc.abstractmethod
    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Poll actual order status from the exchange."""

    async def close(self) -> None:
        """Cleanup resources."""
