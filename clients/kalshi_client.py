"""Kalshi market client wrapping kalshi-python SDK."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

import aiohttp

from clients.base import (
    AbstractMarketClient,
    Market,
    Order,
    OrderStatus,
    OrderType,
    Orderbook,
    OrderbookLevel,
    Outcome,
    Platform,
    Position,
)

logger = logging.getLogger(__name__)

# Known Kalshi weather series
WEATHER_SERIES = [
    "KXHIGHNY",   # NYC high temp
    "KXLOWNY",    # NYC low temp
    "KXHIGHLON",  # London high temp
    "KXHIGHCHI",  # Chicago high temp
    "KXRAINNY",   # NYC precipitation
]

SERIES_CITY_MAP = {
    "KXHIGHNY": "NYC",
    "KXLOWNY": "NYC",
    "KXHIGHLON": "London",
    "KXHIGHCHI": "Chicago",
    "KXRAINNY": "NYC",
}

SERIES_METRIC_MAP = {
    "KXHIGHNY": "temperature_high",
    "KXLOWNY": "temperature_low",
    "KXHIGHLON": "temperature_high",
    "KXHIGHCHI": "temperature_high",
    "KXRAINNY": "precipitation",
}


class KalshiClient(AbstractMarketClient):
    """Kalshi REST API client."""

    platform = Platform.KALSHI

    def __init__(self, config: dict):
        self.config = config
        self.api_host = config.get("api_host", "https://api.elections.kalshi.com/trade-api/v2")
        self._session: Optional[aiohttp.ClientSession] = None
        self._token: Optional[str] = None
        self._kalshi_client = None

    async def connect(self) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
        )

        api_key = os.getenv("KALSHI_API_KEY")
        pk_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")

        if api_key and pk_path and os.path.exists(pk_path):
            try:
                import kalshi_python

                config = kalshi_python.Configuration(host=self.api_host)
                config.api_key_id = api_key
                with open(pk_path) as f:
                    config.private_key_pem = f.read()
                self._kalshi_client = kalshi_python.KalshiClient(config)
                logger.info("Kalshi client authenticated")
            except ImportError:
                logger.warning("kalshi-python not installed, using REST fallback")
            except Exception as e:
                logger.warning("Kalshi auth failed: %s", e)
        else:
            logger.info("Kalshi running in read-only mode (no credentials)")

    async def _api_get(self, path: str, params: dict | None = None) -> Any:
        """Make authenticated GET to Kalshi API."""
        url = f"{self.api_host}{path}"
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        async with self._session.get(url, headers=headers, params=params) as resp:
            if resp.status == 401:
                logger.warning("Kalshi auth expired")
                return {}
            resp.raise_for_status()
            return await resp.json()

    async def get_weather_markets(self) -> list[Market]:
        """Fetch weather markets from known series."""
        markets = []

        for series in WEATHER_SERIES:
            try:
                if self._kalshi_client:
                    try:
                        data = self._kalshi_client.get_markets(
                            series_ticker=series, status="open"
                        )
                        raw_markets = data.markets if hasattr(data, "markets") else []
                    except Exception:
                        raw_markets = []
                else:
                    resp = await self._api_get(
                        "/markets", params={"series_ticker": series, "status": "open"}
                    )
                    raw_markets = resp.get("markets", [])

                for item in raw_markets:
                    market = self._parse_kalshi_market(item, series)
                    if market:
                        markets.append(market)

            except Exception as e:
                logger.warning("Failed to fetch Kalshi series %s: %s", series, e)

        logger.info("Found %d Kalshi weather markets", len(markets))
        return markets

    async def get_all_markets(self) -> list[Market]:
        """Fetch all active Kalshi markets."""
        markets = []
        cursor = None

        while True:
            try:
                params = {"status": "open", "limit": 200}
                if cursor:
                    params["cursor"] = cursor

                resp = await self._api_get("/markets", params=params)
                items = resp.get("markets", [])

                for item in items:
                    market = self._parse_kalshi_market(item)
                    if market:
                        markets.append(market)

                cursor = resp.get("cursor")
                if not cursor or not items:
                    break

            except Exception as e:
                logger.warning("get_all_markets failed: %s", e)
                break

        return markets

    def _parse_kalshi_market(
        self, data: dict, series: str = ""
    ) -> Optional[Market]:
        """Parse a Kalshi market response."""
        try:
            if isinstance(data, dict):
                ticker = data.get("ticker", "")
                title = data.get("title", data.get("subtitle", ""))
                event_ticker = data.get("event_ticker", "")
            else:
                ticker = getattr(data, "ticker", "")
                title = getattr(data, "title", getattr(data, "subtitle", ""))
                event_ticker = getattr(data, "event_ticker", "")

            close_time = data.get("close_time", "") if isinstance(data, dict) else getattr(data, "close_time", "")
            resolution_date = None
            if close_time:
                try:
                    resolution_date = datetime.fromisoformat(
                        close_time.replace("Z", "+00:00")
                    )
                except (ValueError, TypeError):
                    pass

            # Parse yes/no prices
            yes_price = 0.0
            no_price = 0.0
            if isinstance(data, dict):
                yes_price = float(data.get("yes_ask", data.get("last_price", 0))) / 100
                no_price = float(data.get("no_ask", 0)) / 100
                if no_price == 0 and yes_price > 0:
                    no_price = 1.0 - yes_price
            else:
                yes_price = float(getattr(data, "yes_ask", getattr(data, "last_price", 0))) / 100
                no_price = 1.0 - yes_price

            outcomes = [
                Outcome(
                    token_id=ticker,
                    name="Yes",
                    yes_price=yes_price,
                    yes_ask=yes_price,
                    no_price=no_price,
                    no_ask=no_price,
                    platform=Platform.KALSHI,
                ),
            ]

            city = SERIES_CITY_MAP.get(series or event_ticker, "")
            metric = SERIES_METRIC_MAP.get(series or event_ticker, "")

            # Parse temperature bucket from ticker (e.g., KXHIGHNY-26FEB19-T42)
            buckets = []
            temp_match = re.search(r"-T(\d+)$", ticker)
            if temp_match:
                threshold = float(temp_match.group(1))
                # Kalshi uses "above X" format typically
                buckets = [(threshold, threshold + 5)]

            market = Market(
                market_id=ticker,
                title=title,
                platform=Platform.KALSHI,
                outcomes=outcomes,
                resolution_date=resolution_date,
                is_active=True,
                city=city,
                metric=metric,
                buckets=buckets,
            )

            return market

        except Exception as e:
            logger.debug("Failed to parse Kalshi market: %s", e)
            return None

    async def get_orderbook(self, token_id: str) -> Orderbook:
        """Fetch orderbook for a Kalshi market (token_id = ticker)."""
        try:
            resp = await self._api_get(f"/markets/{token_id}/orderbook")

            bids = []
            asks = []
            for price_str, size in (resp.get("yes", {}).get("bids", {}) or {}).items():
                bids.append(OrderbookLevel(price=int(price_str) / 100, size=float(size)))
            for price_str, size in (resp.get("yes", {}).get("asks", {}) or {}).items():
                asks.append(OrderbookLevel(price=int(price_str) / 100, size=float(size)))

            bids.sort(key=lambda x: x.price, reverse=True)
            asks.sort(key=lambda x: x.price)

            return Orderbook(bids=bids, asks=asks, timestamp=datetime.now(timezone.utc))

        except Exception as e:
            logger.warning("Kalshi get_orderbook failed for %s: %s", token_id, e)
            return Orderbook()

    async def place_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
        order_type: OrderType = OrderType.GTC,
    ) -> Order:
        """Place order on Kalshi."""
        if not self._kalshi_client:
            return Order(
                order_id="",
                market_id=token_id,
                token_id=token_id,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                status=OrderStatus.FAILED,
                platform=Platform.KALSHI,
            )

        try:
            kalshi_side = "yes" if side.upper() in ("YES", "BUY") else "no"
            price_cents = int(price * 100)
            # size = number of contracts (same semantic as Polymarket).
            # The executor passes qty = size_usd / price.
            count = max(1, int(size))

            result = self._kalshi_client.create_order(
                ticker=token_id,
                action="buy",
                side=kalshi_side,
                type="limit",
                yes_price=price_cents if kalshi_side == "yes" else None,
                no_price=price_cents if kalshi_side == "no" else None,
                count=count,
            )

            order_id = getattr(result, "order_id", str(result))

            return Order(
                order_id=order_id,
                market_id=token_id,
                token_id=token_id,
                side=side,
                price=price,
                size=count,
                order_type=order_type,
                status=OrderStatus.PENDING,
                platform=Platform.KALSHI,
                timestamp=datetime.now(timezone.utc),
            )

        except Exception as e:
            logger.error("Kalshi place_order failed: %s", e)
            return Order(
                order_id="",
                market_id=token_id,
                token_id=token_id,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                status=OrderStatus.FAILED,
                platform=Platform.KALSHI,
            )

    async def cancel_order(self, order_id: str) -> bool:
        if not self._kalshi_client:
            return False
        try:
            self._kalshi_client.cancel_order(order_id)
            return True
        except Exception as e:
            logger.error("Kalshi cancel failed: %s", e)
            return False

    async def get_positions(self) -> list[Position]:
        if not self._kalshi_client:
            return []
        try:
            result = self._kalshi_client.get_positions()
            positions = []
            items = getattr(result, "market_positions", [])
            for item in items:
                positions.append(Position(
                    market_id=getattr(item, "ticker", ""),
                    token_id=getattr(item, "ticker", ""),
                    market_title="",
                    side="YES" if getattr(item, "position", 0) > 0 else "NO",
                    size=abs(float(getattr(item, "position", 0))),
                    entry_price=float(getattr(item, "market_exposure", 0)),
                    platform=Platform.KALSHI,
                ))
            return positions
        except Exception as e:
            logger.warning("Kalshi get_positions failed: %s", e)
            return []

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Poll order status from Kalshi API."""
        if not self._kalshi_client:
            return OrderStatus.FAILED
        try:
            result = self._kalshi_client.get_order(order_id)
            status_str = getattr(result, "status", "")
            mapping = {
                "resting": OrderStatus.PENDING,
                "pending": OrderStatus.PENDING,
                "executed": OrderStatus.FILLED,
                "canceled": OrderStatus.CANCELLED,
                "cancelled": OrderStatus.CANCELLED,
            }
            return mapping.get(status_str, OrderStatus.PENDING)
        except Exception as e:
            logger.debug("Kalshi get_order_status failed: %s", e)
            return OrderStatus.PENDING

    async def get_balance(self) -> float:
        if not self._kalshi_client:
            return 0.0
        try:
            result = self._kalshi_client.get_balance()
            return float(getattr(result, "balance", 0)) / 100
        except Exception:
            return 0.0

    async def close(self) -> None:
        if self._session:
            await self._session.close()
