"""Polymarket client wrapping py-clob-client + Gamma API for discovery."""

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

# Regex patterns for parsing weather market titles
TEMP_PATTERN = re.compile(
    r"(?:highest|lowest|high|low)?\s*(?:temperature|temp).*?"
    r"(?:in\s+)?([\w\s]+?)\s+(?:on\s+)?([\w\s,]+\d{4}|\w+\s+\d{1,2})",
    re.IGNORECASE,
)
BUCKET_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*°?\s*([FfCc])?")
SINGLE_TEMP_PATTERN = re.compile(r"[>≥<≤]\s*(\d+(?:\.\d+)?)\s*°?\s*([FfCc])?")
PRECIP_PATTERN = re.compile(r"precipitation|rain", re.IGNORECASE)


class PolymarketClient(AbstractMarketClient):
    """Polymarket CLOB + Gamma API client."""

    platform = Platform.POLYMARKET

    def __init__(self, config: dict):
        self.config = config
        self.gamma_host = config.get("gamma_host", "https://gamma-api.polymarket.com")
        self.clob_host = config.get("clob_host", "https://clob.polymarket.com")
        self.chain_id = config.get("chain_id", 137)
        self._session: Optional[aiohttp.ClientSession] = None
        self._clob_client = None

    async def connect(self) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={"Accept": "application/json"},
        )

        # Initialize py-clob-client for authenticated operations
        pk = os.getenv("POLYMARKET_PK")
        funder = os.getenv("POLYMARKET_FUNDER")
        if pk and funder:
            try:
                from py_clob_client.client import ClobClient

                self._clob_client = ClobClient(
                    host=self.clob_host,
                    key=pk,
                    chain_id=self.chain_id,
                    signature_type=1,
                    funder=funder,
                )
                self._clob_client.set_api_creds(
                    self._clob_client.create_or_derive_api_creds()
                )
                logger.info("Polymarket CLOB client authenticated")
            except Exception as e:
                logger.warning("CLOB client init failed (read-only mode): %s", e)
                self._clob_client = None
        else:
            logger.info("Polymarket running in read-only mode (no PK/FUNDER)")

    async def _gamma_get(self, endpoint: str, params: dict | None = None) -> Any:
        """Make a GET request to Gamma API."""
        url = f"{self.gamma_host}{endpoint}"
        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def _clob_get(self, endpoint: str, params: dict | None = None) -> Any:
        """Make a GET request to CLOB API."""
        url = f"{self.clob_host}{endpoint}"
        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def get_weather_markets(self) -> list[Market]:
        """Fetch weather markets from Gamma API."""
        markets = []

        # Search by weather-related terms
        search_terms = ["weather", "temperature", "precipitation", "rain"]
        seen_ids = set()

        for term in search_terms:
            try:
                data = await self._gamma_get(
                    "/markets",
                    params={
                        "closed": "false",
                        "limit": 100,
                        "active": "true",
                        "tag": term,
                    },
                )
                if not isinstance(data, list):
                    data = data.get("data", data.get("markets", []))

                for item in data:
                    mid = item.get("condition_id") or item.get("id", "")
                    if mid in seen_ids:
                        continue
                    seen_ids.add(mid)

                    market = self._parse_gamma_market(item)
                    if market and market.is_weather:
                        markets.append(market)
            except Exception as e:
                logger.warning("Gamma search for '%s' failed: %s", term, e)

        # Also search by keywords in title
        for keyword in ["highest temperature", "lowest temperature", "rain"]:
            try:
                data = await self._gamma_get(
                    "/markets",
                    params={"closed": "false", "limit": 50, "slug_contains": keyword.replace(" ", "-")},
                )
                if not isinstance(data, list):
                    data = data.get("data", data.get("markets", []))

                for item in data:
                    mid = item.get("condition_id") or item.get("id", "")
                    if mid in seen_ids:
                        continue
                    seen_ids.add(mid)

                    market = self._parse_gamma_market(item)
                    if market and market.is_weather:
                        markets.append(market)
            except Exception as e:
                logger.debug("Gamma keyword search failed: %s", e)

        logger.info("Found %d Polymarket weather markets", len(markets))
        return markets

    async def get_all_markets(self) -> list[Market]:
        """Fetch all active markets for arb scanning."""
        markets = []
        offset = 0
        limit = 100

        while True:
            try:
                data = await self._gamma_get(
                    "/markets",
                    params={"closed": "false", "active": "true", "limit": limit, "offset": offset},
                )
                if not isinstance(data, list):
                    data = data.get("data", data.get("markets", []))

                if not data:
                    break

                for item in data:
                    market = self._parse_gamma_market(item)
                    if market:
                        markets.append(market)

                if len(data) < limit:
                    break
                offset += limit
            except Exception as e:
                logger.warning("get_all_markets failed at offset %d: %s", offset, e)
                break

        return markets

    def _parse_gamma_market(self, data: dict) -> Optional[Market]:
        """Parse a Gamma API market response into our Market dataclass."""
        try:
            title = data.get("question", data.get("title", ""))
            condition_id = data.get("condition_id", "")
            market_id = condition_id or str(data.get("id", ""))

            # Parse resolution date
            end_str = data.get("end_date_iso", data.get("end_date", ""))
            resolution_date = None
            if end_str:
                try:
                    resolution_date = datetime.fromisoformat(
                        end_str.replace("Z", "+00:00")
                    )
                except (ValueError, TypeError):
                    pass

            # Parse outcomes/tokens
            outcomes = []
            tokens = data.get("tokens", [])
            if tokens:
                for tok in tokens:
                    outcome_name = tok.get("outcome", "")
                    token_id = tok.get("token_id", "")
                    price = float(tok.get("price", 0))
                    outcomes.append(
                        Outcome(
                            token_id=token_id,
                            name=outcome_name,
                            yes_price=price if outcome_name.upper() == "YES" else 0,
                            no_price=price if outcome_name.upper() == "NO" else 0,
                            platform=Platform.POLYMARKET,
                        )
                    )
            # If no tokens, try to parse from clobTokenIds
            elif data.get("clobTokenIds"):
                clob_ids = data["clobTokenIds"]
                if isinstance(clob_ids, str):
                    import json
                    clob_ids = json.loads(clob_ids)
                outcome_names = data.get("outcomes", ["Yes", "No"])
                if isinstance(outcome_names, str):
                    import json
                    outcome_names = json.loads(outcome_names)
                outcome_prices = data.get("outcomePrices", [])
                if isinstance(outcome_prices, str):
                    import json
                    outcome_prices = json.loads(outcome_prices)

                for i, tid in enumerate(clob_ids):
                    name = outcome_names[i] if i < len(outcome_names) else f"Outcome_{i}"
                    price = float(outcome_prices[i]) if i < len(outcome_prices) else 0.0
                    outcomes.append(
                        Outcome(
                            token_id=tid,
                            name=name,
                            yes_price=price,
                            platform=Platform.POLYMARKET,
                        )
                    )

            tags = data.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]

            market = Market(
                market_id=market_id,
                title=title,
                platform=Platform.POLYMARKET,
                outcomes=outcomes,
                resolution_date=resolution_date,
                tags=tags,
                is_active=data.get("active", True) and not data.get("closed", False),
                condition_id=condition_id,
                slug=data.get("slug", ""),
            )

            # Parse weather metadata from title
            self._parse_weather_metadata(market)

            return market

        except Exception as e:
            logger.debug("Failed to parse Gamma market: %s", e)
            return None

    def _parse_weather_metadata(self, market: Market) -> None:
        """Extract city, date, buckets from market title."""
        title = market.title

        # Detect metric
        title_lower = title.lower()
        if PRECIP_PATTERN.search(title_lower):
            market.metric = "precipitation"
        elif "highest" in title_lower or "high" in title_lower:
            market.metric = "temperature_high"
        elif "lowest" in title_lower or "low" in title_lower:
            market.metric = "temperature_low"

        # Detect city from configured cities
        from config_loader import load_config
        try:
            cfg = load_config()
            cities = cfg.get("weather", {}).get("cities", {})
            for city_name, city_data in cities.items():
                keywords = city_data.get("keywords", [city_name.lower()])
                for kw in keywords:
                    if kw.lower() in title_lower:
                        market.city = city_name
                        break
                if market.city:
                    break
        except Exception:
            # Fallback: try common city names
            for city in ["NYC", "New York", "London", "Chicago", "Seoul"]:
                if city.lower() in title_lower:
                    market.city = city.split()[0] if " " in city else city
                    break

        # Parse buckets from outcome names
        for outcome in market.outcomes:
            match = BUCKET_PATTERN.search(outcome.name)
            if match:
                low, high = float(match.group(1)), float(match.group(2))
                unit = match.group(3)
                if unit and unit.upper() == "C":
                    market.unit = "celsius"
                market.buckets.append((low, high))

    async def get_orderbook(self, token_id: str) -> Orderbook:
        """Fetch orderbook from CLOB API."""
        try:
            data = await self._clob_get("/book", params={"token_id": token_id})

            bids = []
            asks = []
            for b in data.get("bids", []):
                bids.append(OrderbookLevel(
                    price=float(b.get("price", 0)),
                    size=float(b.get("size", 0)),
                ))
            for a in data.get("asks", []):
                asks.append(OrderbookLevel(
                    price=float(a.get("price", 0)),
                    size=float(a.get("size", 0)),
                ))

            # Sort: bids descending, asks ascending
            bids.sort(key=lambda x: x.price, reverse=True)
            asks.sort(key=lambda x: x.price)

            return Orderbook(bids=bids, asks=asks, timestamp=datetime.now(timezone.utc))

        except Exception as e:
            logger.warning("get_orderbook failed for %s: %s", token_id, e)
            return Orderbook()

    async def place_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
        order_type: OrderType = OrderType.GTC,
    ) -> Order:
        """Place order via py-clob-client."""
        if not self._clob_client:
            return Order(
                order_id="",
                market_id="",
                token_id=token_id,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                status=OrderStatus.FAILED,
            )

        try:
            from py_clob_client.order_builder.constants import BUY, SELL

            # On Polymarket CLOB, each outcome (YES/NO) has its own token_id.
            # To take a YES position, you BUY the YES token.
            # To take a NO position, you BUY the NO token.
            # SELL is only for exiting an existing position.
            # The caller must pass the correct token_id for the desired outcome.
            clob_side = SELL if side.upper() == "SELL" else BUY

            order_args = {
                "token_id": token_id,
                "price": price,
                "size": size,
                "side": clob_side,
            }

            if order_type == OrderType.FOK:
                from py_clob_client.clob_types import OrderType as ClobOrderType
                signed = self._clob_client.create_order(order_args)
                resp = self._clob_client.post_order(signed, ClobOrderType.FOK)
            else:
                from py_clob_client.clob_types import OrderType as ClobOrderType
                signed = self._clob_client.create_order(order_args)
                resp = self._clob_client.post_order(signed, ClobOrderType.GTC)

            order_id = resp.get("orderID", resp.get("id", ""))
            status = OrderStatus.PENDING
            if resp.get("status") == "matched":
                status = OrderStatus.FILLED

            return Order(
                order_id=order_id,
                market_id="",
                token_id=token_id,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                status=status,
                timestamp=datetime.now(timezone.utc),
                platform=Platform.POLYMARKET,
            )

        except Exception as e:
            logger.error("place_order failed: %s", e)
            return Order(
                order_id="",
                market_id="",
                token_id=token_id,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                status=OrderStatus.FAILED,
            )

    async def cancel_order(self, order_id: str) -> bool:
        if not self._clob_client:
            return False
        try:
            self._clob_client.cancel(order_id)
            return True
        except Exception as e:
            logger.error("cancel_order failed: %s", e)
            return False

    async def get_positions(self) -> list[Position]:
        """Get positions. Requires authenticated client."""
        # In dry_run, return empty
        if not self._clob_client:
            return []
        # The positions API varies; attempt via data-api
        try:
            funder = os.getenv("POLYMARKET_FUNDER", "")
            if not funder:
                return []
            async with self._session.get(
                f"https://data-api.polymarket.com/positions",
                params={"user": funder},
            ) as resp:
                data = await resp.json()
                positions = []
                for item in data if isinstance(data, list) else []:
                    positions.append(Position(
                        market_id=item.get("conditionId", ""),
                        token_id=item.get("tokenId", ""),
                        market_title=item.get("title", ""),
                        side=item.get("side", "YES"),
                        size=float(item.get("size", 0)),
                        entry_price=float(item.get("avgPrice", 0)),
                        current_price=float(item.get("currentPrice", 0)),
                        platform=Platform.POLYMARKET,
                    ))
                return positions
        except Exception as e:
            logger.warning("get_positions failed: %s", e)
            return []

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Poll order status from CLOB API."""
        if not self._clob_client:
            return OrderStatus.FAILED
        try:
            order_data = self._clob_client.get_order(order_id)
            status_str = ""
            if isinstance(order_data, dict):
                status_str = order_data.get("status", "")
            else:
                status_str = getattr(order_data, "status", "")
            mapping = {
                "matched": OrderStatus.FILLED,
                "live": OrderStatus.PENDING,
                "delayed": OrderStatus.PENDING,
                "canceled": OrderStatus.CANCELLED,
                "cancelled": OrderStatus.CANCELLED,
            }
            return mapping.get(status_str, OrderStatus.PENDING)
        except Exception as e:
            logger.debug("get_order_status failed: %s", e)
            return OrderStatus.PENDING

    async def get_balance(self) -> float:
        """Get USDC balance via on-chain query or data-api."""
        funder = os.getenv("POLYMARKET_FUNDER", "")
        if not funder:
            return 0.0

        # Try data-api balance endpoint
        try:
            async with self._session.get(
                "https://data-api.polymarket.com/value",
                params={"user": funder},
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, dict):
                        return float(data.get("balance", data.get("value", 0)))
                    return float(data) if data else 0.0
        except Exception as e:
            logger.debug("Polymarket balance via data-api failed: %s", e)

        # Fallback: try CLOB client if available
        if self._clob_client:
            try:
                # py-clob-client may expose balance
                bal = self._clob_client.get_balance_allowance()
                if isinstance(bal, dict):
                    return float(bal.get("balance", 0)) / 1e6  # USDC has 6 decimals
                return 0.0
            except Exception:
                pass

        return 0.0

    async def close(self) -> None:
        if self._session:
            await self._session.close()
