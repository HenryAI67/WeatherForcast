"""Order execution engine: maker-first strategy with FOK fallback and real fill polling."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from clients.base import (
    AbstractMarketClient,
    Order,
    OrderStatus,
    OrderType,
    Platform,
)
from config_loader import load_config
from engine.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class TradeResult:
    """Result of an executed trade."""
    success: bool
    order: Optional[Order] = None
    pnl: float = 0.0
    message: str = ""
    strategy: str = ""
    edge: float = 0.0
    model_prob: float = 0.0


class DuplicateOrderGuard:
    """Prevents duplicate orders on the same token within a cooldown window."""

    def __init__(self, cooldown_seconds: float = 120):
        self._recent: dict[str, float] = {}  # token_id -> last_order_timestamp
        self._cooldown = cooldown_seconds

    def check_and_mark(self, token_id: str) -> bool:
        """Return True if order is allowed (not a duplicate). Marks the token."""
        now = time.monotonic()
        last = self._recent.get(token_id, 0)
        if now - last < self._cooldown:
            return False
        self._recent[token_id] = now
        return True

    def cleanup(self):
        """Remove stale entries."""
        now = time.monotonic()
        self._recent = {k: v for k, v in self._recent.items() if now - v < self._cooldown * 2}


class Executor:
    """
    Handles order placement with:
    - Maker-first strategy (limit orders)
    - FOK fallback for high-edge time-sensitive trades
    - Real fill status polling via exchange APIs
    - Slippage protection
    - Duplicate order guard
    """

    def __init__(
        self,
        poly_client: Optional[AbstractMarketClient] = None,
        kalshi_client: Optional[AbstractMarketClient] = None,
        risk_manager: Optional[RiskManager] = None,
    ):
        self.clients: dict[Platform, AbstractMarketClient] = {}
        if poly_client:
            self.clients[Platform.POLYMARKET] = poly_client
        if kalshi_client:
            self.clients[Platform.KALSHI] = kalshi_client
        self.risk_manager = risk_manager
        self.dup_guard = DuplicateOrderGuard()

    def _get_client(self, platform: Platform) -> Optional[AbstractMarketClient]:
        return self.clients.get(platform)

    async def execute_weather_trade(
        self,
        token_id: str,
        side: str,
        price: float,
        size_usd: float,
        platform: Platform,
        edge: float = 0.0,
        model_prob: float = 0.0,
        mode: str = "A",
    ) -> TradeResult:
        """
        Execute a weather strategy trade.

        Uses maker (limit) order at price + $0.01 for weather markets
        since Polymarket weather has ZERO fees.
        """
        config = load_config()
        is_dry_run = config.get("mode", "dry_run") != "live"

        client = self._get_client(platform)
        if not client and not is_dry_run:
            return TradeResult(
                success=False,
                message=f"No client for platform {platform.value}",
            )

        # Duplicate guard
        if not self.dup_guard.check_and_mark(token_id):
            return TradeResult(success=False, message="Duplicate order cooldown active")

        # Calculate order quantity (contracts)
        qty = size_usd / price if price > 0 else 0
        if qty < 1:
            return TradeResult(success=False, message="Quantity too small")

        # Determine order type and price
        order_type = OrderType.GTC
        order_price = round(price + 0.01, 2)
        order_price = min(order_price, 0.99)

        if is_dry_run:
            logger.info(
                "[DRY RUN] Weather %s %s @ $%.2f x%.0f ($%.2f) edge=%.3f mode=%s [%s]",
                side, token_id[:16], order_price, qty, size_usd, edge, mode, platform.value,
            )
            return TradeResult(
                success=True,
                order=Order(
                    order_id=f"dry_{datetime.now(timezone.utc).timestamp():.0f}",
                    market_id="",
                    token_id=token_id,
                    side=side,
                    price=order_price,
                    size=qty,
                    order_type=order_type,
                    status=OrderStatus.FILLED,
                    filled_price=order_price,
                    filled_size=qty,
                    platform=platform,
                    timestamp=datetime.now(timezone.utc),
                ),
                pnl=0.0,
                strategy="weather",
                edge=edge,
                model_prob=model_prob,
                message=f"DRY RUN: {side} @ ${order_price:.2f}",
            )

        # Live execution
        order = await client.place_order(
            token_id=token_id,
            side=side,
            price=order_price,
            size=qty,
            order_type=order_type,
        )

        if order.status == OrderStatus.FAILED:
            return TradeResult(
                success=False,
                order=order,
                message=f"Order failed: {order.order_id}",
            )

        # Poll for fill with timeout
        if order.status == OrderStatus.PENDING:
            fill_timeout = 60  # seconds
            filled = await self._poll_fill_status(order, client, fill_timeout)
            if not filled:
                await client.cancel_order(order.order_id)
                return TradeResult(
                    success=False,
                    order=order,
                    message=f"Order not filled within {fill_timeout}s, cancelled",
                )

        logger.info(
            "EXECUTED Weather %s %s @ $%.2f x%.0f ($%.2f) edge=%.3f mode=%s [%s]",
            side, token_id[:16], order_price, qty, size_usd, edge, mode, platform.value,
        )

        return TradeResult(
            success=True,
            order=order,
            strategy="weather",
            edge=edge,
            model_prob=model_prob,
            message=f"Filled: {side} @ ${order_price:.2f}",
        )

    async def execute_arb_trade(
        self,
        legs: list[dict],
    ) -> TradeResult:
        """
        Execute a sum-to-one arbitrage trade.

        All legs must be filled. If any leg fails, cancel all others.

        Args:
            legs: List of {token_id, side, price, size, platform}
        """
        config = load_config()
        is_dry_run = config.get("mode", "dry_run") != "live"
        fill_timeout = config.get("arb", {}).get("fill_timeout_seconds", 30)

        if is_dry_run:
            total_cost = sum(l["price"] * l["size"] for l in legs)
            logger.info(
                "[DRY RUN] Arb: %d legs, total cost=$%.2f, edge=$%.4f",
                len(legs), total_cost, 1.0 - sum(l["price"] for l in legs),
            )
            return TradeResult(
                success=True,
                strategy="sum_to_one",
                message=f"DRY RUN: {len(legs)} legs, cost=${total_cost:.2f}",
            )

        # Place all legs simultaneously
        tasks = []
        for leg in legs:
            client = self._get_client(leg["platform"])
            if not client:
                return TradeResult(
                    success=False,
                    message=f"No client for {leg['platform']}",
                )

            total_edge = 1.0 - sum(l["price"] for l in legs)
            order_type = OrderType.FOK if total_edge > 0.03 else OrderType.GTC

            tasks.append(
                client.place_order(
                    token_id=leg["token_id"],
                    side=leg["side"],
                    price=leg["price"],
                    size=leg["size"],
                    order_type=order_type,
                )
            )

        orders = await asyncio.gather(*tasks, return_exceptions=True)

        # Check results
        successful = []
        failed = []
        for i, result in enumerate(orders):
            if isinstance(result, Exception):
                failed.append((i, str(result)))
            elif result.status == OrderStatus.FAILED:
                failed.append((i, "order failed"))
            else:
                successful.append(result)

        if failed:
            for order in successful:
                client = self._get_client(order.platform)
                if client:
                    await client.cancel_order(order.order_id)
            return TradeResult(
                success=False,
                message=f"Arb failed: {len(failed)} legs failed, cancelled {len(successful)} successful legs",
            )

        # Poll pending orders for fill
        pending = [o for o in successful if o.status == OrderStatus.PENDING]
        if pending:
            fill_results = await asyncio.gather(*[
                self._poll_fill_status(o, self._get_client(o.platform), fill_timeout)
                for o in pending
            ])
            unfilled = [pending[i] for i, filled in enumerate(fill_results) if not filled]

            if unfilled:
                # Cancel ALL to avoid partial exposure
                for order in successful:
                    client = self._get_client(order.platform)
                    if client:
                        await client.cancel_order(order.order_id)
                return TradeResult(
                    success=False,
                    message=f"Arb timeout: {len(unfilled)} legs unfilled, all cancelled",
                )

        total_cost = sum(o.price * o.size for o in successful)
        logger.info(
            "EXECUTED Arb: %d legs filled, total cost=$%.2f",
            len(successful), total_cost,
        )

        return TradeResult(
            success=True,
            strategy="sum_to_one",
            edge=1.0 - sum(l["price"] for l in legs),
            message=f"Arb filled: {len(successful)} legs, cost=${total_cost:.2f}",
        )

    async def _poll_fill_status(
        self,
        order: Order,
        client: AbstractMarketClient,
        timeout: float,
    ) -> bool:
        """Poll exchange API for actual order fill status."""
        if not client or not order.order_id:
            return False

        poll_interval = 3  # seconds between polls
        elapsed = 0.0

        while elapsed < timeout:
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

            try:
                status = await client.get_order_status(order.order_id)
                if status == OrderStatus.FILLED:
                    order.status = OrderStatus.FILLED
                    return True
                if status in (OrderStatus.CANCELLED, OrderStatus.FAILED):
                    order.status = status
                    return False
            except Exception as e:
                logger.debug("Fill poll error: %s", e)

        return False
