"""Position tracking, exit management, and capital recycling."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from clients.base import AbstractMarketClient, Platform, Position
from config_loader import load_config

logger = logging.getLogger(__name__)


@dataclass
class TrackedPosition:
    """A position with tracking metadata."""
    market_id: str
    token_id: str
    market_title: str
    side: str
    size: float           # number of contracts
    entry_price: float
    cost_basis: float     # total USD spent
    platform: Platform
    strategy: str         # weather or sum_to_one
    model_prob: float
    edge: float
    city: str = ""
    opened_at: Optional[datetime] = None
    # Exit tracking
    exit_target: float = 0.0     # price to sell at for profit
    current_price: float = 0.0
    unrealized_pnl: float = 0.0

    @property
    def age_hours(self) -> float:
        if not self.opened_at:
            return 0.0
        delta = datetime.now(timezone.utc) - self.opened_at
        return delta.total_seconds() / 3600


class PositionManager:
    """
    Manages open positions with:
    - Exit target monitoring (sell at 85% of fair value for capital recycling)
    - Auto-exit on convergence
    - Position aging alerts
    """

    def __init__(
        self,
        poly_client: Optional[AbstractMarketClient] = None,
        kalshi_client: Optional[AbstractMarketClient] = None,
    ):
        self.positions: dict[str, TrackedPosition] = {}  # token_id -> position
        self.clients: dict[Platform, AbstractMarketClient] = {}
        if poly_client:
            self.clients[Platform.POLYMARKET] = poly_client
        if kalshi_client:
            self.clients[Platform.KALSHI] = kalshi_client

    def add_position(
        self,
        token_id: str,
        market_id: str,
        market_title: str,
        side: str,
        size: float,
        entry_price: float,
        platform: Platform,
        strategy: str,
        model_prob: float = 0.0,
        edge: float = 0.0,
        city: str = "",
    ):
        """Track a new position."""
        config = load_config()
        exit_pct = config.get("positions", {}).get("exit_target_pct", 0.85)

        cost_basis = size * entry_price
        exit_target = model_prob * exit_pct if model_prob > 0 else 0.0

        pos = TrackedPosition(
            market_id=market_id,
            token_id=token_id,
            market_title=market_title,
            side=side,
            size=size,
            entry_price=entry_price,
            cost_basis=cost_basis,
            platform=platform,
            strategy=strategy,
            model_prob=model_prob,
            edge=edge,
            city=city,
            opened_at=datetime.now(timezone.utc),
            exit_target=exit_target,
        )

        self.positions[token_id] = pos
        logger.info(
            "Position opened: %s %s @ $%.2f x%.0f ($%.2f) exit_target=$%.2f",
            side, market_title[:40], entry_price, size, cost_basis, exit_target,
        )

    def remove_position(self, token_id: str) -> Optional[TrackedPosition]:
        """Remove and return a closed position."""
        return self.positions.pop(token_id, None)

    async def check_exits(self) -> list[dict]:
        """
        Check all open positions for exit conditions.

        Returns list of exit signals:
        [{"token_id": ..., "action": "sell", "reason": ..., "current_price": ...}]
        """
        config = load_config()
        auto_exit = config.get("positions", {}).get("auto_exit", True)
        is_dry_run = config.get("mode", "dry_run") != "live"

        exit_signals = []

        for token_id, pos in list(self.positions.items()):
            # Update current price
            client = self.clients.get(pos.platform)
            if client:
                try:
                    book = await client.get_orderbook(token_id)
                    if pos.side == "YES":
                        pos.current_price = book.best_bid
                    else:
                        pos.current_price = book.best_bid  # For NO, selling = hitting bid
                except Exception:
                    continue

            if pos.current_price <= 0:
                continue

            # Calculate unrealized PnL
            if pos.side == "YES":
                pos.unrealized_pnl = (pos.current_price - pos.entry_price) * pos.size
            else:
                pos.unrealized_pnl = (pos.entry_price - pos.current_price) * pos.size

            # Exit condition 1: Price converged to model probability
            if pos.exit_target > 0 and pos.current_price >= pos.exit_target:
                exit_signals.append({
                    "token_id": token_id,
                    "position": pos,
                    "action": "sell",
                    "reason": f"Target reached: ${pos.current_price:.2f} >= ${pos.exit_target:.2f}",
                    "current_price": pos.current_price,
                })

            # Exit condition 2: Price moved significantly against us (stop loss)
            elif pos.unrealized_pnl < -(pos.cost_basis * 0.5):
                exit_signals.append({
                    "token_id": token_id,
                    "position": pos,
                    "action": "sell",
                    "reason": f"Stop loss: unrealized PnL ${pos.unrealized_pnl:.2f}",
                    "current_price": pos.current_price,
                })

            # Exit condition 3: Position too old (capital locked up too long)
            elif pos.age_hours > 72 and pos.strategy == "weather":
                exit_signals.append({
                    "token_id": token_id,
                    "position": pos,
                    "action": "hold_to_resolution",
                    "reason": f"Position aged {pos.age_hours:.0f}h, holding to resolution",
                    "current_price": pos.current_price,
                })

        # Execute exits if auto_exit enabled.
        # Returns only signals that were NOT auto-executed, so the caller
        # does not double-count PnL for positions already closed here.
        remaining_signals = []
        if auto_exit and not is_dry_run:
            for signal in exit_signals:
                if signal["action"] == "sell":
                    closed = await self._execute_exit(signal)
                    if closed:
                        # Mark as handled - caller should NOT process this again
                        signal["auto_closed"] = True
                    else:
                        remaining_signals.append(signal)
                else:
                    remaining_signals.append(signal)
        else:
            remaining_signals = exit_signals

        return remaining_signals

    async def _execute_exit(self, signal: dict) -> bool:
        """Execute an exit trade. Returns True if position was closed."""
        from clients.base import OrderStatus as OS
        pos = signal["position"]
        client = self.clients.get(pos.platform)
        if not client:
            return False

        try:
            # To exit a position: SELL the token you hold
            order = await client.place_order(
                token_id=pos.token_id,
                side="SELL",
                price=signal["current_price"],
                size=pos.size,
            )

            if order.status != OS.FAILED:
                realized_pnl = pos.unrealized_pnl
                self.remove_position(pos.token_id)
                logger.info(
                    "Position closed: %s PnL=$%.2f reason=%s",
                    pos.market_title[:40], realized_pnl, signal["reason"],
                )
                return True
            return False
        except Exception as e:
            logger.error("Exit execution failed: %s", e)
            return False

    def get_all_positions(self) -> list[TrackedPosition]:
        """Return all tracked positions."""
        return list(self.positions.values())

    def get_total_exposure(self) -> float:
        """Total USD deployed across all positions."""
        return sum(p.cost_basis for p in self.positions.values())

    def get_summary(self) -> dict:
        """Get position summary for monitoring."""
        positions = list(self.positions.values())
        total_cost = sum(p.cost_basis for p in positions)
        total_unrealized = sum(p.unrealized_pnl for p in positions)

        return {
            "open_positions": len(positions),
            "total_cost_basis": round(total_cost, 2),
            "total_unrealized_pnl": round(total_unrealized, 2),
            "weather_positions": len([p for p in positions if p.strategy == "weather"]),
            "arb_positions": len([p for p in positions if p.strategy == "sum_to_one"]),
            "oldest_position_hours": max((p.age_hours for p in positions), default=0),
            "positions": [
                {
                    "title": p.market_title[:50],
                    "side": p.side,
                    "entry": p.entry_price,
                    "current": p.current_price,
                    "pnl": round(p.unrealized_pnl, 2),
                    "age_h": round(p.age_hours, 1),
                    "strategy": p.strategy,
                }
                for p in positions
            ],
        }
