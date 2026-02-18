"""Risk management: exposure caps, daily loss limits, killswitch, correlation tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from config_loader import load_config

logger = logging.getLogger(__name__)


@dataclass
class RiskState:
    """Current risk state tracked in memory."""
    daily_pnl: float = 0.0
    daily_trades: int = 0
    open_positions: int = 0
    total_exposure: float = 0.0
    exposure_by_market: dict[str, float] = field(default_factory=dict)
    killswitch_active: bool = False
    killswitch_until: Optional[datetime] = None
    day_start: Optional[datetime] = None
    # Correlation tracking
    exposure_by_city: dict[str, float] = field(default_factory=dict)


class RiskManager:
    """
    Enforces risk limits before every trade.

    Rules:
    - max_bet_per_trade: Hard cap on any single trade
    - max_bankroll_pct: Max % of bankroll per trade
    - max_daily_loss_pct: Killswitch trigger
    - max_open_positions: Position count limit
    - max_exposure_per_market: $ limit per market
    - max_global_exposure_pct: % of bankroll deployed
    - max_slippage_pct: Abort if fill price > expected
    - max_orderbook_pct: Don't take > X% of depth
    - killswitch_cooldown_hours: How long to pause after trigger
    """

    def __init__(self):
        self.state = RiskState()
        self._reset_daily()

    def _reset_daily(self):
        """Reset daily counters at start of new day."""
        now = datetime.now(timezone.utc)
        if self.state.day_start is None or self.state.day_start.date() != now.date():
            self.state.daily_pnl = 0.0
            self.state.daily_trades = 0
            self.state.day_start = now

    def can_trade(
        self,
        bet_size: float,
        bankroll: float,
        market_id: str = "",
        city: str = "",
        orderbook_depth: float = float("inf"),
    ) -> tuple[bool, str]:
        """
        Check if a trade is allowed under all risk rules.

        Returns:
            (allowed: bool, reason: str)
        """
        self._reset_daily()
        config = load_config()
        risk_cfg = config.get("risk", {})
        enhancements = config.get("enhancements", {})

        # Killswitch check
        if self.state.killswitch_active:
            if self.state.killswitch_until and datetime.now(timezone.utc) < self.state.killswitch_until:
                remaining = (self.state.killswitch_until - datetime.now(timezone.utc)).total_seconds() / 3600
                return False, f"Killswitch active ({remaining:.1f}h remaining)"
            else:
                self.state.killswitch_active = False
                self.state.killswitch_until = None
                logger.info("Killswitch cooldown expired, resuming trading")

        # Max bet per trade
        max_bet = risk_cfg.get("max_bet_per_trade", 5.0)
        if bet_size > max_bet:
            return False, f"Bet ${bet_size:.2f} exceeds max ${max_bet:.2f}"

        # Max bankroll percentage
        max_pct = risk_cfg.get("max_bankroll_pct", 0.02)
        if bankroll > 0 and bet_size > bankroll * max_pct:
            return False, f"Bet ${bet_size:.2f} exceeds {max_pct*100:.0f}% of bankroll (${bankroll*max_pct:.2f})"

        # Daily loss check
        max_daily_loss_pct = risk_cfg.get("max_daily_loss_pct", 0.10)
        if bankroll > 0 and self.state.daily_pnl < -(max_daily_loss_pct * bankroll):
            self._trigger_killswitch(risk_cfg)
            return False, f"Daily loss limit hit (${self.state.daily_pnl:.2f})"

        # Open positions
        max_positions = risk_cfg.get("max_open_positions", 15)
        if self.state.open_positions >= max_positions:
            return False, f"Max open positions ({max_positions}) reached"

        # Per-market exposure
        max_per_market = risk_cfg.get("max_exposure_per_market", 10.0)
        current_market_exposure = self.state.exposure_by_market.get(market_id, 0.0)
        if current_market_exposure + bet_size > max_per_market:
            return False, f"Market exposure ${current_market_exposure + bet_size:.2f} exceeds ${max_per_market:.2f}"

        # Global exposure
        max_global_pct = risk_cfg.get("max_global_exposure_pct", 0.50)
        if bankroll > 0 and (self.state.total_exposure + bet_size) > bankroll * max_global_pct:
            return False, f"Global exposure would exceed {max_global_pct*100:.0f}% of bankroll"

        # Orderbook depth
        max_book_pct = risk_cfg.get("max_orderbook_pct", 0.50)
        if orderbook_depth < float("inf") and orderbook_depth > 0:
            if bet_size > orderbook_depth * max_book_pct:
                return False, f"Bet would take {(bet_size/orderbook_depth)*100:.0f}% of orderbook depth"

        # Min liquidity
        min_liquidity = risk_cfg.get("min_liquidity_usd", 50)
        if 0 < orderbook_depth < min_liquidity:
            return False, f"Insufficient liquidity (${orderbook_depth:.2f} < ${min_liquidity:.2f})"

        # Correlation tracking
        if enhancements.get("correlation_tracking") and city:
            max_corr = enhancements.get("max_correlated_exposure", 0.15)
            city_exposure = self.state.exposure_by_city.get(city, 0.0)
            if bankroll > 0 and (city_exposure + bet_size) > bankroll * max_corr:
                return False, f"Correlated exposure for {city} would exceed {max_corr*100:.0f}%"

        return True, "OK"

    def record_trade(
        self,
        bet_size: float,
        market_id: str,
        city: str = "",
    ):
        """Record a new trade for risk tracking."""
        self.state.daily_trades += 1
        self.state.open_positions += 1
        self.state.total_exposure += bet_size
        self.state.exposure_by_market[market_id] = (
            self.state.exposure_by_market.get(market_id, 0.0) + bet_size
        )
        if city:
            self.state.exposure_by_city[city] = (
                self.state.exposure_by_city.get(city, 0.0) + bet_size
            )

    def record_pnl(self, pnl: float, market_id: str = "", size: float = 0.0, city: str = ""):
        """Record PnL from a closed position."""
        self.state.daily_pnl += pnl
        self.state.open_positions = max(0, self.state.open_positions - 1)
        self.state.total_exposure = max(0, self.state.total_exposure - size)
        if market_id and market_id in self.state.exposure_by_market:
            self.state.exposure_by_market[market_id] = max(
                0, self.state.exposure_by_market[market_id] - size
            )
        if city and city in self.state.exposure_by_city:
            self.state.exposure_by_city[city] = max(
                0, self.state.exposure_by_city[city] - size
            )

    def _trigger_killswitch(self, risk_cfg: dict):
        """Activate the killswitch."""
        from datetime import timedelta
        cooldown = risk_cfg.get("killswitch_cooldown_hours", 6)
        self.state.killswitch_active = True
        self.state.killswitch_until = datetime.now(timezone.utc) + timedelta(hours=cooldown)
        logger.critical(
            "KILLSWITCH TRIGGERED: Daily PnL=$%.2f. Pausing for %dh until %s",
            self.state.daily_pnl, cooldown, self.state.killswitch_until.isoformat(),
        )

    def check_slippage(self, expected_price: float, actual_price: float) -> bool:
        """Return True if slippage is within acceptable range."""
        config = load_config()
        max_slippage = config.get("risk", {}).get("max_slippage_pct", 0.02)
        if expected_price <= 0:
            return False
        slippage = abs(actual_price - expected_price) / expected_price
        return slippage <= max_slippage

    def get_status(self, bankroll: float) -> dict:
        """Get current risk status for monitoring."""
        self._reset_daily()
        return {
            "daily_pnl": round(self.state.daily_pnl, 2),
            "daily_trades": self.state.daily_trades,
            "open_positions": self.state.open_positions,
            "total_exposure": round(self.state.total_exposure, 2),
            "exposure_pct": round(self.state.total_exposure / bankroll * 100, 1) if bankroll > 0 else 0,
            "killswitch": self.state.killswitch_active,
            "killswitch_until": self.state.killswitch_until.isoformat() if self.state.killswitch_until else None,
        }

    def force_pause(self):
        """Manually trigger killswitch (via Telegram /kill command)."""
        config = load_config()
        self._trigger_killswitch(config.get("risk", {}))

    def force_resume(self):
        """Manually resume trading (via Telegram /resume command)."""
        self.state.killswitch_active = False
        self.state.killswitch_until = None
        logger.info("Trading manually resumed")
