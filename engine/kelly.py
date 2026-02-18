"""Kelly Criterion position sizing with half-Kelly default."""

from __future__ import annotations

import logging

from config_loader import load_config

logger = logging.getLogger(__name__)


class KellySizer:
    """
    Calculates optimal bet size using the Kelly Criterion.

    For prediction markets (binary outcome, pays $1 on win):
        f* = (p * b - q) / b
        Simplified: f* = (model_prob - market_price) / (1 - market_price)

    We use half-Kelly by default for safety (75% of growth, much less variance).
    """

    def __init__(self):
        config = load_config()
        kelly_cfg = config.get("kelly", {})
        self.fraction = kelly_cfg.get("fraction", 0.5)
        self.min_bet = kelly_cfg.get("min_bet", 0.50)
        self.max_bet = kelly_cfg.get("max_bet", 5.00)

    def calculate(
        self,
        model_prob: float,
        market_price: float,
        bankroll: float,
        max_bankroll_pct: float = 0.02,
        max_bet_override: float | None = None,
    ) -> float:
        """
        Calculate bet size.

        Args:
            model_prob: Our estimated probability of winning (0-1)
            market_price: Current market price / cost per share (0-1)
            bankroll: Total available capital
            max_bankroll_pct: Maximum percentage of bankroll per trade
            max_bet_override: Override max bet (for Mode B small positions)

        Returns:
            Bet size in USD. Returns 0 if bet is not worthwhile.
        """
        if model_prob <= 0 or model_prob >= 1:
            return 0.0
        if market_price <= 0 or market_price >= 1:
            return 0.0
        if bankroll <= 0:
            return 0.0

        # Kelly formula for prediction markets
        # f* = (model_prob - market_price) / (1 - market_price)
        edge = model_prob - market_price
        if edge <= 0:
            return 0.0

        kelly_fraction = edge / (1 - market_price)

        # Apply fraction (half-Kelly by default)
        adjusted = kelly_fraction * self.fraction

        # Convert to dollar amount
        bet_size = adjusted * bankroll

        # Apply caps
        max_bet = max_bet_override if max_bet_override is not None else self.max_bet
        bankroll_cap = bankroll * max_bankroll_pct

        bet_size = min(bet_size, max_bet, bankroll_cap)

        # Apply floor
        if bet_size < self.min_bet:
            return 0.0

        # Round to 2 decimals
        bet_size = round(bet_size, 2)

        logger.debug(
            "Kelly: prob=%.3f price=%.3f edge=%.3f kelly_f=%.4f "
            "adjusted=%.4f size=$%.2f (bankroll=$%.2f)",
            model_prob, market_price, edge, kelly_fraction,
            adjusted, bet_size, bankroll,
        )

        return bet_size

    def calculate_arb(
        self,
        net_edge: float,
        total_cost: float,
        bankroll: float,
        max_bankroll_pct: float = 0.02,
    ) -> float:
        """
        Calculate position size for arbitrage (guaranteed profit).

        For arb, Kelly says bet as much as possible since it's risk-free.
        We still cap by bankroll percentage for capital management.
        """
        if net_edge <= 0 or total_cost <= 0 or bankroll <= 0:
            return 0.0

        # For risk-free arb, bet more aggressively
        # But still respect bankroll caps
        max_size = bankroll * max_bankroll_pct * 2  # 2x normal for arb since it's risk-free
        max_size = min(max_size, self.max_bet * 2)

        bet_size = min(max_size, bankroll * 0.05)  # Up to 5% of bankroll per arb
        bet_size = max(self.min_bet, round(bet_size, 2))

        return bet_size

    def calculate_ladder(
        self,
        total_prob: float,
        total_cost: float,
        bankroll: float,
        num_legs: int,
        max_bankroll_pct: float = 0.02,
    ) -> float:
        """
        Calculate total position size for ladder strategy.
        Returns total USD to spread across all legs.
        """
        if total_prob <= 0 or total_cost <= 0 or bankroll <= 0:
            return 0.0

        # EV-based sizing
        edge = total_prob - total_cost
        if edge <= 0:
            return 0.0

        # Use Kelly with total probability as win prob and total cost as price
        kelly_f = edge / (1 - total_cost) if total_cost < 1 else 0
        adjusted = kelly_f * self.fraction
        bet_size = adjusted * bankroll

        # Cap
        bet_size = min(bet_size, self.max_bet * num_legs, bankroll * max_bankroll_pct)
        bet_size = max(0, round(bet_size, 2))

        return bet_size
