"""
Sum-to-One Guaranteed Arbitrage Engine.

Detects:
1. Binary market arb (YES + NO < $1.00)
2. Multi-outcome NegRisk arb (all outcomes sum < $1.00)
3. Cross-platform arb (same event on Polymarket vs Kalshi)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional

from clients.base import Market, Orderbook, OrderbookLevel, Outcome, Platform
from config_loader import load_config

logger = logging.getLogger(__name__)


@dataclass
class ArbLeg:
    """One leg of an arbitrage trade."""
    token_id: str
    outcome_name: str
    side: str            # always BUY for sum-to-one
    price: float         # what we'd pay (ask price)
    size: float          # number of contracts
    platform: Platform
    market_id: str
    avg_fill_price: float = 0.0  # after walking the book


@dataclass
class ArbOpportunity:
    """A detected arbitrage opportunity."""
    market_title: str
    arb_type: str           # binary, neg_risk, cross_platform
    legs: list[ArbLeg] = field(default_factory=list)
    total_cost: float = 0.0
    guaranteed_payout: float = 1.0
    raw_edge: float = 0.0
    net_edge: float = 0.0   # after fees + slippage
    estimated_fees: float = 0.0
    profit_per_unit: float = 0.0
    target_size_usd: float = 0.0
    estimated_profit: float = 0.0

    @property
    def roi_pct(self) -> float:
        if self.total_cost > 0:
            return (self.profit_per_unit / self.total_cost) * 100
        return 0.0


class ArbEngine:
    """Scans markets for sum-to-one and cross-platform arbitrage."""

    def __init__(self):
        pass

    async def scan(
        self,
        markets: list[Market],
        orderbook_fetcher=None,
    ) -> list[ArbOpportunity]:
        """
        Scan all markets for arbitrage opportunities.

        Args:
            markets: All active markets (both platforms)
            orderbook_fetcher: async callable(token_id, platform) -> Orderbook
        """
        config = load_config()
        arb_cfg = config.get("arb", {})

        if not arb_cfg.get("enabled", True):
            return []

        min_edge = arb_cfg.get("min_edge", 0.015)
        order_size = arb_cfg.get("order_size", 5.0)
        max_slippage = arb_cfg.get("max_slippage_pct", 0.02)

        opportunities = []

        # 1. Binary market arb (YES + NO < $1)
        binary_markets = [m for m in markets if m.is_binary and m.is_active]
        for market in binary_markets:
            opp = await self._check_binary_arb(
                market, min_edge, order_size, max_slippage, orderbook_fetcher
            )
            if opp:
                opportunities.append(opp)

        # 2. NegRisk multi-outcome arb (sum of all < $1)
        if arb_cfg.get("neg_risk", True):
            neg_risk_markets = [m for m in markets if m.is_neg_risk and m.is_active]
            for market in neg_risk_markets:
                opp = await self._check_neg_risk_arb(
                    market, min_edge, order_size, max_slippage, orderbook_fetcher
                )
                if opp:
                    opportunities.append(opp)

        # 3. Cross-platform arb
        if arb_cfg.get("cross_platform", True):
            poly_markets = [m for m in markets if m.platform == Platform.POLYMARKET]
            kalshi_markets = [m for m in markets if m.platform == Platform.KALSHI]
            cross_opps = await self._check_cross_platform_arb(
                poly_markets, kalshi_markets, min_edge, order_size, orderbook_fetcher
            )
            opportunities.extend(cross_opps)

        # Sort by net edge descending
        opportunities.sort(key=lambda o: o.net_edge, reverse=True)

        logger.info("Found %d arb opportunities", len(opportunities))
        return opportunities

    async def _check_binary_arb(
        self,
        market: Market,
        min_edge: float,
        order_size: float,
        max_slippage: float,
        orderbook_fetcher,
    ) -> Optional[ArbOpportunity]:
        """Check if YES + NO < $1 for a binary market."""
        if len(market.outcomes) != 2:
            return None

        # Get actual ask prices (what we'd pay)
        yes_outcome = None
        no_outcome = None
        for o in market.outcomes:
            if o.name.upper() in ("YES", "Y"):
                yes_outcome = o
            else:
                no_outcome = o

        if not yes_outcome or not no_outcome:
            # Try first = YES, second = NO
            yes_outcome = market.outcomes[0]
            no_outcome = market.outcomes[1]

        yes_ask = yes_outcome.yes_ask or yes_outcome.yes_price
        no_ask = no_outcome.yes_ask or no_outcome.yes_price

        if yes_ask <= 0 or no_ask <= 0:
            return None

        # If we have orderbook data, use actual executable prices
        if orderbook_fetcher:
            try:
                yes_book = await orderbook_fetcher(yes_outcome.token_id)
                no_book = await orderbook_fetcher(no_outcome.token_id)

                # Walk the book for target size
                yes_fill = yes_book.walk_book("BUY", order_size)
                no_fill = no_book.walk_book("BUY", order_size)

                if yes_fill > 0 and no_fill > 0:
                    # Check slippage
                    if (yes_fill - yes_ask) / yes_ask > max_slippage:
                        return None
                    if (no_fill - no_ask) / no_ask > max_slippage:
                        return None
                    yes_ask = yes_fill
                    no_ask = no_fill
            except Exception:
                pass

        total_cost = yes_ask + no_ask

        if total_cost >= 1.0:
            return None

        raw_edge = 1.0 - total_cost

        # Estimate fees
        fees = self._estimate_fees(market.platform, [yes_ask, no_ask])
        net_edge = raw_edge - fees

        if net_edge < min_edge:
            return None

        profit_per_unit = net_edge
        num_units = int(order_size / total_cost) if total_cost > 0 else 0

        return ArbOpportunity(
            market_title=market.title,
            arb_type="binary",
            legs=[
                ArbLeg(
                    token_id=yes_outcome.token_id,
                    outcome_name="YES",
                    side="BUY",
                    price=yes_ask,
                    size=num_units,
                    platform=market.platform,
                    market_id=market.market_id,
                    avg_fill_price=yes_ask,
                ),
                ArbLeg(
                    token_id=no_outcome.token_id,
                    outcome_name="NO",
                    side="BUY",
                    price=no_ask,
                    size=num_units,
                    platform=market.platform,
                    market_id=market.market_id,
                    avg_fill_price=no_ask,
                ),
            ],
            total_cost=total_cost,
            raw_edge=raw_edge,
            net_edge=net_edge,
            estimated_fees=fees,
            profit_per_unit=profit_per_unit,
            target_size_usd=order_size,
            estimated_profit=profit_per_unit * num_units,
        )

    async def _check_neg_risk_arb(
        self,
        market: Market,
        min_edge: float,
        order_size: float,
        max_slippage: float,
        orderbook_fetcher,
    ) -> Optional[ArbOpportunity]:
        """Check if sum of all outcome prices < $1 for NegRisk market."""
        config = load_config()
        max_legs = config.get("arb", {}).get("max_legs", 15)

        if len(market.outcomes) > max_legs:
            return None

        # Get ask prices for all outcomes
        ask_prices = []
        for o in market.outcomes:
            ask = o.yes_ask or o.yes_price
            if ask <= 0:
                return None  # Can't price all legs
            ask_prices.append(ask)

        # Walk orderbook if available
        fill_prices = list(ask_prices)
        if orderbook_fetcher:
            per_leg_size = order_size / len(market.outcomes) if market.outcomes else order_size
            for i, o in enumerate(market.outcomes):
                try:
                    book = await orderbook_fetcher(o.token_id)
                    fill = book.walk_book("BUY", per_leg_size)
                    if fill > 0:
                        if (fill - ask_prices[i]) / ask_prices[i] > max_slippage:
                            return None
                        fill_prices[i] = fill
                except Exception:
                    pass

        total_cost = sum(fill_prices)

        if total_cost >= 1.0:
            return None

        raw_edge = 1.0 - total_cost
        fees = self._estimate_fees(market.platform, fill_prices)
        net_edge = raw_edge - fees

        if net_edge < min_edge:
            return None

        profit_per_unit = net_edge
        num_units = max(1, int(order_size / total_cost)) if total_cost > 0 else 0

        legs = [
            ArbLeg(
                token_id=o.token_id,
                outcome_name=o.name,
                side="BUY",
                price=fill_prices[i],
                size=num_units,
                platform=market.platform,
                market_id=market.market_id,
                avg_fill_price=fill_prices[i],
            )
            for i, o in enumerate(market.outcomes)
        ]

        return ArbOpportunity(
            market_title=market.title,
            arb_type="neg_risk",
            legs=legs,
            total_cost=total_cost,
            raw_edge=raw_edge,
            net_edge=net_edge,
            estimated_fees=fees,
            profit_per_unit=profit_per_unit,
            target_size_usd=order_size,
            estimated_profit=profit_per_unit * num_units,
        )

    async def _check_cross_platform_arb(
        self,
        poly_markets: list[Market],
        kalshi_markets: list[Market],
        min_edge: float,
        order_size: float,
        orderbook_fetcher,
    ) -> list[ArbOpportunity]:
        """
        Cross-platform arb: same event, different prices.
        Buy YES on one platform + NO on the other = guaranteed profit if total < $1.
        """
        opportunities = []

        # Match markets by text similarity
        matched_pairs = self._match_cross_platform(poly_markets, kalshi_markets)

        for poly_market, kalshi_market, similarity in matched_pairs:
            if similarity < 0.6:
                continue

            # Try: Buy YES on Poly + Buy NO on Kalshi
            for poly_outcome in poly_market.outcomes:
                poly_yes = poly_outcome.yes_ask or poly_outcome.yes_price
                if poly_yes <= 0:
                    continue

                for kalshi_outcome in kalshi_market.outcomes:
                    kalshi_no = kalshi_outcome.no_ask or kalshi_outcome.no_price
                    if kalshi_no <= 0:
                        continue

                    total = poly_yes + kalshi_no
                    if total < 1.0:
                        raw_edge = 1.0 - total
                        # Kalshi has fees, Polymarket weather is free
                        fees = self._estimate_fees(Platform.KALSHI, [kalshi_no])
                        net_edge = raw_edge - fees

                        if net_edge >= min_edge:
                            opportunities.append(ArbOpportunity(
                                market_title=f"CROSS: {poly_market.title}",
                                arb_type="cross_platform",
                                legs=[
                                    ArbLeg(
                                        token_id=poly_outcome.token_id,
                                        outcome_name="YES (Polymarket)",
                                        side="BUY",
                                        price=poly_yes,
                                        size=int(order_size / total),
                                        platform=Platform.POLYMARKET,
                                        market_id=poly_market.market_id,
                                    ),
                                    ArbLeg(
                                        token_id=kalshi_outcome.token_id,
                                        outcome_name="NO (Kalshi)",
                                        side="BUY",
                                        price=kalshi_no,
                                        size=int(order_size / total),
                                        platform=Platform.KALSHI,
                                        market_id=kalshi_market.market_id,
                                    ),
                                ],
                                total_cost=total,
                                raw_edge=raw_edge,
                                net_edge=net_edge,
                                estimated_fees=fees,
                                profit_per_unit=net_edge,
                                target_size_usd=order_size,
                            ))

            # Try reverse: Buy NO on Poly + Buy YES on Kalshi
            for poly_outcome in poly_market.outcomes:
                poly_no = poly_outcome.no_ask or poly_outcome.no_price or (1.0 - (poly_outcome.yes_ask or poly_outcome.yes_price))
                if poly_no <= 0:
                    continue

                for kalshi_outcome in kalshi_market.outcomes:
                    kalshi_yes = kalshi_outcome.yes_ask or kalshi_outcome.yes_price
                    if kalshi_yes <= 0:
                        continue

                    total = poly_no + kalshi_yes
                    if total < 1.0:
                        raw_edge = 1.0 - total
                        fees = self._estimate_fees(Platform.KALSHI, [kalshi_yes])
                        net_edge = raw_edge - fees

                        if net_edge >= min_edge:
                            opportunities.append(ArbOpportunity(
                                market_title=f"CROSS: {poly_market.title}",
                                arb_type="cross_platform",
                                legs=[
                                    ArbLeg(
                                        token_id=poly_outcome.token_id,
                                        outcome_name="NO (Polymarket)",
                                        side="BUY",
                                        price=poly_no,
                                        size=int(order_size / total),
                                        platform=Platform.POLYMARKET,
                                        market_id=poly_market.market_id,
                                    ),
                                    ArbLeg(
                                        token_id=kalshi_outcome.token_id,
                                        outcome_name="YES (Kalshi)",
                                        side="BUY",
                                        price=kalshi_yes,
                                        size=int(order_size / total),
                                        platform=Platform.KALSHI,
                                        market_id=kalshi_market.market_id,
                                    ),
                                ],
                                total_cost=total,
                                raw_edge=raw_edge,
                                net_edge=net_edge,
                                estimated_fees=fees,
                                profit_per_unit=net_edge,
                                target_size_usd=order_size,
                            ))

        return opportunities

    def _match_cross_platform(
        self,
        poly_markets: list[Market],
        kalshi_markets: list[Market],
    ) -> list[tuple[Market, Market, float]]:
        """Match markets across platforms by title similarity."""
        matches = []

        for pm in poly_markets:
            best_match = None
            best_score = 0.0

            pm_title = pm.title.lower().strip()

            for km in kalshi_markets:
                km_title = km.title.lower().strip()
                score = SequenceMatcher(None, pm_title, km_title).ratio()

                # Boost score if same city and date
                if pm.city and pm.city == km.city:
                    score += 0.2
                if pm.target_date and km.target_date and pm.target_date.date() == km.target_date.date():
                    score += 0.2

                if score > best_score:
                    best_score = score
                    best_match = km

            if best_match and best_score > 0.5:
                matches.append((pm, best_match, best_score))

        return matches

    def _estimate_fees(self, platform: Platform, prices: list[float]) -> float:
        """Estimate trading fees for a platform."""
        if platform == Platform.POLYMARKET:
            # Weather markets on Polymarket have ZERO fees
            return 0.0

        if platform == Platform.KALSHI:
            # Kalshi uses quadratic fee on expected earnings
            # Fee = min(earning * fee_rate, cap)
            # Simplified: ~2-3% on small trades
            total_fee = 0.0
            for price in prices:
                expected_earning = max(0, 1.0 - price)
                fee = min(expected_earning * 0.03, 0.05)  # ~3% capped at 5c
                total_fee += fee
            return total_fee

        return 0.0
